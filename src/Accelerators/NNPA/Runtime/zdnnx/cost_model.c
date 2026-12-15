/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===-------------------------- cost_model.c ------------------------------===//
//
// Copyright 2026 The IBM Research Authors.
//
// =============================================================================
//
// Cost model of the matmul tiles that zdnnx parallel regions run on the
// zAIUs, used to choose how to split a matmul.
//
//===----------------------------------------------------------------------===//

#ifdef ZDNNX_WITH_OMP

// Include pthreads (need special treatment on z/OS).
#ifdef __MVS__
#define _OPEN_THREADS
#endif
#include <pthread.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cost_model.h"
#include "zdnnx.h"
#include "zdnnx_private.h"

// The values of ZDNNX_COST_PARAM_LIST were measured on z17 with one zAIU per
// chip, by BenchZdnnxScaling -k on the matmuls of the models listed in its
// calibrate_cost_model. The modeled times are within about 15% of the
// measured times of the fp16 and quantized tiles, and 20% of the copies, which
// are underestimated on tiles of 32 rows. The region time differs between
// ops, 2.8 to 3.5 us for fp16 tiles on 2 to 8 threads and 3.5 to 5.1 us for
// quantized ones on 4 to 8 threads, so the region terms, which are fitted on
// both, are up to 30% off.
//
// To measure them on another machine, or on z17 again after an update of zDNN
// or of the firmware, build the benchmark in the onnx-mlir build directory of
// an NNPA build with ZDNNX_WITH_OMP, and run it on an idle machine, with each
// thread on its own chip:
//   cmake --build . --target BenchZdnnxScaling
//   OMP_PLACES=sockets OMP_PROC_BIND=close \
//     ./<Config>/bin/BenchZdnnxScaling -k -t 8 -n 500 -w 20
//
// The tile terms are measured on one zAIU, and the copy and region terms on
// matmuls split over -t threads, one per zAIU, so -t should be the number of
// zAIUs that models use; with -t 1 the copy and region terms keep their
// current values. Each sample is the median of -n runs after -w warmup runs;
// even with 500 runs, fixed costs such as qmm_call_us and region_us vary by
// up to 30% between runs of the benchmark. For each group of terms, the
// benchmark prints the measured time of every sample with the times of the
// fitted and current terms and their errors, then the fitted and current
// terms. It ends with a line ZDNNX_COST_PARAMS=..., which can be set in the
// environment to try the fitted terms on models before adding them to
// ZDNNX_COST_PARAM_LIST, as the values of a new machine or as the new z17
// values. Keep the current terms of a group if the fitted ones are negative
// or have larger errors.
#define ZDNNX_COST_PARAM_Z17(name, z17) .name = z17,
static zdnnx_cost_params cost_params = {
    ZDNNX_COST_PARAM_LIST(ZDNNX_COST_PARAM_Z17)};
#undef ZDNNX_COST_PARAM_Z17

static bool cost_params_from_env = false;

// Address of the field of cost_params named by the len characters at name, or
// NULL if there is none.
static double *find_cost_param(const char *name, size_t len) {
#define ZDNNX_COST_PARAM_FIND(field, z17)                                      \
  if (len == sizeof(#field) - 1 && strncmp(name, #field, len) == 0)            \
    return &cost_params.field;
  ZDNNX_COST_PARAM_LIST(ZDNNX_COST_PARAM_FIND)
#undef ZDNNX_COST_PARAM_FIND
  return NULL;
}

// Set the fields of the name=value pairs of ZDNNX_COST_PARAMS. Warn about the
// pairs with an unknown name or a value that is not a number, and skip them.
static void init_cost_params(void) {
  const char *s = getenv("ZDNNX_COST_PARAMS");
  cost_params_from_env = (s != NULL);
  while (s && *s) {
    size_t len = strcspn(s, ",");
    const char *eq = memchr(s, '=', len);
    double *field = eq ? find_cost_param(s, eq - s) : NULL;
    char *end = NULL;
    double v = field ? strtod(eq + 1, &end) : 0;
    if (field && end != eq + 1 && end == s + len)
      *field = v;
    else if (len > 0)
      fprintf(
          stderr, "[zdnnx] ZDNNX_COST_PARAMS: ignoring '%.*s'\n", (int)len, s);
    s += len + (s[len] == ',');
  }
}

const zdnnx_cost_params *zdnnx_get_cost_params(void) {
  static pthread_once_t once = PTHREAD_ONCE_INIT;
  pthread_once(&once, init_cost_params);
  return &cost_params;
}

// Whether the process runs on z17: under Linux, each processor line of
// /proc/cpuinfo ends with the machine type, 9175 on z17. Other systems, such
// as z/OS, are not detected.
static bool is_z17(void) {
  bool found = false;
#ifdef __linux__
  FILE *f = fopen("/proc/cpuinfo", "r");
  if (!f)
    return false;
  char line[256];
  while (!found && fgets(line, sizeof(line), f))
    found = strstr(line, "machine = 9175") != NULL;
  fclose(f);
#endif
  return found;
}

static bool use_cost_params = false;

static void init_use_cost_params(void) {
  zdnnx_get_cost_params();
  use_cost_params = cost_params_from_env || is_z17();
#ifdef ZDNNX_DEBUG
  const char *used = "not used (not z17)";
  if (cost_params_from_env)
    used = "z17 values with ZDNNX_COST_PARAMS";
  else if (use_cost_params)
    used = "z17 values";
  printf("[zdnnx] cost params: %s\n", used);
#endif
}

bool zdnnx_use_cost_params(void) {
  static pthread_once_t once = PTHREAD_ONCE_INIT;
  pthread_once(&once, init_use_cost_params);
  return use_cost_params;
}

void zdnnx_print_cost_params(FILE *f, const zdnnx_cost_params *params) {
  const char *sep = "";
#define ZDNNX_COST_PARAM_PRINT(field, z17)                                     \
  fprintf(f, "%s" #field "=%.3g", sep, params->field);                         \
  sep = ",";
  ZDNNX_COST_PARAM_LIST(ZDNNX_COST_PARAM_PRINT)
#undef ZDNNX_COST_PARAM_PRINT
  fprintf(f, "\n");
}

// Consider a matmul Y[M,N] = A[M,K] x B[K,N] + C[N], split into tiles that each
// compute Y[m,n] = A[m,K] x B[K,n] + C[n] on one zAIU. Return the time in us
// that the CPU spends copying the A tile into a buffer and the Y tile back,
// which happens only when M is split (split_m): A[m,K] is copied if K spans
// more than one stick (64 elements), and Y[m,n] if n does. Otherwise a tile is
// a view of the full tensor. m is a multiple of 32, i.e. whole stick pages of
// 32 rows.
static double get_matmul_copy_cost(const zdnnx_cost_params *params, uint32_t m,
    uint32_t K, uint32_t n, bool split_m) {
  double t = 0;
  double stick_kb = AIU_BYTES_PER_STICK / 1024.;
  uint32_t k_sticks = CEIL(K, AIU_2BYTE_CELLS_PER_STICK);
  uint32_t n_sticks = CEIL(n, AIU_2BYTE_CELLS_PER_STICK);
  if (split_m && k_sticks > 1)
    t += params->copy_a_kb_us * stick_kb * m * k_sticks;
  if (split_m && n_sticks > 1)
    t += params->copy_y_kb_us * stick_kb * m * n_sticks;
  return t;
}

double zdnnx_get_matmul_tile_cost(const zdnnx_cost_params *params, uint32_t m,
    uint32_t K, uint32_t n, bool split_m) {
  m = CEIL(m, AIU_STICKS_PER_PAGE) * AIU_STICKS_PER_PAGE;
  uint32_t n64 = CEIL(n, AIU_2BYTE_CELLS_PER_STICK) * AIU_2BYTE_CELLS_PER_STICK;
  double t = params->mm_call_us + params->mm_mac_us * m * K * n +
             params->mm_a_elem_us * m * K + params->mm_b_elem_us * K * n64 +
             params->mm_y_elem_us * m * n64;
  return t + get_matmul_copy_cost(params, m, K, n, split_m);
}

double zdnnx_get_quantized_matmul_tile_cost(const zdnnx_cost_params *params,
    uint32_t m, uint32_t K, uint32_t n, bool split_m) {
  m = CEIL(m, AIU_STICKS_PER_PAGE) * AIU_STICKS_PER_PAGE;
  uint32_t n128 = CEIL(n, 128) * 128;
  uint32_t n64 = CEIL(n, AIU_2BYTE_CELLS_PER_STICK) * AIU_2BYTE_CELLS_PER_STICK;
  double t = params->qmm_call_us + params->qmm_mac_us * m * K * n128 +
             params->qmm_b_elem_us * K * n64 + params->qmm_a_elem_us * m * K;
  return t + get_matmul_copy_cost(params, m, K, n, split_m);
}

double zdnnx_get_region_cost(const zdnnx_cost_params *params, uint32_t p) {
  return params->region_us + params->region_thread_us * p;
}

void zdnnx_choose_matmul_tile_sizes(uint32_t BT, uint32_t M, uint32_t K,
    uint32_t N, uint32_t num_threads, zdnnx_matmul_tile_cost_fn cost,
    bool can_split_m, uint32_t n_unit, uint32_t *ts_e2, uint32_t *ts_e1) {
  const zdnnx_cost_params *params = zdnnx_get_cost_params();
  double best = CEIL(BT, num_threads) * cost(params, M, K, N, false) +
                ((BT > 1) ? zdnnx_get_region_cost(
                                params, (BT < num_threads) ? BT : num_threads)
                          : 0);
  *ts_e2 = 0;
  *ts_e1 = 0;
  uint32_t max_mt = can_split_m ? num_threads : 1;
  for (uint32_t mt = 1; mt <= max_mt; ++mt) {
    uint32_t tm = CEIL(CEIL(M, mt), AIU_STICKS_PER_PAGE) * AIU_STICKS_PER_PAGE;
    uint32_t MT = CEIL(M, tm);
    for (uint32_t nt = 1; nt <= num_threads; ++nt) {
      uint32_t tn = CEIL(CEIL(N, nt), n_unit) * n_unit;
      uint32_t NT = CEIL(N, tn);
      if (MT * NT == 1)
        continue;
      uint32_t num_tiles = BT * MT * NT;
      // Skip N splits with more tiles than threads, which then run the tiles
      // in several rounds: these measure up to 30% slower than modeled, e.g.
      // 3 batches of A[512,384] x B[384,1536] on 8 zAIUs take 106 us with 15
      // tiles and 81 us with 6.
      if (num_tiles > num_threads && NT > 1)
        continue;
      double t =
          CEIL(num_tiles, num_threads) * cost(params, tm, K, tn, MT > 1) +
          zdnnx_get_region_cost(
              params, (num_tiles < num_threads) ? num_tiles : num_threads);
      if (t < best) {
        best = t;
        *ts_e2 = (MT > 1) ? tm : 0;
        *ts_e1 = (NT > 1) ? tn : 0;
      }
    }
  }
}

#endif // ZDNNX_WITH_OMP
