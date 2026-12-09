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

#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cost_model.h"
#include "zdnnx.h"
#include "zdnnx_private.h"

// Measured on z17 with one zAIU per chip. The fp16 tile terms are a fit on 14
// shapes and the quantized ones on 20 shapes with K = 1024 and 2048 and M = 1
// to 2048, measured on one zAIU. The region terms are a fit on regions of 2, 4
// and 8 threads that run quantized matmul tiles of known cost: 2.4, 3.4 and
// 5.2 us without the work.
//
// To measure them on another machine, or on z17 again after an update of zDNN
// or of the firmware, build the benchmark in the onnx-mlir build directory of
// an NNPA build with ZDNNX_WITH_OMP, and run it on an idle machine:
//   cmake --build . --target BenchZdnnxScaling
//   ./<Config>/bin/BenchZdnnxScaling -k -t 8
// The tile terms are measured on one zAIU, and the copy and region terms on
// matmuls split over -t threads, one per zAIU, so -t should be the number of
// zAIUs that models use; with -t 1 the copy and region terms keep their
// current values. For each group of terms, the benchmark prints the measured
// time of every sample with the times of the fitted and current terms and
// their errors, then the fitted and current terms. It ends with a line
// ZDNNX_COST_PARAMS=..., which can be set in the environment to try the fitted
// terms on models before copying them into the initializer below. Keep the
// current terms of a group if the fitted ones are negative or have larger
// errors. On z17, the fp16 tile time grows in steps of 256 columns of n, which
// the linear term in n does not follow, so its fit is up to 26% off; and the
// region time differs between ops, 2.6 to 3.0 us for fp16 tiles and 2.9 to
// 5.0 us for quantized ones on 2 to 8 threads, so the region fit, which
// combines both, is up to 31% off.
static zdnnx_cost_params cost_params = {
    .mm_call_us = 3.2,
    .mm_mac_us = 0.483e-6,
    .mm_a_elem_us = 0.0287e-3,
    .qmm_call_us = 1.04,
    .qmm_mac_us = 0.283e-6,
    .qmm_b_elem_us = 3.56e-6,
    .qmm_a_elem_us = 2.03e-6,
    .copy_a_kb_us = 0.05,
    .copy_y_kb_us = 0.03,
    .region_us = 1.6,
    .region_thread_us = 0.45,
};

#define COST_PARAM(f)                                                          \
  { #f, offsetof(zdnnx_cost_params, f) }
static const struct {
  const char *name;
  size_t offset;
} cost_param_fields[] = {COST_PARAM(mm_call_us), COST_PARAM(mm_mac_us),
    COST_PARAM(mm_a_elem_us), COST_PARAM(qmm_call_us), COST_PARAM(qmm_mac_us),
    COST_PARAM(qmm_b_elem_us), COST_PARAM(qmm_a_elem_us),
    COST_PARAM(copy_a_kb_us), COST_PARAM(copy_y_kb_us), COST_PARAM(region_us),
    COST_PARAM(region_thread_us)};
#define NUM_COST_PARAMS                                                        \
  (sizeof(cost_param_fields) / sizeof(cost_param_fields[0]))

// Set the fields of the name=value pairs of ZDNNX_COST_PARAMS. Warn about the
// pairs with an unknown name or a value that is not a number, and skip them.
static void init_cost_params(void) {
  const char *s = getenv("ZDNNX_COST_PARAMS");
  while (s && *s) {
    size_t len = strcspn(s, ",");
    const char *eq = memchr(s, '=', len);
    bool ok = false;
    for (size_t i = 0; eq && i < NUM_COST_PARAMS; ++i) {
      const char *name = cost_param_fields[i].name;
      if (strlen(name) != (size_t)(eq - s) || strncmp(s, name, eq - s))
        continue;
      char *end;
      double v = strtod(eq + 1, &end);
      if (end != eq + 1 && end == s + len) {
        *(double *)((char *)&cost_params + cost_param_fields[i].offset) = v;
        ok = true;
      }
      break;
    }
    if (!ok && len > 0)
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

void zdnnx_print_cost_params(FILE *f, const zdnnx_cost_params *params) {
  for (size_t i = 0; i < NUM_COST_PARAMS; ++i)
    fprintf(f, "%s%s=%.3g", i ? "," : "", cost_param_fields[i].name,
        *(const double *)((const char *)params + cost_param_fields[i].offset));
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
  double t = params->mm_call_us + params->mm_mac_us * m * K * n +
             params->mm_a_elem_us * m * K;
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
