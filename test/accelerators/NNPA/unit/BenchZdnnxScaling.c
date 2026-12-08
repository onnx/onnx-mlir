/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===------- BenchZdnnxScaling.c - zdnnx multi-zAIU scaling benchmark -----===//
//
// Copyright 2026 The IBM Research Authors.
//
// =============================================================================
//
// Times zdnnx ops with the shapes of the hottest ZHigh ops of
// ibm-granite/granite-embedding-97m-multilingual-r2 (batch 1, seq 512), once
// per zAIU thread count, and checks that every thread count gives the same
// output as the first one. Needs NNPA hardware.
//
// Usage: BenchZdnnxScaling [-t 1,8] [-n iters] [-w warmup] [-f name-filter]
//                          [-m M,K,N[,B]] [-e M,N[,E2,E1]] [-s B,S,SK[,BM]]
//                          [-r]
//
//===----------------------------------------------------------------------===//

#define _GNU_SOURCE
#include <math.h>
#include <omp.h>
#include <sched.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "omp_ops.h"
#include "zdnn.h"
#include "zdnnx.h"
#include "zdnnx_ops.h"

#define MAX_THREAD_COUNTS 8
#define MAX_TENSORS 6

#define CHECK_ZDNN(call)                                                       \
  do {                                                                         \
    zdnn_status s_ = (call);                                                   \
    if (s_ != ZDNN_OK) {                                                       \
      fprintf(stderr, "%s:%d: %s failed: %s\n", __FILE__, __LINE__, #call,     \
          zdnn_get_status_message(s_));                                        \
      exit(2);                                                                 \
    }                                                                          \
  } while (0)

typedef struct {
  zdnn_tensor_desc pre, tfrmd;
  zdnn_ztensor zt;
  uint64_t num_elems;
} Tensor;

typedef enum { SDPA3D, MATMUL, ADD, MUL, SIGMOID } OpKind;

typedef struct {
  const char *name;
  const char *shape;
  OpKind kind;
  int num_tensors;   // Inputs then one output (the last tensor).
  unsigned act_mask; // Inputs that are activations (bit i for input i).
  Tensor t[MAX_TENSORS];
} Case;

static float rand_in(float lo, float hi) {
  return lo + (hi - lo) * ((float)rand() / (float)RAND_MAX);
}

// Create a ztensor; inputs get random values in [lo, hi].
static void init_tensor(Tensor *t, zdnn_data_layouts layout, int rank,
    const uint32_t *dims, bool is_input, float lo, float hi) {
  switch (rank) {
  case 1:
    zdnn_init_pre_transformed_desc(layout, FP32, &t->pre, dims[0]);
    break;
  case 2:
    zdnn_init_pre_transformed_desc(layout, FP32, &t->pre, dims[0], dims[1]);
    break;
  case 3:
    zdnn_init_pre_transformed_desc(
        layout, FP32, &t->pre, dims[0], dims[1], dims[2]);
    break;
  default:
    zdnn_init_pre_transformed_desc(
        layout, FP32, &t->pre, dims[0], dims[1], dims[2], dims[3]);
  }
  CHECK_ZDNN(zdnn_generate_transformed_desc(&t->pre, &t->tfrmd));
  CHECK_ZDNN(zdnn_init_ztensor_with_malloc(&t->pre, &t->tfrmd, &t->zt));
  t->num_elems = 1;
  for (int i = 0; i < rank; ++i)
    t->num_elems *= dims[i];
  if (!is_input)
    return;
  float *data = malloc(t->num_elems * sizeof(float));
  for (uint64_t i = 0; i < t->num_elems; ++i)
    data[i] = rand_in(lo, hi);
  CHECK_ZDNN(zdnn_transform_ztensor(&t->zt, data));
  free(data);
}

#define DIMS(...)                                                              \
  (const uint32_t[]) { __VA_ARGS__ }

// Q [B, S, H], K, V [B, SK, H], Mask [BM, S, SK], Out [B, S, H]. K is not
// transposed. Mask entry b / (B / BM) is used for batch element b.
static void make_sdpa(
    Case *c, uint32_t B, uint32_t S, uint32_t SK, uint32_t H, uint32_t BM) {
  c->kind = SDPA3D;
  c->num_tensors = 5;
  c->act_mask = 0xb; // Q, K, V. The mask is shared by all layers.
  init_tensor(&c->t[0], ZDNN_3DS, 3, DIMS(B, S, H), true, -1, 1);
  init_tensor(&c->t[1], ZDNN_3DS, 3, DIMS(B, SK, H), true, -1, 1);
  init_tensor(&c->t[2], ZDNN_3DS, 3, DIMS(BM, S, SK), true, -2, 0);
  init_tensor(&c->t[3], ZDNN_3DS, 3, DIMS(B, SK, H), true, -1, 1);
  init_tensor(&c->t[4], ZDNN_3DS, 3, DIMS(B, S, H), false, 0, 0);
}

// A [BS, M, K] (3DS) * B [K, N] (2D) + C [N] (1D) = Y [BS, M, N] (3DS).
static void make_matmul(
    Case *c, uint32_t BS, uint32_t M, uint32_t K, uint32_t N) {
  float r = 1.0f / sqrtf((float)K);
  c->kind = MATMUL;
  c->num_tensors = 4;
  c->act_mask = 0x1; // A. B and C are weights.
  init_tensor(&c->t[0], ZDNN_3DS, 3, DIMS(BS, M, K), true, -1, 1);
  init_tensor(&c->t[1], ZDNN_2D, 2, DIMS(K, N), true, -r, r);
  init_tensor(&c->t[2], ZDNN_1D, 1, DIMS(N), true, -r, r);
  init_tensor(&c->t[3], ZDNN_3DS, 3, DIMS(BS, M, N), false, 0, 0);
}

static void make_eltwise(Case *c, OpKind kind, zdnn_data_layouts layout,
    int rank, const uint32_t *dims) {
  int num_inputs = (kind == SIGMOID) ? 1 : 2;
  c->kind = kind;
  c->num_tensors = num_inputs + 1;
  c->act_mask = (1u << num_inputs) - 1;
  for (int i = 0; i < num_inputs; ++i)
    init_tensor(&c->t[i], layout, rank, dims, true, -2, 2);
  init_tensor(&c->t[num_inputs], layout, rank, dims, false, 0, 0);
}

static zdnn_status run_case(Case *c) {
  Tensor *t = c->t;
  t[c->num_tensors - 1].zt.is_transformed = false;
  switch (c->kind) {
  case SDPA3D:
    return zdnnx_sdpa_3d(&t[0].zt, &t[1].zt, &t[2].zt, &t[3].zt,
        /*transpose_kt=*/true, &t[4].zt);
  case MATMUL:
    if (t[0].zt.transformed_desc->dim4 > 1)
      return zdnnx_matmul_bcast_op(
          &t[0].zt, &t[1].zt, &t[2].zt, MATMUL_BCAST_OP_ADDITION, &t[3].zt);
    return zdnnx_matmul_op(
        &t[0].zt, &t[1].zt, &t[2].zt, MATMUL_OP_ADDITION, &t[3].zt);
  case ADD:
    return zdnnx_add(&t[0].zt, &t[1].zt, &t[2].zt);
  case MUL:
    return zdnnx_mul(&t[0].zt, &t[1].zt, &t[2].zt);
  case SIGMOID:
    return zdnnx_sigmoid(&t[0].zt, &t[1].zt);
  }
  return ZDNN_FUNC_RC_F000;
}

static double now_us() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec * 1e6 + ts.tv_nsec * 1e-3;
}

static int cmp_double(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}

// Chip (socket) of a CPU: the first CPU of its core_siblings_list.
static int cpu_chip(int cpu) {
  char path[128];
  snprintf(path, sizeof(path),
      "/sys/devices/system/cpu/cpu%d/topology/core_siblings_list", cpu);
  FILE *f = fopen(path, "r");
  int first = -1;
  if (f) {
    if (fscanf(f, "%d", &first) != 1)
      first = -1;
    fclose(f);
  }
  return first;
}

static void print_placement(int num_threads) {
  int cpus[256], chips[256];
#pragma omp parallel num_threads(num_threads)
  {
    int tid = omp_get_thread_num();
    cpus[tid] = sched_getcpu();
    chips[tid] = cpu_chip(cpus[tid]);
  }
  int distinct = 0;
  printf("  placement (thread:cpu/chip):");
  for (int i = 0; i < num_threads; ++i) {
    bool seen = false;
    for (int j = 0; j < i; ++j)
      seen |= (chips[j] == chips[i]);
    distinct += !seen;
    printf(" %d:%d/%d", i, cpus[i], chips[i]);
  }
  printf("  -> %d distinct chips\n", distinct);
}

// Rewrite the activation inputs in place from num_threads threads, each one a
// chunk, so that they sit in the caches of the chips of these threads, as in a
// model where they are the outputs of a previous op run with as many zAIUs.
static void scatter_inputs(Case *c, int num_threads) {
  for (int i = 0; i < c->num_tensors - 1; ++i) {
    if (!(c->act_mask & (1u << i)))
      continue;
    volatile char *buf = c->t[i].zt.buffer;
    uint64_t size = c->t[i].zt.buffer_size;
#pragma omp parallel num_threads(num_threads)
    {
      int n = omp_get_num_threads(), tid = omp_get_thread_num();
      uint64_t lo = size * tid / n, hi = size * (tid + 1) / n;
      for (uint64_t j = lo; j < hi; j += 256)
        buf[j] = buf[j];
    }
  }
}

int main(int argc, char **argv) {
  int thread_counts[MAX_THREAD_COUNTS] = {1, 8};
  int num_counts = 2;
  int iters = 50, warmup = 5;
  const char *filter = NULL;
  uint32_t mm[4] = {0, 0, 0, 1}, ew[4] = {0, 0, 0, 0}, sd[4] = {0, 0, 0, 0};
  int ew_rank = 0;
  bool remote = false;
  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "-t") && i + 1 < argc) {
      num_counts = 0;
      for (char *tok = strtok(argv[++i], ",");
           tok && num_counts < MAX_THREAD_COUNTS; tok = strtok(NULL, ","))
        thread_counts[num_counts++] = atoi(tok);
    } else if (!strcmp(argv[i], "-n") && i + 1 < argc) {
      iters = atoi(argv[++i]);
    } else if (!strcmp(argv[i], "-w") && i + 1 < argc) {
      warmup = atoi(argv[++i]);
    } else if (!strcmp(argv[i], "-f") && i + 1 < argc) {
      filter = argv[++i];
    } else if (!strcmp(argv[i], "-m") && i + 1 < argc) {
      if (sscanf(argv[++i], "%u,%u,%u,%u", &mm[0], &mm[1], &mm[2], &mm[3]) < 3)
        mm[0] = 0;
    } else if (!strcmp(argv[i], "-e") && i + 1 < argc) {
      int n = sscanf(argv[++i], "%u,%u,%u,%u", &ew[0], &ew[1], &ew[2], &ew[3]);
      ew_rank = (n == 2) ? 3 : (n == 4) ? 4 : 0;
    } else if (!strcmp(argv[i], "-s") && i + 1 < argc) {
      int n = sscanf(argv[++i], "%u,%u,%u,%u", &sd[0], &sd[1], &sd[2], &sd[3]);
      if (n < 3 || (n == 4 && (!sd[3] || sd[0] % sd[3])))
        sd[0] = 0;
      else if (n == 3)
        sd[3] = sd[0];
    } else if (!strcmp(argv[i], "-r")) {
      remote = true;
    } else {
      fprintf(stderr,
          "usage: %s [-t 1,8] [-n iters] [-w warmup] [-f filter] [-m "
          "M,K,N[,B]] "
          "[-e M,N[,E2,E1]] [-s B,S,SK[,BM]] [-r]\n"
          "  -m: add a matmul case [B,M,K]x[K,N], B defaults to 1\n"
          "  -e: add add and sigmoid cases [1,M,N] 3DS, or [M,N,E2,E1] 4D\n"
          "  -s: add an sdpa3d case Q [B,S,64], K,V [B,SK,64], Mask [BM,S,SK]\n"
          "  -r: before each call, rewrite the inputs from as many threads as "
          "the call uses\n",
          argv[0]);
      return 2;
    }
  }
  int max_threads = 1;
  for (int k = 0; k < num_counts; ++k)
    if (thread_counts[k] > max_threads)
      max_threads = thread_counts[k];

  zdnnx_init();
  if (!zdnn_is_nnpa_installed()) {
    printf("NNPA is not installed, skipping.\n");
    return 0;
  }
  srand(42);

  // Shapes from the granite-embedding-97m seq512 profile (count per inference).
  static Case cases[16] = {
      {"sdpa3d", "Q,K,V [12,512,64] Mask [12,512,512] (x12)"},
      {"mm_qkv", "[1,512,384]x[384,1152] (x12)"},
      {"mm_ffn_up", "[1,512,384]x[384,1536] (x12)"},
      {"mm_ffn_down", "[1,512,1536]x[1536,384] (x12)"},
      {"mm_attn_out", "[1,512,384]x[384,384] (x12)"},
      {"add_3d", "[1,512,384] 3DS (x24)"},
      {"add_4d", "[1,12,512,32] 4D (x12)"},
      {"mul_3d", "[1,512,1536] 3DS (x24)"},
      {"sigmoid_3d", "[1,512,1536] 3DS (x12)"},
  };
  int num_cases = 9;
  static char mm_shape[64];
  if (mm[0]) {
    snprintf(mm_shape, sizeof(mm_shape), "[%u,%u,%u]x[%u,%u]", mm[3], mm[0],
        mm[1], mm[1], mm[2]);
    cases[num_cases].name = "mm_custom";
    cases[num_cases].shape = mm_shape;
    make_matmul(&cases[num_cases++], mm[3], mm[0], mm[1], mm[2]);
  }
  static char ew_shape[64];
  if (ew_rank == 3)
    snprintf(ew_shape, sizeof(ew_shape), "[1,%u,%u] 3DS", ew[0], ew[1]);
  else if (ew_rank == 4)
    snprintf(ew_shape, sizeof(ew_shape), "[%u,%u,%u,%u] 4D", ew[0], ew[1],
        ew[2], ew[3]);
  for (int k = 0; ew_rank && k < 2; ++k) {
    cases[num_cases].name = k ? "sigmoid_custom" : "add_custom";
    cases[num_cases].shape = ew_shape;
    if (ew_rank == 3)
      make_eltwise(&cases[num_cases++], k ? SIGMOID : ADD, ZDNN_3DS, 3,
          DIMS(1, ew[0], ew[1]));
    else
      make_eltwise(&cases[num_cases++], k ? SIGMOID : ADD, ZDNN_4D, 4, ew);
  }
  static char sd_shape[64];
  if (sd[0]) {
    snprintf(sd_shape, sizeof(sd_shape),
        "Q [%u,%u,64] K,V [%u,%u,64] Mask [%u]", sd[0], sd[1], sd[0], sd[2],
        sd[3]);
    cases[num_cases].name = "sdpa_custom";
    cases[num_cases].shape = sd_shape;
    make_sdpa(&cases[num_cases++], sd[0], sd[1], sd[2], 64, sd[3]);
  }
  make_sdpa(&cases[0], 12, 512, 512, 64, 12);
  make_matmul(&cases[1], 1, 512, 384, 1152);
  make_matmul(&cases[2], 1, 512, 384, 1536);
  make_matmul(&cases[3], 1, 512, 1536, 384);
  make_matmul(&cases[4], 1, 512, 384, 384);
  make_eltwise(&cases[5], ADD, ZDNN_3DS, 3, DIMS(1, 512, 384));
  make_eltwise(&cases[6], ADD, ZDNN_4D, 4, DIMS(1, 12, 512, 32));
  make_eltwise(&cases[7], MUL, ZDNN_3DS, 3, DIMS(1, 512, 1536));
  make_eltwise(&cases[8], SIGMOID, ZDNN_3DS, 3, DIMS(1, 512, 1536));

  printf("zdnnx scaling benchmark: %d iters, %d warmup, median us/call\n",
      iters, warmup);
  printf("%-12s", "op");
  for (int k = 0; k < num_counts; ++k)
    printf("  %7dT", thread_counts[k]);
  for (int k = 1; k < num_counts; ++k)
    printf("  x(%dT)", thread_counts[k]);
  printf("  check  shape\n");

  double *times = malloc(iters * sizeof(double));
  int failures = 0;
  for (int ci = 0; ci < num_cases; ++ci) {
    Case *c = &cases[ci];
    if (filter && !strstr(c->name, filter))
      continue;
    Tensor *out = &c->t[c->num_tensors - 1];
    float *ref = malloc(out->num_elems * sizeof(float));
    float *res = malloc(out->num_elems * sizeof(float));
    double med[MAX_THREAD_COUNTS];
    float max_err = 0;
    for (int k = 0; k < num_counts; ++k) {
      zdnnx_set_num_zaiu_threads(thread_counts[k]);
      for (int i = 0; i < warmup; ++i)
        CHECK_ZDNN(run_case(c));
      for (int i = 0; i < iters; ++i) {
        if (remote)
          scatter_inputs(c, thread_counts[k]);
        double t0 = now_us();
        CHECK_ZDNN(run_case(c));
        times[i] = now_us() - t0;
      }
      qsort(times, iters, sizeof(double), cmp_double);
      med[k] = times[iters / 2];
      // zdnnx_sdpa_3d does not mark its output as transformed.
      out->zt.is_transformed = true;
      CHECK_ZDNN(zdnn_transform_origtensor(&out->zt, k == 0 ? ref : res));
      for (uint64_t i = 0; k > 0 && i < out->num_elems; ++i) {
        float err = fabsf(res[i] - ref[i]) / fmaxf(1.0f, fabsf(ref[i]));
        max_err = fmaxf(max_err, err);
      }
    }
    bool ok = max_err <= 1e-2f;
    failures += !ok;
    printf("%-12s", c->name);
    for (int k = 0; k < num_counts; ++k)
      printf("  %8.1f", med[k]);
    for (int k = 1; k < num_counts; ++k)
      printf("  %6.2f", med[0] / med[k]);
    if (max_err == 0)
      printf("  exact  %s\n", c->shape);
    else
      printf("  %s(%.1e)  %s\n", ok ? "ok" : "FAIL", max_err, c->shape);
    free(ref);
    free(res);
  }
  free(times);
  // After the runs, as zdnnx binds its threads in its first regions.
  print_placement(max_threads);
  for (int ci = 0; ci < num_cases; ++ci)
    for (int i = 0; i < cases[ci].num_tensors; ++i)
      zdnn_free_ztensor_buffer(&cases[ci].t[i].zt);
  return failures ? 1 : 0;
}
