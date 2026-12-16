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
// output as the first one. With -k, instead measures the parameters of the
// zdnnx cost model (cost_model.h) on this machine, on the matmuls of the models
// listed in calibrate_cost_model, and prints them in the form that the
// environment variable ZDNNX_COST_PARAMS takes. Needs NNPA hardware. Run it
// with OMP_PLACES=sockets OMP_PROC_BIND=close, so that each thread uses the
// zAIU of its own chip; it ends with the placement of the threads.
//
// Usage: BenchZdnnxScaling [-t 1,8] [-n iters] [-w warmup] [-f name-filter]
//                          [-m M,K,N[,B]] [-q M,K,N[,B]] [-o ops]
//                          [-e M,N[,E2,E1]] [-s B,S,SK[,BM]]
//                          [-c N,H,W,C,KH,KW,OC[,S[,P]]] [-r] [-k]
//
//===----------------------------------------------------------------------===//

#define _GNU_SOURCE
#include <math.h>
#include <omp.h>
#include <sched.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "cost_model.h"
#include "omp_ops.h"
#include "zdnn.h"
#include "zdnnx.h"
#include "zdnnx_ops.h"

#define MAX_THREAD_COUNTS 8
#define MAX_TENSORS 6
#define MAX_CASES 64
#define NO_QTYPE (-1)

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

typedef enum {
  SDPA3D,
  MATMUL,
  QMATMUL,
  CONV2D,
  ADD,
  MUL,
  SIGMOID,
  GELU,
  INVSQRT,
  RELU,
  TANH
} OpKind;

static const struct {
  const char *name;
  OpKind kind;
  int num_inputs;
} eltwise_ops[] = {{"add", ADD, 2}, {"mul", MUL, 2}, {"sigmoid", SIGMOID, 1},
    {"gelu", GELU, 1}, {"invsqrt", INVSQRT, 1}, {"relu", RELU, 1},
    {"tanh", TANH, 1}};
#define NUM_ELTWISE_OPS (sizeof(eltwise_ops) / sizeof(eltwise_ops[0]))

typedef struct {
  char name[16];
  char shape[96];
  OpKind kind;
  int num_tensors;   // Inputs then one output (the last tensor).
  unsigned act_mask; // Inputs that are activations (bit i for input i).
  uint32_t stride;   // Conv2D only.
  zdnn_pool_padding padding;
  Tensor t[MAX_TENSORS];
} Case;

static float rand_in(float lo, float hi) {
  return lo + (hi - lo) * ((float)rand() / (float)RAND_MAX);
}

// Create a ztensor, quantized if qtype is not NO_QTYPE with the given
// rec_scale and offset 0. Inputs get random values in [lo, hi], rounded for
// int8 weights.
static void init_qtensor(Tensor *t, zdnn_data_layouts layout, int rank,
    const uint32_t *dims, int qtype, float rec_scale, bool is_input, float lo,
    float hi) {
  zdnn_data_types type = (qtype == QUANTIZED_WEIGHTS_INT8) ? INT8 : FP32;
  switch (rank) {
  case 1:
    zdnn_init_pre_transformed_desc(layout, type, &t->pre, dims[0]);
    break;
  case 2:
    zdnn_init_pre_transformed_desc(layout, type, &t->pre, dims[0], dims[1]);
    break;
  case 3:
    zdnn_init_pre_transformed_desc(
        layout, type, &t->pre, dims[0], dims[1], dims[2]);
    break;
  default:
    zdnn_init_pre_transformed_desc(
        layout, type, &t->pre, dims[0], dims[1], dims[2], dims[3]);
  }
  if (qtype == NO_QTYPE) {
    CHECK_ZDNN(zdnn_generate_transformed_desc(&t->pre, &t->tfrmd));
    CHECK_ZDNN(zdnn_init_ztensor_with_malloc(&t->pre, &t->tfrmd, &t->zt));
  } else {
    CHECK_ZDNN(
        zdnn_generate_quantized_transformed_desc(&t->pre, qtype, &t->tfrmd));
    CHECK_ZDNN(zdnn_init_quantized_ztensor_with_malloc(
        &t->pre, &t->tfrmd, rec_scale, 0, &t->zt));
  }
  t->num_elems = 1;
  for (int i = 0; i < rank; ++i)
    t->num_elems *= dims[i];
  if (!is_input)
    return;
  if (type == INT8) {
    int8_t *data = malloc(t->num_elems);
    for (uint64_t i = 0; i < t->num_elems; ++i)
      data[i] = (int8_t)lroundf(rand_in(lo, hi));
    CHECK_ZDNN(zdnn_transform_quantized_ztensor(
        &t->zt, false, INT8_MIN, INT8_MAX, data));
    free(data);
    return;
  }
  float *data = malloc(t->num_elems * sizeof(float));
  for (uint64_t i = 0; i < t->num_elems; ++i)
    data[i] = rand_in(lo, hi);
  if (qtype == NO_QTYPE)
    CHECK_ZDNN(zdnn_transform_ztensor(&t->zt, data));
  else
    CHECK_ZDNN(zdnn_transform_quantized_ztensor(
        &t->zt, false, INT8_MIN, INT8_MAX, data));
  free(data);
}

static void init_tensor(Tensor *t, zdnn_data_layouts layout, int rank,
    const uint32_t *dims, bool is_input, float lo, float hi) {
  init_qtensor(t, layout, rank, dims, NO_QTYPE, 1, is_input, lo, hi);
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

// As onnx-mlir calls it: A quantized dlfloat16, B int8 weights, C a
// pre-computed dlfloat16 bias, Y dlfloat16, no clipping, no dequantization.
static void make_qmatmul(
    Case *c, uint32_t BS, uint32_t M, uint32_t K, uint32_t N) {
  c->kind = QMATMUL;
  c->num_tensors = 4;
  c->act_mask = 0x1;
  init_qtensor(&c->t[0], ZDNN_3DS, 3, DIMS(BS, M, K), QUANTIZED_DLFLOAT16, 1,
      true, -8, 8);
  init_qtensor(
      &c->t[1], ZDNN_2D, 2, DIMS(K, N), QUANTIZED_WEIGHTS_INT8, 1, true, -8, 8);
  init_qtensor(
      &c->t[2], ZDNN_1D, 1, DIMS(N), QUANTIZED_DLFLOAT16, 1, true, -64, 64);
  init_qtensor(&c->t[3], ZDNN_3DS, 3, DIMS(BS, M, N), QUANTIZED_DLFLOAT16, 1,
      false, 0, 0);
}

// Input [N, H, W, C] (NHWC), kernel [KH, KW, C, OC] (HWCK), bias [OC].
static void make_conv2d(
    Case *c, const uint32_t *d, uint32_t stride, zdnn_pool_padding padding) {
  uint32_t N = d[0], H = d[1], W = d[2], C = d[3], KH = d[4], KW = d[5],
           OC = d[6];
  uint32_t OH = (padding == SAME_PADDING) ? (H + stride - 1) / stride
                                          : (H - KH) / stride + 1;
  uint32_t OW = (padding == SAME_PADDING) ? (W + stride - 1) / stride
                                          : (W - KW) / stride + 1;
  float r = 1.0f / sqrtf((float)(KH * KW * C));
  c->kind = CONV2D;
  c->num_tensors = 4;
  c->act_mask = 0x1;
  c->stride = stride;
  c->padding = padding;
  init_tensor(&c->t[0], ZDNN_NHWC, 4, DIMS(N, H, W, C), true, -1, 1);
  init_tensor(&c->t[1], ZDNN_HWCK, 4, DIMS(KH, KW, C, OC), true, -r, r);
  init_tensor(&c->t[2], ZDNN_1D, 1, DIMS(OC), true, -r, r);
  init_tensor(&c->t[3], ZDNN_NHWC, 4, DIMS(N, OH, OW, OC), false, 0, 0);
}

static void make_eltwise(Case *c, OpKind kind, int num_inputs,
    zdnn_data_layouts layout, int rank, const uint32_t *dims) {
  float lo = (kind == INVSQRT) ? 0.1f : -2.0f;
  c->kind = kind;
  c->num_tensors = num_inputs + 1;
  c->act_mask = (1u << num_inputs) - 1;
  for (int i = 0; i < num_inputs; ++i)
    init_tensor(&c->t[i], layout, rank, dims, true, lo, 2);
  init_tensor(&c->t[num_inputs], layout, rank, dims, false, 0, 0);
}

// View of batch elements [lo, hi) of a 4D ztensor, whose E4 is outermost.
static void batch_view(const zdnn_ztensor *zt, uint32_t lo, uint32_t hi,
    zdnn_tensor_desc *pre, zdnn_tensor_desc *tfrmd, zdnn_ztensor *view) {
  uint64_t per_n = zt->buffer_size / zt->transformed_desc->dim4;
  *pre = *zt->pre_transformed_desc;
  *tfrmd = *zt->transformed_desc;
  pre->dim4 = tfrmd->dim4 = hi - lo;
  *view = *zt;
  view->pre_transformed_desc = pre;
  view->transformed_desc = tfrmd;
  view->buffer = (char *)zt->buffer + per_n * lo;
  view->buffer_size = per_n * (hi - lo);
}

// zdnnx has no Conv2D: call zdnn, on batch slices from num_threads threads,
// to show what a batch split would give.
static zdnn_status run_conv2d(Case *c, int num_threads) {
  Tensor *t = c->t;
  uint32_t n = t[0].zt.transformed_desc->dim4;
  int parts = (num_threads < (int)n) ? num_threads : (int)n;
  if (parts <= 1)
    return zdnn_conv2d(&t[0].zt, &t[1].zt, &t[2].zt, c->padding, c->stride,
        c->stride, CONV2D_ACT_NONE, NULL, &t[3].zt);
  zdnn_status status = ZDNN_OK;
#pragma omp parallel for num_threads(parts)
  for (int p = 0; p < parts; ++p) {
    uint32_t lo = n * p / parts, hi = n * (p + 1) / parts;
    zdnn_tensor_desc pre[2], tfrmd[2];
    zdnn_ztensor in, out;
    batch_view(&t[0].zt, lo, hi, &pre[0], &tfrmd[0], &in);
    batch_view(&t[3].zt, lo, hi, &pre[1], &tfrmd[1], &out);
    zdnn_status s = zdnn_conv2d(&in, &t[1].zt, &t[2].zt, c->padding, c->stride,
        c->stride, CONV2D_ACT_NONE, NULL, &out);
    if (s != ZDNN_OK) {
#pragma omp atomic write
      status = s;
    }
  }
  return status;
}

static zdnn_status run_case(Case *c, int num_threads) {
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
  case QMATMUL:
    return zdnnx_quantized_matmul_op(&t[0].zt, &t[1].zt, &t[2].zt,
        MATMUL_OP_ADDITION, INT8_MIN, INT8_MAX, /*disable_clipping=*/true,
        /*dequantize=*/false, /*pre_computed=*/true, NULL, &t[3].zt);
  case CONV2D:
    return run_conv2d(c, num_threads);
  case ADD:
    return zdnnx_add(&t[0].zt, &t[1].zt, &t[2].zt);
  case MUL:
    return zdnnx_mul(&t[0].zt, &t[1].zt, &t[2].zt);
  case SIGMOID:
    return zdnnx_sigmoid(&t[0].zt, &t[1].zt);
  case GELU:
    return zdnnx_gelu(&t[0].zt, &t[1].zt);
  case INVSQRT:
    return zdnnx_invsqrt(&t[0].zt, 1e-5f, &t[1].zt);
  case RELU:
    return zdnnx_relu(&t[0].zt, NULL, &t[1].zt);
  case TANH:
    return zdnnx_tanh(&t[0].zt, &t[1].zt);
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
  if (distinct < num_threads && omp_get_num_places() <= 1)
    printf("  set OMP_PLACES=sockets OMP_PROC_BIND=close to run each thread "
           "on its own chip\n");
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

// Median time in us of iters calls of case c on num_threads zAIU threads,
// after warmup calls. With remote, rewrite the inputs from num_threads threads
// before each call.
static double time_case(Case *c, int num_threads, int iters, int warmup,
    bool remote, double *times) {
  zdnnx_set_num_zaiu_threads(num_threads);
  for (int i = 0; i < warmup; ++i)
    CHECK_ZDNN(run_case(c, num_threads));
  for (int i = 0; i < iters; ++i) {
    if (remote)
      scatter_inputs(c, num_threads);
    double t0 = now_us();
    CHECK_ZDNN(run_case(c, num_threads));
    times[i] = now_us() - t0;
  }
  qsort(times, iters, sizeof(double), cmp_double);
  return times[iters / 2];
}

static void free_case(Case *c) {
  for (int i = 0; i < c->num_tensors; ++i)
    zdnn_free_ztensor_buffer(&c->t[i].zt);
}

// Calibration of the zdnnx cost model (-k). Consider a matmul
// Y[M,N] = A[M,K] x B[K,N] + C[N], split into tiles that each compute
// Y[m,n] = A[m,K] x B[K,n] + C[n] on one zAIU. Each sample is a measured time
// in us for one of three costs: a tile (m, K, n) on one zAIU; the copies of the
// A and Y tiles, each with m rows, when M is split; or the parallel-region
// overhead when an op is split into p tiles (op time minus one tile time).
typedef struct {
  char shape[48];
  uint32_t m, K, n, p;
  double t;
} Sample;

typedef enum { FIT_MATMUL, FIT_QMATMUL, FIT_COPY, FIT_REGION } FitKind;

// Modeled time of sample s with params. For FIT_COPY, params has nonzero copy
// parameters only, so the tile cost is the cost of the copies.
static double model_cost(
    FitKind kind, const zdnnx_cost_params *params, const Sample *s) {
  switch (kind) {
  case FIT_MATMUL:
    return zdnnx_get_matmul_tile_cost(params, s->m, s->K, s->n, false);
  case FIT_QMATMUL:
    return zdnnx_get_quantized_matmul_tile_cost(
        params, s->m, s->K, s->n, false);
  case FIT_COPY:
    return zdnnx_get_matmul_tile_cost(params, s->m, s->K, s->n, true);
  case FIT_REGION:
    return zdnnx_get_region_cost(params, s->p);
  }
  return 0;
}

typedef struct {
  const char *name;
  size_t offset;
} Param;
#define PARAM(f)                                                               \
  { #f, offsetof(zdnnx_cost_params, f) }
#define LEN(a) ((int)(sizeof(a) / sizeof((a)[0])))
#define MAX_FIT_PARAMS 5
#define MAX_SAMPLES 128

static double *param_ref(zdnnx_cost_params *params, const Param *p) {
  return (double *)((char *)params + p->offset);
}

// Fit the parameters ps of the cost of kind to the samples, by least squares on
// the errors relative to the measured times, and set them in fitted. Print the
// samples with the fitted cost and the current cost of zdnnx, from its defaults
// and ZDNNX_COST_PARAMS. The cost model is linear in its parameters: the cost
// of a sample is the sum over the parameters of the parameter times a count,
// and the count of parameter j is the cost with parameter j set to 1 and all
// others to 0. With fewer samples than parameters, keep the current ones.
static void fit_cost_params(FitKind kind, const Param *ps, int num_params,
    const Sample *s, int num_samples, zdnnx_cost_params *fitted) {
  if (num_samples < num_params) {
    printf("  not enough samples, keeping the current parameters\n");
    return;
  }
  zdnnx_cost_params current = *zdnnx_get_cost_params();
  double count[MAX_SAMPLES][MAX_FIT_PARAMS], scale[MAX_FIT_PARAMS] = {0};
  for (int j = 0; j < num_params; ++j) {
    zdnnx_cost_params unit = {0};
    *param_ref(&unit, &ps[j]) = 1;
    for (int i = 0; i < num_samples; ++i) {
      count[i][j] = model_cost(kind, &unit, &s[i]);
      scale[j] = fmax(scale[j], count[i][j] / s[i].t);
    }
  }
  // Normal equations of count[i] / t[i] . x = 1 for all samples i, on columns
  // scaled to a maximum of 1 to keep them well conditioned, solved by
  // Gauss-Jordan elimination with partial pivoting.
  double g[MAX_FIT_PARAMS][MAX_FIT_PARAMS + 1] = {{0}};
  for (int i = 0; i < num_samples; ++i)
    for (int j = 0; j < num_params; ++j) {
      double aj = count[i][j] / s[i].t / scale[j];
      for (int k = 0; k < num_params; ++k)
        g[j][k] += aj * count[i][k] / s[i].t / scale[k];
      g[j][num_params] += aj;
    }
  for (int j = 0; j < num_params; ++j) {
    int piv = j;
    for (int r = j + 1; r < num_params; ++r)
      if (fabs(g[r][j]) > fabs(g[piv][j]))
        piv = r;
    for (int c = 0; c <= num_params; ++c) {
      double tmp = g[j][c];
      g[j][c] = g[piv][c];
      g[piv][c] = tmp;
    }
    for (int r = 0; r < num_params; ++r) {
      double f = g[r][j] / g[j][j];
      for (int c = j; r != j && c <= num_params; ++c)
        g[r][c] -= f * g[j][c];
    }
  }
  double x[MAX_FIT_PARAMS];
  for (int j = 0; j < num_params; ++j)
    x[j] = g[j][num_params] / g[j][j] / scale[j];

  printf("  %-34s %9s %19s %19s\n", "sample", "measured", "fitted", "current");
  double max_fitted = 0, max_current = 0;
  for (int i = 0; i < num_samples; ++i) {
    double f = 0, c = 0;
    for (int j = 0; j < num_params; ++j) {
      f += x[j] * count[i][j];
      c += *param_ref(&current, &ps[j]) * count[i][j];
    }
    double ef = 100 * (f / s[i].t - 1), ec = 100 * (c / s[i].t - 1);
    max_fitted = fmax(max_fitted, fabs(ef));
    max_current = fmax(max_current, fabs(ec));
    printf("  %-34s %9.1f %9.1f (%+5.1f%%) %9.1f (%+5.1f%%)\n", s[i].shape,
        s[i].t, f, ef, c, ec);
  }
  printf(
      "  max error: fitted %.1f%%, current %.1f%%\n", max_fitted, max_current);
  for (int j = 0; j < num_params; ++j) {
    printf("  %s: fitted %.3g, current %.3g%s\n", ps[j].name, x[j],
        *param_ref(&current, &ps[j]),
        (x[j] < 0) ? " (negative: the samples do not determine it)" : "");
    *param_ref(fitted, &ps[j]) = x[j];
  }
}

// Median over the calls of the mean over the threads of the time in us that a
// tile spends outside its zAIU call when M is split, as in zdnnx_matmul_op.
// c is A[T * m, K] x B[K, N], split into T tiles of m rows, one per thread.
// Before each call, the inputs are rewritten from the T threads, as if they
// were the output of a previous op on T zAIUs.
static double time_tile_copies(
    Case *c, int T, uint32_t m, int iters, int warmup, double *times) {
  Tensor *t = c->t;
  zdnnx_split_info si_a, si_b, si_c, si_y;
  zdnnx_prepare_split_info(&si_a, &t[0].zt, 0, 0, m, 0, "A");
  zdnnx_prepare_split_info(&si_b, &t[1].zt, 0, 0, 0, 0, "B");
  zdnnx_prepare_split_info(&si_c, &t[2].zt, 0, 0, 0, 0, "C");
  zdnnx_prepare_split_info(&si_y, &t[3].zt, 0, 0, m, 0, "Y");
  double *outside = malloc(T * sizeof(double));
  for (int it = -warmup; it < iters; ++it) {
    scatter_inputs(c, T);
#pragma omp parallel for num_threads(T)
    for (int i = 0; i < T; ++i) {
      double t0 = now_us();
      zdnnx_tile ta, tb, tc, ty;
      zdnnx_set_tile(&si_a, &ta, NULL, 0, 0, i, 0);
      zdnnx_set_tile(&si_b, &tb, NULL, 0, 0, 0, 0);
      zdnnx_set_tile(&si_c, &tc, NULL, 0, 0, 0, 0);
      zdnnx_set_tile(&si_y, &ty, NULL, 0, 0, i, 0);
      zdnnx_copy_data_to_tile(&ta);
      zdnnx_copy_data_to_tile(&tb);
      zdnnx_copy_data_to_tile(&tc);
      double t1 = now_us();
      CHECK_ZDNN(zdnnx_matmul_op(
          &ta.data, &tb.data, &tc.data, MATMUL_OP_ADDITION, &ty.data));
      double t2 = now_us();
      zdnnx_copy_data_to_full(&ty);
      zdnnx_free_tile_buffer(&ta);
      zdnnx_free_tile_buffer(&tb);
      zdnnx_free_tile_buffer(&tc);
      zdnnx_free_tile_buffer(&ty);
      outside[i] = (t1 - t0) + (now_us() - t2);
    }
    double sum = 0;
    for (int i = 0; i < T; ++i)
      sum += outside[i];
    if (it >= 0)
      times[it] = sum / T;
  }
  free(outside);
  qsort(times, iters, sizeof(double), cmp_double);
  return times[iters / 2];
}

// The matmuls A[m,K] x B[K,n] are formed from every m and (K, n) pair in the
// lists below. Each list ends with a zero sentinel.
typedef struct {
  uint32_t m[9];
  uint32_t kn[8][2];
} ShapeGroup;

// Measure the samples of kind for the matmuls A[M,K] x B[K,n] of the groups,
// each sample once: the matmul on one zAIU, or the copies of its T tiles along
// M on T threads, with M / T rows each, rounded up to 32. Copies skip the
// matmuls with fewer than 32 rows per tile, or with K and n of one stick (64
// elements), which have no copy.
static int measure_shapes(FitKind kind, const ShapeGroup *g, int num_groups,
    int T, int iters, int warmup, double *times, Sample *s) {
  int num = 0;
  for (int i = 0; i < num_groups; ++i)
    for (int a = 0; a < LEN(g[i].m) && g[i].m[a]; ++a)
      for (int b = 0; b < LEN(g[i].kn) && g[i].kn[b][0]; ++b) {
        uint32_t m = g[i].m[a], K = g[i].kn[b][0], n = g[i].kn[b][1];
        if (kind == FIT_COPY) {
          if (m < 32 * (uint32_t)T || (K <= 64 && n <= 64))
            continue;
          m = (m + 32 * T - 1) / (32 * T) * 32;
        }
        int j = 0;
        while (j < num && (s[j].m != m || s[j].K != K || s[j].n != n))
          ++j;
        if (j < num)
          continue;
        if (num == MAX_SAMPLES) {
          fprintf(stderr, "too many samples\n");
          exit(2);
        }
        Sample *x = &s[num++];
        *x = (Sample){.m = m, .K = K, .n = n};
        Case c = {0};
        if (kind == FIT_COPY) {
          make_matmul(&c, 1, T * m, K, n);
          x->t = time_tile_copies(&c, T, m, iters, warmup, times);
          snprintf(x->shape, sizeof(x->shape), "%d tiles A[%u,%u] x B[%u,%u]",
              T, m, K, K, n);
        } else {
          if (kind == FIT_QMATMUL)
            make_qmatmul(&c, 1, m, K, n);
          else
            make_matmul(&c, 1, m, K, n);
          x->t = time_case(&c, 1, iters, warmup, false, times);
          snprintf(
              x->shape, sizeof(x->shape), "A[%u,%u] x B[%u,%u]", m, K, K, n);
        }
        free_case(&c);
      }
  return num;
}

// Measure the cost of the parallel region of zdnnx_matmul_op, or of
// zdnnx_quantized_matmul_op if quantized, on T threads, each bound to its own
// zAIU, when p of them run a tile, for p = 2 to T: the time of
// A[1,K] x B[K,p*w] on T threads, which the cost model splits into p tiles of
// w columns, minus the time of one such tile on one zAIU. This includes the
// work of the op to split the matmul, and any slowdown of the tiles when p
// zAIUs run at the same time. Skip the p for which the cost model chooses
// another split. The fp16 tiles are A[1,4096] x B[4096,64]; the quantized ones
// A[1,2048] x B[2048,128], as the zAIU computes 128 int8 columns at a time.
static int measure_regions(
    bool quantized, int T, int iters, int warmup, double *times, Sample *s) {
  const uint32_t K = quantized ? 2048 : 4096, w = quantized ? 128 : 64;
  zdnnx_matmul_tile_cost_fn cost = quantized
                                       ? zdnnx_get_quantized_matmul_tile_cost
                                       : zdnnx_get_matmul_tile_cost;
  Case tile = {0};
  if (quantized)
    make_qmatmul(&tile, 1, 1, K, w);
  else
    make_matmul(&tile, 1, 1, K, w);
  double single = time_case(&tile, 1, iters, warmup, false, times);
  free_case(&tile);
  int num = 0;
  for (int p = 2; p <= T; ++p) {
    uint32_t ts_e2, ts_e1;
    zdnnx_choose_matmul_tile_sizes(
        1, 1, K, p * w, T, cost, true, 64, &ts_e2, &ts_e1);
    if (ts_e2 || ts_e1 != w) {
      printf("  skipping %s %d of %d threads busy: not split into %d tiles\n",
          quantized ? "int8 B," : "fp16,", p, T, p);
      continue;
    }
    Case c = {0};
    if (quantized)
      make_qmatmul(&c, 1, 1, K, p * w);
    else
      make_matmul(&c, 1, 1, K, p * w);
    Sample *x = &s[num++];
    *x = (Sample){
        .p = p, .t = time_case(&c, T, iters, warmup, false, times) - single};
    snprintf(x->shape, sizeof(x->shape), "%s %d of %d threads busy",
        quantized ? "int8 B," : "fp16,", p, T);
    free_case(&c);
  }
  return num;
}

// Measure the parameters of the zdnnx cost model on this machine and print them
// as ZDNNX_COST_PARAMS: fit the tile parameters on tiles on one zAIU, and the
// copy and region parameters on matmuls split over T threads. The model has
// one region cost for both matmul ops, so it is fitted on the regions of both.
// With T = 1, the copy and region parameters keep their current values.
//
// Tile shapes come from the stickified tensor sizes in z17 profiles of the
// models listed below, across their sequence lengths and batch sizes:
// m is rounded up to 32 rows, K to 32 or 64 elements, and n to 64 columns, so a
// one-row matmul has m = 32. Copy samples use fp16 matmuls split along M into T
// tiles; region samples use the matmuls in measure_regions. Add matmuls from
// new models to the groups below to include them in calibration. Each sample is
// the median of iters runs after warmup runs. The cost_model.c defaults were
// measured with -t 8 -n 500 -w 20; fewer runs make the fixed costs vary more.
static void calibrate_cost_model(int T, int iters, int warmup) {
  static const ShapeGroup mm_groups[] = {
      // EuroBERT/EuroBERT-210m (seq 32 to 2048), google-bert/bert-base-uncased,
      // distilbert/distilbert-base-uncased-finetuned-sst-2-english,
      // almanach/camembert-base and
      // ibm-granite/granite-embedding-278m-multilingual (seq 32 to 512).
      {{32, 64, 128, 256, 384, 512, 1024, 2048},
          {{768, 768}, {768, 3072}, {3072, 768}}},
      // ibm-granite/granite-embedding-311m-multilingual-r2 (seq 32 to 2048).
      {{32, 64, 128, 256, 384, 512, 1024, 2048},
          {{768, 768}, {768, 1152}, {768, 2304}, {1152, 768}}},
      // ibm-granite/granite-embedding-97m-multilingual-r2 (seq 32 to 2048).
      {{32, 64, 128, 256, 384, 512, 1024, 2048},
          {{384, 384}, {384, 1152}, {384, 1536}, {1536, 384}}},
      // Matmuls with m and K of at most 32 and n = seq in EuroBERT-210m,
      // granite-embedding-311m-multilingual-r2,
      // granite-embedding-97m-multilingual-r2 and granite-4.0-350m.
      {{32}, {{32, 64}, {32, 128}, {32, 256}, {32, 384}, {32, 512}, {32, 1024},
                 {32, 2048}}},
      // ibm-granite/granite-4.0-350m (seq 512 to 2048, and one row), and the
      // last layer of onnxmodelzoo/resnet50-v1-12 (batch 1 to 8),
      // A[1,2048] x B[2048,1000].
      {{32, 512, 1024, 2048}, {{2048, 1024}}},
      // ccf_lstm_dyn_tf2onnx_new (batch 7, seq 128 to 256).
      {{896, 1344, 1792}, {{224, 64}}},
  };
  static const ShapeGroup qmm_groups[] = {
      // ibm-granite/granite-4.0-350m with int8 weights (seq 512 to 2048, and
      // one row), and its output layer over the 100352 tokens of the
      // vocabulary, which takes one row.
      {{32, 512, 1024, 2048}, {{1024, 256}, {1024, 1024}, {1024, 2048}}},
      {{32}, {{1024, 100352}}},
  };
  static const Param mm_params[] = {PARAM(mm_call_us), PARAM(mm_mac_us),
      PARAM(mm_a_elem_us), PARAM(mm_b_elem_us), PARAM(mm_y_elem_us)};
  static const Param qmm_params[] = {PARAM(qmm_call_us), PARAM(qmm_mac_us),
      PARAM(qmm_b_elem_us), PARAM(qmm_a_elem_us)};
  static const Param copy_params[] = {PARAM(copy_a_kb_us), PARAM(copy_y_kb_us)};
  static const Param region_params[] = {
      PARAM(region_us), PARAM(region_thread_us)};
  double *times = malloc(iters * sizeof(double));
  Sample s[MAX_SAMPLES];
  zdnnx_cost_params fitted = *zdnnx_get_cost_params();
  printf("zdnnx cost model calibration: %d iters, %d warmup, median us\n",
      iters, warmup);
  printf("\nfp16 matmul tiles on one zAIU\n");
  int n = measure_shapes(
      FIT_MATMUL, mm_groups, LEN(mm_groups), T, iters, warmup, times, s);
  fit_cost_params(FIT_MATMUL, mm_params, LEN(mm_params), s, n, &fitted);
  printf("\nquantized matmul tiles, B in int8, on one zAIU\n");
  n = measure_shapes(
      FIT_QMATMUL, qmm_groups, LEN(qmm_groups), T, iters, warmup, times, s);
  fit_cost_params(FIT_QMATMUL, qmm_params, LEN(qmm_params), s, n, &fitted);
  printf("\ncopies of the A and Y tiles when M is split\n");
  n = (T > 1) ? measure_shapes(FIT_COPY, mm_groups, LEN(mm_groups), T, iters,
                    warmup, times, s)
              : 0;
  fit_cost_params(FIT_COPY, copy_params, LEN(copy_params), s, n, &fitted);
  printf("\nparallel regions without the work of the tiles\n");
  n = measure_regions(false, T, iters, warmup, times, s);
  n += measure_regions(true, T, iters, warmup, times, s + n);
  fit_cost_params(FIT_REGION, region_params, LEN(region_params), s, n, &fitted);
  printf("\nZDNNX_COST_PARAMS=");
  zdnnx_print_cost_params(stdout, &fitted);
  free(times);
}

static Case cases[MAX_CASES];
static int num_cases = 0;

static Case *new_case(const char *name) {
  if (num_cases == MAX_CASES) {
    fprintf(stderr, "too many cases\n");
    exit(2);
  }
  Case *c = &cases[num_cases++];
  snprintf(c->name, sizeof(c->name), "%s", name);
  return c;
}

static void usage(const char *prog) {
  fprintf(stderr,
      "usage: %s [-t 1,8] [-n iters] [-w warmup] [-f filter]\n"
      "         [-m M,K,N[,B]] [-q M,K,N[,B]] [-o ops] [-e M,N[,E2,E1]]\n"
      "         [-s B,S,SK[,BM]] [-c N,H,W,C,KH,KW,OC[,S[,P]]] [-r] [-k]\n"
      "  -m: add a matmul case [B,M,K]x[K,N], B defaults to 1\n"
      "  -q: add a quantized matmul case [B,M,K]x[K,N] (int8 weights)\n"
      "  -o: ops of the next -e cases, from add,mul,sigmoid,gelu,invsqrt,\n"
      "      relu,tanh (default add,sigmoid)\n"
      "  -e: add -o cases [1,M,N] 3DS, or [M,N,E2,E1] 4D\n"
      "  -s: add an sdpa3d case Q [B,S,64], K,V [B,SK,64], Mask [BM,S,SK]\n"
      "  -c: add a conv2d case (zdnn, split over N by the bench), stride S\n"
      "      (default 1), padding P 1 SAME (default) or 0 VALID\n"
      "  -r: before each call, rewrite the inputs from as many threads as "
      "the call uses\n"
      "  -k: measure the parameters of the zdnnx cost model on this machine,\n"
      "      the copies and regions with the largest -t thread count, and\n"
      "      print them as ZDNNX_COST_PARAMS\n"
      "  The cases of -m, -q, -e, -s and -c are named c_<op>, they can be\n"
      "  given more than once.\n",
      prog);
  exit(2);
}

static void add_eltwise_cases(const char *ops, const uint32_t *ew, int rank) {
  char buf[128], shape[96];
  if (rank == 3)
    snprintf(shape, sizeof(shape), "[1,%u,%u] 3DS", ew[0], ew[1]);
  else
    snprintf(
        shape, sizeof(shape), "[%u,%u,%u,%u] 4D", ew[0], ew[1], ew[2], ew[3]);
  snprintf(buf, sizeof(buf), "%s", ops);
  for (char *tok = strtok(buf, ","); tok; tok = strtok(NULL, ",")) {
    size_t k = 0;
    while (k < NUM_ELTWISE_OPS && strcmp(tok, eltwise_ops[k].name))
      ++k;
    if (k == NUM_ELTWISE_OPS) {
      fprintf(stderr, "unknown op %s\n", tok);
      exit(2);
    }
    char name[16];
    snprintf(name, sizeof(name), "c_%s", tok);
    Case *c = new_case(name);
    snprintf(c->shape, sizeof(c->shape), "%s", shape);
    if (rank == 3)
      make_eltwise(c, eltwise_ops[k].kind, eltwise_ops[k].num_inputs, ZDNN_3DS,
          3, DIMS(1, ew[0], ew[1]));
    else
      make_eltwise(
          c, eltwise_ops[k].kind, eltwise_ops[k].num_inputs, ZDNN_4D, 4, ew);
  }
}

int main(int argc, char **argv) {
  int thread_counts[MAX_THREAD_COUNTS] = {1, 8};
  int num_counts = 2;
  int iters = 50, warmup = 5;
  const char *filter = NULL;
  const char *ops = "add,sigmoid";
  bool remote = false, calibrate = false;

  zdnnx_init();
  if (!zdnn_is_nnpa_installed()) {
    printf("NNPA is not installed, skipping.\n");
    return 0;
  }
  srand(42);

  // Shapes from the granite-embedding-97m seq512 profile (count per inference).
  static const char *builtin[][2] = {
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
  for (int i = 0; i < 9; ++i) {
    Case *c = new_case(builtin[i][0]);
    snprintf(c->shape, sizeof(c->shape), "%s", builtin[i][1]);
  }
  make_sdpa(&cases[0], 12, 512, 512, 64, 12);
  make_matmul(&cases[1], 1, 512, 384, 1152);
  make_matmul(&cases[2], 1, 512, 384, 1536);
  make_matmul(&cases[3], 1, 512, 1536, 384);
  make_matmul(&cases[4], 1, 512, 384, 384);
  make_eltwise(&cases[5], ADD, 2, ZDNN_3DS, 3, DIMS(1, 512, 384));
  make_eltwise(&cases[6], ADD, 2, ZDNN_4D, 4, DIMS(1, 12, 512, 32));
  make_eltwise(&cases[7], MUL, 2, ZDNN_3DS, 3, DIMS(1, 512, 1536));
  make_eltwise(&cases[8], SIGMOID, 1, ZDNN_3DS, 3, DIMS(1, 512, 1536));

  for (int i = 1; i < argc; ++i) {
    bool has_arg = i + 1 < argc;
    if (!strcmp(argv[i], "-r")) {
      remote = true;
      continue;
    }
    if (!strcmp(argv[i], "-k")) {
      calibrate = true;
      continue;
    }
    if (!has_arg)
      usage(argv[0]);
    char *arg = argv[++i];
    uint32_t d[9] = {0};
    if (!strcmp(argv[i - 1], "-t")) {
      num_counts = 0;
      for (char *tok = strtok(arg, ","); tok && num_counts < MAX_THREAD_COUNTS;
           tok = strtok(NULL, ","))
        thread_counts[num_counts++] = atoi(tok);
    } else if (!strcmp(argv[i - 1], "-n")) {
      iters = atoi(arg);
    } else if (!strcmp(argv[i - 1], "-w")) {
      warmup = atoi(arg);
    } else if (!strcmp(argv[i - 1], "-f")) {
      filter = arg;
    } else if (!strcmp(argv[i - 1], "-o")) {
      ops = arg;
    } else if (!strcmp(argv[i - 1], "-m") || !strcmp(argv[i - 1], "-q")) {
      bool quantized = argv[i - 1][1] == 'q';
      d[3] = 1;
      if (sscanf(arg, "%u,%u,%u,%u", &d[0], &d[1], &d[2], &d[3]) < 3)
        usage(argv[0]);
      Case *c = new_case(quantized ? "c_qmm" : "c_mm");
      snprintf(c->shape, sizeof(c->shape), "[%u,%u,%u]x[%u,%u]", d[3], d[0],
          d[1], d[1], d[2]);
      if (quantized)
        make_qmatmul(c, d[3], d[0], d[1], d[2]);
      else
        make_matmul(c, d[3], d[0], d[1], d[2]);
    } else if (!strcmp(argv[i - 1], "-e")) {
      int n = sscanf(arg, "%u,%u,%u,%u", &d[0], &d[1], &d[2], &d[3]);
      if (n != 2 && n != 4)
        usage(argv[0]);
      add_eltwise_cases(ops, d, (n == 2) ? 3 : 4);
    } else if (!strcmp(argv[i - 1], "-s")) {
      int n = sscanf(arg, "%u,%u,%u,%u", &d[0], &d[1], &d[2], &d[3]);
      if (n < 3 || (n == 4 && (!d[3] || d[0] % d[3])))
        usage(argv[0]);
      if (n == 3)
        d[3] = d[0];
      Case *c = new_case("c_sdpa");
      snprintf(c->shape, sizeof(c->shape),
          "Q [%u,%u,64] K,V [%u,%u,64] Mask [%u]", d[0], d[1], d[0], d[2],
          d[3]);
      make_sdpa(c, d[0], d[1], d[2], 64, d[3]);
    } else if (!strcmp(argv[i - 1], "-c")) {
      d[7] = 1;
      d[8] = 1;
      int n = sscanf(arg, "%u,%u,%u,%u,%u,%u,%u,%u,%u", &d[0], &d[1], &d[2],
          &d[3], &d[4], &d[5], &d[6], &d[7], &d[8]);
      if (n < 7 || !d[7])
        usage(argv[0]);
      zdnn_pool_padding padding = d[8] ? SAME_PADDING : VALID_PADDING;
      Case *c = new_case("c_conv");
      snprintf(c->shape, sizeof(c->shape), "[%u,%u,%u,%u] k%ux%u->%u s%u %s",
          d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
          d[8] ? "same" : "valid");
      make_conv2d(c, d, d[7], padding);
    } else {
      usage(argv[0]);
    }
  }

  int max_threads = 1;
  for (int k = 0; k < num_counts; ++k)
    if (thread_counts[k] > max_threads)
      max_threads = thread_counts[k];
  if (calibrate) {
    calibrate_cost_model(max_threads, iters, warmup);
    for (int ci = 0; ci < num_cases; ++ci)
      free_case(&cases[ci]);
    return 0;
  }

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
      med[k] = time_case(c, thread_counts[k], iters, warmup, remote, times);
      // zdnnx_sdpa_3d and the conv2d batch views do not mark the output as
      // transformed.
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
  print_placement(max_threads);
  for (int ci = 0; ci < num_cases; ++ci)
    free_case(&cases[ci]);
  return failures ? 1 : 0;
}
