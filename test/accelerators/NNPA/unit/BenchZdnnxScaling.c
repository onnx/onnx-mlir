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
//                          [-m M,K,N[,B]] [-q M,K,N[,B]] [-o ops]
//                          [-e M,N[,E2,E1]] [-s B,S,SK[,BM]]
//                          [-c N,H,W,C,KH,KW,OC[,S[,P]]] [-r]
//
//===----------------------------------------------------------------------===//

#define _GNU_SOURCE
#include <math.h>
#include <omp.h>
#include <sched.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "chip_binding.h"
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

// zdnnx has no Conv2D: call zdnn, on batch slices from num_threads threads
// bound as zdnnx binds its own, to show what a batch split would give.
static zdnn_status run_conv2d(Case *c, int num_threads) {
  Tensor *t = c->t;
  uint32_t n = t[0].zt.transformed_desc->dim4;
  int parts = (num_threads < (int)n) ? num_threads : (int)n;
  if (parts <= 1)
    return zdnn_conv2d(&t[0].zt, &t[1].zt, &t[2].zt, c->padding, c->stride,
        c->stride, CONV2D_ACT_NONE, NULL, &t[3].zt);
  zdnn_status status = ZDNN_OK;
  int master_chip = zdnnx_get_master_chip();
#pragma omp parallel for num_threads(parts)
  for (int p = 0; p < parts; ++p) {
    zdnnx_bind_zaiu_thread(master_chip);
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
      "         [-s B,S,SK[,BM]] [-c N,H,W,C,KH,KW,OC[,S[,P]]] [-r]\n"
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
  bool remote = false;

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

  printf("zdnnx scaling benchmark: %d iters, %d warmup, median us/call\n",
      iters, warmup);
  printf("%-12s", "op");
  for (int k = 0; k < num_counts; ++k)
    printf("  %7dT", thread_counts[k]);
  for (int k = 1; k < num_counts; ++k)
    printf("  x(%dT)", thread_counts[k]);
  printf("  check  shape\n");

  int max_threads = 1;
  for (int k = 0; k < num_counts; ++k)
    if (thread_counts[k] > max_threads)
      max_threads = thread_counts[k];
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
        CHECK_ZDNN(run_case(c, thread_counts[k]));
      for (int i = 0; i < iters; ++i) {
        if (remote)
          scatter_inputs(c, thread_counts[k]);
        double t0 = now_us();
        CHECK_ZDNN(run_case(c, thread_counts[k]));
        times[i] = now_us() - t0;
      }
      qsort(times, iters, sizeof(double), cmp_double);
      med[k] = times[iters / 2];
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
  // After the runs, as zdnnx binds its threads in its first regions.
  print_placement(max_threads);
  for (int ci = 0; ci < num_cases; ++ci)
    for (int i = 0; i < cases[ci].num_tensors; ++i)
      zdnn_free_ztensor_buffer(&cases[ci].t[i].zt);
  return failures ? 1 : 0;
}
