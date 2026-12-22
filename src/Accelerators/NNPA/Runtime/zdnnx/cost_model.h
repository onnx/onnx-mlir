/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===-------------------------- cost_model.h ------------------------------===//
//
// Copyright 2026 The IBM Research Authors.
//
// =============================================================================
//
// Cost model of the matmul tiles that zdnnx parallel regions run on the
// zAIUs, used to choose how to split a matmul.
//
//===----------------------------------------------------------------------===//

#ifndef ZDNNX_COST_MODEL_H
#define ZDNNX_COST_MODEL_H

#ifdef ZDNNX_WITH_OMP

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

// Scope of the model. It chooses only the M and N tile sizes of fp16 and
// quantized matmuls Y[M,N] = A[M,K] x B[K,N] + C[N], and only when splitting
// the batches alone does not give a tile to every zAIU, M and N each fit in
// one zAIU call, and, for fp16, neither A nor B is transposed. It then picks
// the split with the smallest time of the thread with the most tiles, i.e.
// the number of rounds of tiles times the time of a tile, plus the time of
// the parallel region. It does not model:
// - elementwise ops, softmax and SDPA, which split by fixed thresholds or into
//   one tile per thread;
// - the choice to split the batches alone;
// - the reads of A and B written by other chips, other than the copies of the
//   A and Y tiles;
// - the contention when all zAIUs read the same B;
// - the allocation of the tile buffers;
// - threads that share a zAIU: it assumes one thread per zAIU, while two
//   threads share one when there are more threads than chips, or when the
//   OpenMP runtime does not place the threads on distinct chips (see
//   zdnnx_get_num_zaiu_threads).
//
// Parameters, as X(name, z17 value). A tile is Y[m,n] = A[m,K] x B[K,n] + C[n]
// on one zAIU, and its time is a sum of terms, each a parameter times a count
// such as the number of multiply-adds m * K * n, so the parameters can be
// fitted by linear least squares on measured times. The values were measured
// on z17 with one zAIU per chip. BenchZdnnxScaling -k measures them on the
// current machine and prints them in the form that the environment variable
// ZDNNX_COST_PARAMS takes: a comma separated list of name=value, such as
// ZDNNX_COST_PARAMS=mm_call_us=3.2,region_us=1.6. Parameters not in the list
// keep their z17 values.
#define ZDNNX_COST_PARAM_LIST(X)                                               \
  /* fp16 tile, in us: a fixed cost per call, and costs per multiply-add    */ \
  /* (m * K * n), per element of A read (m * K), per element of B read      */ \
  /* (K * n) and per element of Y written (m * n).                          */ \
  X(mm_call_us, 1.14)                                                          \
  X(mm_mac_us, 0.351e-6)                                                       \
  X(mm_a_elem_us, 43.4e-6)                                                     \
  X(mm_b_elem_us, 6.29e-6)                                                     \
  X(mm_y_elem_us, 49.8e-6)                                                     \
  /* Quantized tile, with B in int8, in us: a fixed cost per call, and      */ \
  /* costs per multiply-add, per element of B read (K * n) and per element  */ \
  /* of A read.                                                             */ \
  X(qmm_call_us, 0.788)                                                        \
  X(qmm_mac_us, 0.286e-6)                                                      \
  X(qmm_b_elem_us, 5.81e-6)                                                    \
  X(qmm_a_elem_us, 1.41e-6)                                                    \
  /* When M is split, the CPU copies the A tile into a buffer and the Y     */ \
  /* tile back to Y: cost in us per KB of each copy, when the data was      */ \
  /* written by other chips.                                                */ \
  X(copy_a_kb_us, 0.0497)                                                      \
  X(copy_y_kb_us, 0.0289)                                                      \
  /* Start and join of an OpenMP parallel region with p threads, each on    */ \
  /* its own zAIU, without the work: a fixed cost and a cost per thread, in */ \
  /* us.                                                                    */ \
  X(region_us, 1.94)                                                           \
  X(region_thread_us, 0.211)                                                   \
  /* Size in KB from which an elementwise op is split over the zAIUs, and   */ \
  /* the size for tensors with fewer than 16 rows along E2, which leave     */ \
  /* most of each stick page empty. Not fitted by BenchZdnnxScaling.        */ \
  X(eltwise_split_kb, 64)                                                      \
  X(eltwise_short_split_kb, 96)

typedef struct {
#define ZDNNX_COST_PARAM_FIELD(name, z17) double name;
  ZDNNX_COST_PARAM_LIST(ZDNNX_COST_PARAM_FIELD)
#undef ZDNNX_COST_PARAM_FIELD
} zdnnx_cost_params;

// Return the z17 values, overridden by ZDNNX_COST_PARAMS.
const zdnnx_cost_params *zdnnx_get_cost_params(void);

// Whether zdnnx uses the parameters: when the process runs under Linux on z17,
// where they were measured, or when ZDNNX_COST_PARAMS is set. Otherwise,
// zdnnx splits as it did before the cost model: matmuls along N into one tile
// per zAIU, and elementwise ops from 3 MB. The machine is the one that the
// process runs on, not the target of the compiler, so a model compiled on
// another machine, or for z/OS, gets the fallback where it runs.
bool zdnnx_use_cost_params(void);

// Print params to f in the form that ZDNNX_COST_PARAMS takes.
void zdnnx_print_cost_params(FILE *f, const zdnnx_cost_params *params);

// Time in us of a matmul tile Y[m,n] = A[m,K] x B[K,n] + C[n] on one zAIU, plus
// the time that the CPU spends copying the A and Y tiles when M is split
// (split_m). The zAIU processes A and Y in whole stick pages of 32 rows and
// reads B and writes Y in sticks of 64 columns, so m is rounded up to 32, and
// n to 64 for the reads of B and the writes of Y.
double zdnnx_get_matmul_tile_cost(const zdnnx_cost_params *params, uint32_t m,
    uint32_t K, uint32_t n, bool split_m);

// Time in us of a quantized matmul tile Y[m,n] = A[m,K] x B[K,n] + C[n], with B
// in int8, on one zAIU, plus the time that the CPU spends copying the A and Y
// tiles when M is split (split_m). The zAIU computes 128 int8 columns of B at a
// time and reads B in sticks of 64 columns, so n is rounded up to 128 for the
// multiply-adds and to 64 for the reads of B.
double zdnnx_get_quantized_matmul_tile_cost(const zdnnx_cost_params *params,
    uint32_t m, uint32_t K, uint32_t n, bool split_m);

typedef double (*zdnnx_matmul_tile_cost_fn)(const zdnnx_cost_params *params,
    uint32_t m, uint32_t K, uint32_t n, bool split_m);

// Time in us to start and join an OpenMP parallel region on p threads, each
// bound to its own zAIU, without the work.
double zdnnx_get_region_cost(const zdnnx_cost_params *params, uint32_t p);

// For BT batches of a matmul Y[M,N] = A[M,K] x B[K,N] + C[N], choose the tile
// sizes along M (ts_e2) and N (ts_e1), 0 for no split, that minimize the time
// of the thread with the most tiles, as estimated by `cost` per tile with the
// parameters of zdnnx_get_cost_params, on num_threads threads, one per zAIU.
// Tiles along N need no copy but repeat the reads of A and the fixed cost on
// every zAIU, so tiles along M win when K is large or N has too few sticks (64
// columns each) for all threads. On 8 zAIUs, A[512,1536] x B[1536,384] gets 8
// tiles of 64 rows (6 tiles of 64 columns would leave 2 zAIUs idle), and
// A[512,384] x B[384,1536] 8 tiles of 192 columns. Small matmuls may use fewer
// tiles than threads. M is split only if can_split_m, and N tiles are multiples
// of n_unit columns.
void zdnnx_choose_matmul_tile_sizes(uint32_t BT, uint32_t M, uint32_t K,
    uint32_t N, uint32_t num_threads, zdnnx_matmul_tile_cost_fn cost,
    bool can_split_m, uint32_t n_unit, uint32_t *ts_e2, uint32_t *ts_e1);

#endif // ZDNNX_WITH_OMP

#endif // ZDNNX_COST_MODEL_H
