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

// Parameters of the cost model, in us per unit of the term that they multiply.
// Consider a matmul Y[M,N] = A[M,K] x B[K,N] + C[N], split into tiles that each
// compute Y[m,n] = A[m,K] x B[K,n] + C[n] on one zAIU. The time of a tile is a
// sum of terms, each a parameter times a count such as the number of
// multiply-adds m * K * n, so the parameters can be fitted by linear least
// squares on measured times. The defaults were measured on z17.
// BenchZdnnxScaling -k measures them on the current machine and prints them in
// the form that the environment variable ZDNNX_COST_PARAMS takes: a comma
// separated list of name=value, such as
// ZDNNX_COST_PARAMS=mm_call_us=3.2,region_us=1.6, where the names are those of
// the fields below. Fields not in the list keep their defaults.
typedef struct {
  // fp16 tile: a fixed cost per call, and costs per multiply-add (m * K * n),
  // per element of A read (m * K), per element of B read (K * n) and per
  // element of Y written (m * n).
  double mm_call_us, mm_mac_us, mm_a_elem_us, mm_b_elem_us, mm_y_elem_us;
  // Quantized tile, with B in int8: a fixed cost per call, and costs per
  // multiply-add, per element of B read (K * n) and per element of A read.
  double qmm_call_us, qmm_mac_us, qmm_b_elem_us, qmm_a_elem_us;
  // When M is split, the CPU copies the A tile into a buffer and the Y tile
  // back to Y: cost per KB of each copy, when the data was written by other
  // chips.
  double copy_a_kb_us, copy_y_kb_us;
  // Start and join of an OpenMP parallel region with p threads, each bound to
  // its own zAIU, without the work: a fixed cost and a cost per thread.
  double region_us, region_thread_us;
} zdnnx_cost_params;

// Return the z17 defaults, overridden by ZDNNX_COST_PARAMS.
const zdnnx_cost_params *zdnnx_get_cost_params(void);

// Print params to f in the form that ZDNNX_COST_PARAMS takes.
void zdnnx_print_cost_params(FILE *f, const zdnnx_cost_params *params);

// Time in us of a matmul tile Y[m,n] = A[m,K] x B[K,n] + C[n] on one zAIU, plus
// the time that the CPU spends copying the A and Y tiles when M is split
// (split_m). The zAIU processes A and Y in whole stick pages of 32 rows and
// reads B and writes Y in sticks of 64 columns, so m is rounded up to 32, and
// n to 64 for the reads of B and the writes of Y. On z17, the defaults are
// within about 15% of the measured times of the matmuls of the models that
// om-benchmark runs.
double zdnnx_get_matmul_tile_cost(const zdnnx_cost_params *params, uint32_t m,
    uint32_t K, uint32_t n, bool split_m);

// Time in us of a quantized matmul tile Y[m,n] = A[m,K] x B[K,n] + C[n], with B
// in int8, on one zAIU, plus the time that the CPU spends copying the A and Y
// tiles when M is split (split_m). The zAIU computes 128 int8 columns of B at a
// time and reads B in sticks of 64 columns, so n is rounded up to 128 for the
// multiply-adds and to 64 for the reads of B. On z17, the defaults are within
// about 15% of the measured times of the quantized matmuls of the models that
// om-benchmark runs.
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
