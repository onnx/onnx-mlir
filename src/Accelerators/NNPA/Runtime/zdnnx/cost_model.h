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

// Time in us of a matmul tile Y[m,n] = A[m,K] x B[K,n] + C[n] on one z17 zAIU,
// plus the time that the CPU spends copying the A and Y tiles when M is split
// (split_m). A linear fit on measurements of 14 shapes, with terms for a fixed
// cost, the multiply-adds (m * K * n) and the reads of A (m * K); within 10%
// for most shapes.
double zdnnx_get_matmul_tile_cost(
    uint32_t m, uint32_t K, uint32_t n, bool split_m);

// Time in us of a quantized matmul tile Y[m,n] = A[m,K] x B[K,n] + C[n], with B
// in int8, on one z17 zAIU, plus the time that the CPU spends copying the A and
// Y tiles when M is split (split_m). A linear fit on measurements of 20 shapes
// with K = 1024 and 2048, with terms for a fixed cost, the multiply-adds, the
// reads of B and the reads of A; within 7% for most shapes. The zAIU computes
// 128 int8 columns of B at a time (n128) and reads B in sticks of 64 columns
// (n64).
double zdnnx_get_quantized_matmul_tile_cost(
    uint32_t m, uint32_t K, uint32_t n, bool split_m);

typedef double (*zdnnx_matmul_tile_cost_fn)(
    uint32_t m, uint32_t K, uint32_t n, bool split_m);

// For BT batches of a matmul Y[M,N] = A[M,K] x B[K,N] + C[N], choose the tile
// sizes along M (ts_e2) and N (ts_e1), 0 for no split, that minimize the time
// of the thread with the most tiles, as estimated by `cost` per tile, on
// num_threads threads, one per zAIU. Tiles along N need no copy but repeat the
// reads of A and the fixed cost on every zAIU, so tiles along M win when K is
// large or N has too few sticks (64 columns each) for all threads. On 8 zAIUs,
// A[512,1536] x B[1536,384] gets 8 tiles of 64 rows (6 tiles of 64 columns
// would leave 2 zAIUs idle), and A[512,384] x B[384,1536] 8 tiles of 192
// columns. Small matmuls may use fewer tiles than threads. M is split only if
// can_split_m, and N tiles are multiples of n_unit columns.
void zdnnx_choose_matmul_tile_sizes(uint32_t BT, uint32_t M, uint32_t K,
    uint32_t N, uint32_t num_threads, zdnnx_matmul_tile_cost_fn cost,
    bool can_split_m, uint32_t n_unit, uint32_t *ts_e2, uint32_t *ts_e1);

#endif // ZDNNX_WITH_OMP

#endif // ZDNNX_COST_MODEL_H
