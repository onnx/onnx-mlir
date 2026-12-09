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

#include "cost_model.h"
#include "zdnnx.h"
#include "zdnnx_private.h"

// Consider a matmul Y[M,N] = A[M,K] x B[K,N] + C[N], split into tiles that each
// compute Y[m,n] = A[m,K] x B[K,n] + C[n] on one zAIU. Return the time in us
// that the CPU spends copying the A tile into a buffer and the Y tile back,
// which happens only when M is split (split_m): A[m,K] is copied if K spans
// more than one stick (64 elements), at about 0.05 us/KB, and Y[m,n] if n
// does, at about 0.03 us/KB, when the data was written by other chips.
// Otherwise a tile is a view of the full tensor. m is a multiple of 32, i.e.
// whole stick pages of 32 rows.
static double get_matmul_copy_cost(
    uint32_t m, uint32_t K, uint32_t n, bool split_m) {
  double t = 0;
  double stick_kb = AIU_BYTES_PER_STICK / 1024.;
  uint32_t k_sticks = CEIL(K, AIU_2BYTE_CELLS_PER_STICK);
  uint32_t n_sticks = CEIL(n, AIU_2BYTE_CELLS_PER_STICK);
  if (split_m && k_sticks > 1)
    t += 0.05 * stick_kb * m * k_sticks;
  if (split_m && n_sticks > 1)
    t += 0.03 * stick_kb * m * n_sticks;
  return t;
}

double zdnnx_get_matmul_tile_cost(
    uint32_t m, uint32_t K, uint32_t n, bool split_m) {
  // The zAIU processes A and Y in whole stick pages of 32 rows, so m = 1 costs
  // as much as m = 32.
  m = CEIL(m, AIU_STICKS_PER_PAGE) * AIU_STICKS_PER_PAGE;
  double t = 3.2 + 0.483e-6 * m * K * n + 0.0287e-3 * m * K;
  return t + get_matmul_copy_cost(m, K, n, split_m);
}

double zdnnx_get_quantized_matmul_tile_cost(
    uint32_t m, uint32_t K, uint32_t n, bool split_m) {
  m = CEIL(m, AIU_STICKS_PER_PAGE) * AIU_STICKS_PER_PAGE;
  uint32_t n128 = CEIL(n, 128) * 128;
  uint32_t n64 = CEIL(n, AIU_2BYTE_CELLS_PER_STICK) * AIU_2BYTE_CELLS_PER_STICK;
  double t =
      1.04 + 0.283e-6 * m * K * n128 + 3.56e-6 * K * n64 + 2.03e-6 * m * K;
  return t + get_matmul_copy_cost(m, K, n, split_m);
}

// Time in us to start and join an OpenMP parallel region on p threads, each
// bound to its own zAIU, without the work: 2.4 us on 2 threads, 3.4 on 4 and
// 5.2 on 8, measured with quantized matmul tiles of known cost.
static double get_region_cost(uint32_t p) { return 1.6 + 0.45 * p; }

void zdnnx_choose_matmul_tile_sizes(uint32_t BT, uint32_t M, uint32_t K,
    uint32_t N, uint32_t num_threads, zdnnx_matmul_tile_cost_fn cost,
    bool can_split_m, uint32_t n_unit, uint32_t *ts_e2, uint32_t *ts_e1) {
  double best =
      CEIL(BT, num_threads) * cost(M, K, N, false) +
      ((BT > 1) ? get_region_cost((BT < num_threads) ? BT : num_threads) : 0);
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
          CEIL(num_tiles, num_threads) * cost(tm, K, tn, MT > 1) +
          get_region_cost((num_tiles < num_threads) ? num_tiles : num_threads);
      if (t < best) {
        best = t;
        *ts_e2 = (MT > 1) ? tm : 0;
        *ts_e1 = (NT > 1) ? tn : 0;
      }
    }
  }
}

#endif // ZDNNX_WITH_OMP
