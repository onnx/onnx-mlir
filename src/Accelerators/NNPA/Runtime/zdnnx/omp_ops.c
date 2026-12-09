/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===-------------------------- omp_ops.c ---------------------------------===//
//
// Copyright 2025 The IBM Research Authors.
//
// =============================================================================
//
// Parallel operations that split ztensors into tiles and use OpenMP to run
// tiles on multiple zAIUs.
//
//===----------------------------------------------------------------------===//

#ifdef ZDNNX_WITH_OMP

#include <assert.h>
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "chip_binding.h"
#include "omp_ops.h"
#include "seq_ops.h"
#include "zdnnx.h"
#include "zdnnx_ops.h"
#include "zdnnx_private.h"

// Keep these values to avoid calling omp functions multiple times.
static uint32_t zdnnx_num_zaiu_threads = 0;
static uint32_t zdnnx_min_num_threads_per_zaiu = 0;

// -----------------------------------------------------------------------------
// Utility functions
// -----------------------------------------------------------------------------

uint32_t zdnnx_get_num_zaiu_threads() {
  if (zdnnx_num_zaiu_threads > 0)
    return zdnnx_num_zaiu_threads;

  // If OM_NUM_ZAIU_THREADS is set, use it.
  // Otherwise, use OMP_NUM_THREADS.
  const char *env_num_zaiu_threads = getenv("OM_NUM_ZAIU_THREADS");
  if (env_num_zaiu_threads != NULL) {
    zdnnx_num_zaiu_threads = atoi(env_num_zaiu_threads);
  } else {
    const char *env = getenv("OMP_NUM_THREADS");
    zdnnx_num_zaiu_threads = (env != NULL) ? atoi(env) : 1;
  }

#ifdef ZDNNX_DEBUG
  printf("[zdnnx] num_zaiu_threads: %d\n", zdnnx_num_zaiu_threads);
#endif
  return zdnnx_num_zaiu_threads;
}

void zdnnx_set_num_zaiu_threads(uint32_t num_threads) {
  zdnnx_num_zaiu_threads = num_threads;
}

// Elementwise ops on smaller tensors run on one zAIU. Splitting pays off from
// about 64 KB: on z17 with 8 zAIUs, a [1,128,384] add (96 KB) is 20% faster
// split, a [1,64,384] add (48 KB) is not. It pays off even more when the
// inputs come from a multi-zAIU op, as each zAIU then reads the part that its
// own chip wrote.
#define ZDNNX_ELTWISE_MIN_SPLIT_BYTES (64 * 1024)

// Whether an elementwise op on tensor t, whose transformed shape is `shape`
// ([E4, E3, E2, E1]), is large enough to split over the zAIUs (the AI
// accelerators, one per chip). A zAIU processes 4 KB stick pages, each holding
// 32 rows along E2 of 64 elements along E1, so a tensor with fewer than 16 rows
// along E2 leaves most of each page empty. Such a tensor runs faster on one
// zAIU up to about 80 KB, even when its data was written by other chips, so it
// is split only from 1.5 times ZDNNX_ELTWISE_MIN_SPLIT_BYTES. On z17 with 8
// threads, one per zAIU, an add on [1,1,1024] takes 2.3 us on one zAIU and 3.3
// us split, while an add on [1,32,1024] (the same 64 KB, with full pages)
// takes 4.3 and 3.4 us.
static bool is_big_eltwise_tensor(
    const zdnn_ztensor *t, const uint32_t *shape) {
  uint64_t min_bytes = ZDNNX_ELTWISE_MIN_SPLIT_BYTES;
  if (shape[E2] < 16)
    min_bytes = min_bytes * 3 / 2;
  return t->buffer_size >= min_bytes;
}

static uint32_t zdnnx_get_min_num_threads_per_zaiu() {
  if (zdnnx_min_num_threads_per_zaiu > 0)
    return zdnnx_min_num_threads_per_zaiu;
  // Fix to 1 at this moment.
  zdnnx_min_num_threads_per_zaiu = 1;
#ifdef ZDNNX_DEBUG
  printf(
      "[zdnnx] min_num_threads_per_zaiu: %d\n", zdnnx_min_num_threads_per_zaiu);
#endif
  return zdnnx_min_num_threads_per_zaiu;
}

// -----------------------------------------------------------------------------
// Matrix multiplication
// -----------------------------------------------------------------------------

static inline zdnn_status compute_tile_sizes_for_matmul(
    const zdnn_ztensor *input_a, const zdnn_ztensor *input_b,
    const zdnn_ztensor *input_c, uint32_t *ts_e4, uint32_t *ts_e2,
    uint32_t *ts_e1, bool *split_bs_only, bool *split_m, bool *split_n) {
  // For a MatMul of A(BS,M,K)*B(K,N)+C(N),
  // - BS is e4 in (e4, e3, e2, e1), M is e2 and N is e1.
  //
  // An ideal case is that only batch size is tiled by the number of zaius.
  // Otherwise, we should tile other dimensions such as M and/or N.
  // When tiling M is needed, we will tile the batch size by unit 1 to minimize
  // data copy.
  //
  // A is tiled only if M exceeds MDIS because splitting A is expensive. In such
  // a case, we split A into X small tiles each of 8192 elements along M and
  // create X threads to copy the tiles. Once a tile is available we can start
  // the computation immediately.
  //
  // B is tiled based on the number of zAIUs. Splitting B is no-data-copy if E4
  // == 1.
  // - If A does not exceed MDIS, there is no A-based parallelism and the full A
  // is shared among multiple zAIUs.
  // - If A exceeds MDIS, it is tiled. In this case, threads for the outter loop
  // for A tiles are spread over multiple zAIUs and all threads for the inner
  // loop for B tiles share the same zAIU.
  uint32_t mdis_e1 = zdnnx_get_nnpa_max_dim_size(E1);
  uint32_t mdis_e2 = zdnnx_get_nnpa_max_dim_size(E2);
  uint32_t num_zaiu_threads = zdnnx_get_num_zaiu_threads();
  uint32_t num_threads_per_zaiu = zdnnx_get_min_num_threads_per_zaiu();
  uint32_t BS = zdnnx_get_transformed_dim(input_a, E4);
  uint32_t M = zdnnx_get_transformed_dim(input_a, E2);
  uint32_t K = zdnnx_get_transformed_dim(input_a, E1);
  uint32_t N = zdnnx_get_transformed_dim(input_b, E1);

  if (K > mdis_e1) {
    printf("[zdnnx] matmul: K (%d) exceeds MDIS (%d)\n", K, mdis_e1);
    return ZDNN_EXCEEDS_MDIS;
  }

  bool enoughBS = (num_zaiu_threads == 1 && BS >= num_threads_per_zaiu) ||
                  (num_zaiu_threads > 1 && BS >= num_zaiu_threads);
  bool exceedM = M > mdis_e2;
  bool exceedN = N > mdis_e1;

  // Set tile_size for BS.
  if (enoughBS && !exceedM && !exceedN) {
    // Only splitting BS is enough.
    uint32_t num_tiles_per_e4 = num_zaiu_threads;
    if (num_zaiu_threads == 1)
      num_tiles_per_e4 = num_threads_per_zaiu;
    *ts_e4 = zdnnx_get_transformed_dim_per_tile(input_a, num_tiles_per_e4, E4);
    *split_bs_only = true;
  } else if (BS != 1) {
    // Set tile_size to 1 to minize data copy.
    *ts_e4 = 1;
  }

  // Set tile_size for M.
  if (exceedM) {
    // Only split M when M exceeds MDIS.
    *ts_e2 = 8192;
    *split_m = true;
  }

  // Set tile_size for N.
  if (exceedN) {
    *ts_e1 = 4096;
    *split_n = true;
  } else if (!*split_bs_only) {
    uint32_t num_tiles_per_e1 = 1;
    if (*split_m) {
      // Tiles over M are parallelized over multiple zaius.
      // Multiple threads per zaiu along N is to minimize data copy for the
      // output.
      num_tiles_per_e1 = num_threads_per_zaiu;
    } else {
      // Two threads along N to minimize warmup overhead of zdnn calls
      // if possible.
      num_tiles_per_e1 =
          num_zaiu_threads * ((num_threads_per_zaiu < 2) ? 1 : 2);
    }
    *ts_e1 = zdnnx_get_transformed_dim_per_tile(input_b, num_tiles_per_e1, E1);
    while (*ts_e1 > mdis_e1) {
      num_tiles_per_e1 *= 2;
      *ts_e1 =
          zdnnx_get_transformed_dim_per_tile(input_b, num_tiles_per_e1, E1);
    }
    *split_n = (num_tiles_per_e1 != 1);
  }
  return ZDNN_OK;
}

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

// Time in us of a matmul tile Y[m,n] = A[m,K] x B[K,n] + C[n] on one z17 zAIU,
// plus the copy time of get_matmul_copy_cost when M is split (split_m). A
// linear fit on measurements of 14 shapes, with terms for a fixed cost, the
// multiply-adds (m * K * n) and the reads of A (m * K); within 10% for most
// shapes.
static double get_matmul_tile_cost(
    uint32_t m, uint32_t K, uint32_t n, bool split_m) {
  // The zAIU processes A and Y in whole stick pages of 32 rows, so m = 1 costs
  // as much as m = 32.
  m = CEIL(m, AIU_STICKS_PER_PAGE) * AIU_STICKS_PER_PAGE;
  double t = 3.2 + 0.483e-6 * m * K * n + 0.0287e-3 * m * K;
  return t + get_matmul_copy_cost(m, K, n, split_m);
}

// Time in us of a quantized matmul tile Y[m,n] = A[m,K] x B[K,n] + C[n], with B
// in int8, on one z17 zAIU, plus the copy time of get_matmul_copy_cost when M
// is split (split_m). A linear fit on measurements of 20 shapes with K = 1024
// and 2048, with terms for a fixed cost, the multiply-adds, the reads of B and
// the reads of A; within 7% for most shapes. The zAIU computes 128 int8 columns
// of B at a time (n128) and reads B in sticks of 64 columns (n64).
static double get_quantized_matmul_tile_cost(
    uint32_t m, uint32_t K, uint32_t n, bool split_m) {
  m = CEIL(m, AIU_STICKS_PER_PAGE) * AIU_STICKS_PER_PAGE;
  uint32_t n128 = CEIL(n, 128) * 128;
  uint32_t n64 = CEIL(n, AIU_2BYTE_CELLS_PER_STICK) * AIU_2BYTE_CELLS_PER_STICK;
  double t =
      1.04 + 0.283e-6 * m * K * n128 + 3.56e-6 * K * n64 + 2.03e-6 * m * K;
  return t + get_matmul_copy_cost(m, K, n, split_m);
}

typedef double (*matmul_tile_cost_fn)(
    uint32_t m, uint32_t K, uint32_t n, bool split_m);

// Time in us to start and join an OpenMP parallel region on p threads, each
// bound to its own zAIU, without the work: 2.4 us on 2 threads, 3.4 on 4 and
// 5.2 on 8, measured with quantized matmul tiles of known cost.
static double get_region_cost(uint32_t p) { return 1.6 + 0.45 * p; }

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
static void choose_matmul_tile_sizes(uint32_t BT, uint32_t M, uint32_t K,
    uint32_t N, uint32_t num_threads, matmul_tile_cost_fn cost,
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

zdnn_status zdnnx_omp_matmul(const zdnn_ztensor *input_a,
    const zdnn_ztensor *input_b, const zdnn_ztensor *input_c, bool transpose_a,
    bool transpose_b, int op_type, zdnn_ztensor *output, bool is_bcast) {
#ifdef ZDNNX_DEBUG
  printf("[OMP MatMul, tranpsose_a: %s, tranpsose_b: %s, is_bcast: %s]\n",
      transpose_a ? "true" : "false", transpose_b ? "true" : "false",
      is_bcast ? "true" : "false");
#endif
  // MatMul types in zdnn:
  // - unstacked: A (2D),  B (2D),  C (1D),  Y (2D)
  // - stacked  : A (3DS), B (3DS), C (2DS), Y (3DS)
  // - bcast    : A (3DS), B (2D),  C (1D),  Y (3DS)
  zdnn_data_layouts a_layout = input_a->pre_transformed_desc->layout;
  zdnn_data_layouts b_layout = input_b->pre_transformed_desc->layout;
  zdnn_data_layouts c_layout = input_c->pre_transformed_desc->layout;
  bool is_stacked =
      (a_layout == ZDNN_3DS && b_layout == ZDNN_3DS && c_layout == ZDNN_2DS);

  // Compute tile sizes.
  uint32_t ts_e4 = 0, ts_e2 = 0, ts_e1 = 0;
  bool split_bs_only = false, split_m = false, split_n = false;
  zdnn_status ts_status = compute_tile_sizes_for_matmul(input_a, input_b,
      input_c, &ts_e4, &ts_e2, &ts_e1, &split_bs_only, &split_m, &split_n);
  if (ts_status != ZDNN_OK)
    return ts_status;
  // Do not split E2 if A is transposed.
  if (transpose_a) {
    ts_e2 = 0;
    split_m = false;
  }
  // Do not split E1 if B is transposed.
  if (transpose_b) {
    ts_e1 = 0;
    split_n = false;
  }
  // When the batches do not fill the zAIUs and M and N fit on a zAIU, choose
  // the M and N tiles by cost and run all tiles in one parallel loop.
  uint32_t num_threads = zdnnx_get_num_zaiu_threads();
  uint32_t BS = zdnnx_get_transformed_dim(input_a, E4);
  uint32_t N = zdnnx_get_transformed_dim(input_b, E1);
  bool by_cost = !split_bs_only && !split_m && !transpose_a && !transpose_b &&
                 N <= zdnnx_get_nnpa_max_dim_size(E1) &&
                 BS == zdnnx_get_transformed_dim(output, E4);
  if (by_cost)
    choose_matmul_tile_sizes(BS, zdnnx_get_transformed_dim(input_a, E2),
        zdnnx_get_transformed_dim(input_a, E1), N, num_threads,
        get_matmul_tile_cost, true, AIU_2BYTE_CELLS_PER_STICK, &ts_e2, &ts_e1);

  zdnnx_split_info si_a, si_b, si_c, si_y;
  zdnnx_prepare_split_info(&si_a, input_a, ts_e4, 0, ts_e2, 0, "MatMul A");
  zdnnx_prepare_split_info(&si_b, input_b, ts_e4, 0, 0, ts_e1, "MatMul B");
  zdnnx_prepare_split_info(&si_c, input_c, ts_e4, 0, 0, ts_e1, "MatMul C");
  zdnnx_prepare_split_info(&si_y, output, ts_e4, 0, ts_e2, ts_e1, "MatMul Y");

  // No splitting, call the zdnn matmul without any changes.
  if (zdnnx_has_one_tile(&si_a) && zdnnx_has_one_tile(&si_b)) {
#ifdef ZDNNX_DEBUG
    printf("[MatMul] calling the original zdnn matmul.\n");
#endif
    zdnn_status status = zdnnx_seq_matmul(input_a, input_b, input_c,
        transpose_a, transpose_b, op_type, output, is_bcast);
    return status;
  }

  // Call zdnn_matmul_op on each tile.
  // For each output tile at index (m, n): Y(m, n) = A(m, K) * B(K, n).
  uint32_t BT = zdnnx_get_num_tiles(&si_a, E4);
  uint32_t MT = zdnnx_get_num_tiles(&si_a, E2);
  uint32_t NT = zdnnx_get_num_tiles(&si_b, E1);
  // Every region uses the whole zAIU team, even with fewer tiles: with bound
  // threads (OMP_PROC_BIND), a region whose team size differs from the
  // previous one costs about 10 us in libomp.
  if (by_cost) {
    zdnn_status status = ZDNN_OK;
    int master_chip = zdnnx_get_master_chip();
#pragma omp parallel for num_threads(num_threads)
    for (uint32_t i = 0; i < BT * MT * NT; ++i) {
      zdnnx_bind_zaiu_thread(master_chip);
      uint32_t bs = i / (MT * NT), m = (i / NT) % MT, n = i % NT;
      zdnnx_tile ta, tb, tc, ty;
      zdnnx_set_tile(&si_a, &ta, NULL, bs, 0, m, 0);
      zdnnx_set_tile(&si_b, &tb, NULL, (is_stacked) ? bs : 0, 0, 0, n);
      zdnnx_set_tile(&si_c, &tc, NULL, (is_stacked) ? bs : 0, 0, 0, n);
      zdnnx_set_tile(&si_y, &ty, NULL, bs, 0, m, n);
      zdnnx_copy_data_to_tile(&ta);
      zdnnx_copy_data_to_tile(&tb);
      zdnnx_copy_data_to_tile(&tc);
      zdnn_status s = zdnnx_seq_matmul(&ta.data, &tb.data, &tc.data,
          transpose_a, transpose_b, op_type, &ty.data, is_bcast);
      zdnnx_copy_data_to_full(&ty);
      zdnnx_free_tile_buffer(&ta);
      zdnnx_free_tile_buffer(&tb);
      zdnnx_free_tile_buffer(&tc);
      zdnnx_free_tile_buffer(&ty);
      if (s != ZDNN_OK) {
#pragma omp atomic write
        status = s;
      }
    }
    return status;
  }

  // Iterate over the tiles along the first dim of A.
  // Only enable parallelism at this level if there are enough work.
  int master_chip = zdnnx_get_master_chip();
#pragma omp parallel for num_threads(num_threads) if (split_bs_only)
  for (uint32_t bs = 0; bs < BT; ++bs) {
    zdnnx_bind_zaiu_thread(master_chip);
#pragma omp parallel for num_threads(num_threads) if (split_m)
    for (uint32_t m = 0; m < MT; ++m) {
      zdnnx_bind_zaiu_thread(master_chip);
      /* Prepare and set an A tile at index (0, 0, m, 0). */
      zdnnx_tile ta;
      zdnnx_set_tile(&si_a, &ta, NULL, bs, 0, m, 0);
      /* Copy if reuse is off. */
      zdnnx_copy_data_to_tile(&ta);

      // Iterate over the tiles along the second dim of B.
#pragma omp parallel for shared(m, ta, is_bcast)                               \
    num_threads(num_threads) if (split_n)
      for (uint32_t n = 0; n < NT; ++n) {
        zdnnx_bind_zaiu_thread(master_chip);
        /* Prepare and set B and C tiles at index (0, 0, 0, n). */
        zdnnx_tile tb, tc;
        zdnnx_set_tile(&si_b, &tb, NULL, (is_stacked) ? bs : 0, 0, 0, n);
        zdnnx_set_tile(&si_c, &tc, NULL, (is_stacked) ? bs : 0, 0, 0, n);
        /* Copy if reuse is off. */
        zdnnx_copy_data_to_tile(&tb);
        zdnnx_copy_data_to_tile(&tc);

        /* Prepare and set an output tile at index (0, 0, m, n). */
        zdnnx_tile ty;
        zdnnx_set_tile(&si_y, &ty, NULL, bs, 0, m, n);

        /* Operation */
        zdnnx_seq_matmul(&ta.data, &tb.data, &tc.data, transpose_a, transpose_b,
            op_type, &ty.data, is_bcast);

        /* Copy the output tile at (0, 0, m, n) to the full output. */
        zdnnx_copy_data_to_full(&ty);

        /* Free the B, C and Y tile buffers. */
        zdnnx_free_tile_buffer(&tb);
        zdnnx_free_tile_buffer(&tc);
        zdnnx_free_tile_buffer(&ty);
      }

      // Free the A tile buffer.
      zdnnx_free_tile_buffer(&ta);
    }
  }

  return ZDNN_OK;
}

zdnn_status zdnnx_omp_quantized_matmul(const zdnn_ztensor *input_a,
    const zdnn_ztensor *input_b, const zdnn_ztensor *input_c,
    zdnn_matmul_ops op_type, const int8_t clip_min, const int8_t clip_max,
    const bool disable_clipping, const bool dequantize, const bool pre_computed,
    void *work_area, zdnn_ztensor *output) {
  // MatMul types in zdnn:
  // - unstacked: A (2D),  B (2D),  C (1D),  Y (2D)
  // - stacked  : A (3DS), B (3DS), C (2DS), Y (3DS)
  // - bcast    : A (3DS), B (2D),  C (1D),  Y (3DS)
  zdnn_data_layouts a_layout = input_a->pre_transformed_desc->layout;
  zdnn_data_layouts b_layout = input_b->pre_transformed_desc->layout;
  zdnn_data_layouts c_layout = input_c->pre_transformed_desc->layout;
  bool is_stacked =
      (a_layout == ZDNN_3DS && b_layout == ZDNN_3DS && c_layout == ZDNN_2DS);

  // Compute tile sizes.
  uint32_t ts_e4 = 0, ts_e2 = 0, ts_e1 = 0;
  bool split_bs_only = false, split_m = false, split_n = false;
  zdnn_status ts_status = compute_tile_sizes_for_matmul(input_a, input_b,
      input_c, &ts_e4, &ts_e2, &ts_e1, &split_bs_only, &split_m, &split_n);
  if (ts_status != ZDNN_OK)
    return ts_status;
  // For Y[M,N] = A[M,K] x B[K,N] + C[N]: zdnnx cannot copy int8 data, so a
  // tile of an int8 tensor must be a view of the full tensor. An int8 A is not
  // split along M, and an int8 C is split along N in whole int8 sticks of 128
  // elements.
  bool int8_a = (input_a->transformed_desc->type == ZDNN_BINARY_INT8);
  bool int8_c = (input_c->transformed_desc->type == ZDNN_BINARY_INT8);
  uint32_t n_unit =
      int8_c ? 2 * AIU_2BYTE_CELLS_PER_STICK : AIU_2BYTE_CELLS_PER_STICK;
  ts_e1 = CEIL(ts_e1, n_unit) * n_unit;
  // For BS batches of Y[M,N] = A[M,K] x B[K,N] + C[N]: when splitting the
  // batches alone does not keep all zAIUs busy, and M and N fit in one zAIU
  // call, choose the M and N tiles with the cost model and run all tiles in
  // one parallel loop.
  uint32_t num_threads = zdnnx_get_num_zaiu_threads();
  uint32_t BS = zdnnx_get_transformed_dim(input_a, E4);
  uint32_t N = zdnnx_get_transformed_dim(input_b, E1);
  bool by_cost = !split_bs_only && !split_m &&
                 N <= zdnnx_get_nnpa_max_dim_size(E1) &&
                 BS == zdnnx_get_transformed_dim(output, E4);
  if (by_cost)
    choose_matmul_tile_sizes(BS, zdnnx_get_transformed_dim(input_a, E2),
        zdnnx_get_transformed_dim(input_a, E1), N, num_threads,
        get_quantized_matmul_tile_cost, !int8_a, n_unit, &ts_e2, &ts_e1);

  zdnnx_split_info si_a, si_b, si_c, si_y;
  zdnnx_prepare_split_info(
      &si_a, input_a, ts_e4, 0, ts_e2, 0, "Quantized MatMul A");
  zdnnx_prepare_split_info(
      &si_b, input_b, ts_e4, 0, 0, ts_e1, "Quantized MatMul B");
  zdnnx_prepare_split_info(
      &si_c, input_c, ts_e4, 0, 0, ts_e1, "Quantized MatMul C");
  zdnnx_prepare_split_info(
      &si_y, output, ts_e4, 0, ts_e2, ts_e1, "Quantized MatMul Y");

  // No splitting, call the zdnn matmul without any changes.
  if (zdnnx_has_one_tile(&si_a) && zdnnx_has_one_tile(&si_b)) {
#ifdef ZDNNX_DEBUG
    printf("[Quantized MatMul] calling the original zdnn quantized matmul.\n");
#endif
    zdnn_status status = zdnn_quantized_matmul_op(input_a, input_b, input_c,
        op_type, clip_min, clip_max, disable_clipping, dequantize, pre_computed,
        work_area, output);
    return status;
  }

  // Call zdnn_matmul_op on each tile.
  // For each output tile at index (m, n): Y(m, n) = A(m, K) * B(K, n).
  uint32_t BT = zdnnx_get_num_tiles(&si_a, E4);
  uint32_t MT = zdnnx_get_num_tiles(&si_a, E2);
  uint32_t NT = zdnnx_get_num_tiles(&si_b, E1);
  // Every region uses the whole zAIU team, even with fewer tiles: with bound
  // threads (OMP_PROC_BIND), a region whose team size differs from the
  // previous one costs about 10 us in libomp.
  int master_chip = zdnnx_get_master_chip();
  if (by_cost) {
    zdnn_status status = ZDNN_OK;
#pragma omp parallel for num_threads(num_threads)
    for (uint32_t i = 0; i < BT * MT * NT; ++i) {
      zdnnx_bind_zaiu_thread(master_chip);
      uint32_t bs = i / (MT * NT), m = (i / NT) % MT, n = i % NT;
      zdnnx_tile ta, tb, tc, ty;
      zdnnx_set_tile(&si_a, &ta, NULL, bs, 0, m, 0);
      zdnnx_set_tile(&si_b, &tb, NULL, (is_stacked) ? bs : 0, 0, 0, n);
      zdnnx_set_tile(&si_c, &tc, NULL, (is_stacked) ? bs : 0, 0, 0, n);
      zdnnx_set_tile(&si_y, &ty, NULL, bs, 0, m, n);
      zdnnx_copy_data_to_tile(&ta);
      zdnnx_copy_data_to_tile(&tb);
      zdnnx_copy_data_to_tile(&tc);
      zdnn_status s = zdnn_quantized_matmul_op(&ta.data, &tb.data, &tc.data,
          op_type, clip_min, clip_max, disable_clipping, dequantize,
          pre_computed, NULL, &ty.data);
      zdnnx_copy_data_to_full(&ty);
      zdnnx_free_tile_buffer(&ta);
      zdnnx_free_tile_buffer(&tb);
      zdnnx_free_tile_buffer(&tc);
      zdnnx_free_tile_buffer(&ty);
      if (s != ZDNN_OK) {
#pragma omp atomic write
        status = s;
      }
    }
    return status;
  }

  // Iterate over the tiles along the first dim of A.
  // Only enable parallelism at this level if there are enough work.
#pragma omp parallel for num_threads(num_threads) if (split_bs_only)
  for (uint32_t bs = 0; bs < BT; ++bs) {
    zdnnx_bind_zaiu_thread(master_chip);
#pragma omp parallel for num_threads(num_threads) if (split_m)
    for (uint32_t m = 0; m < MT; ++m) {
      zdnnx_bind_zaiu_thread(master_chip);
      /* Prepare and set an A tile at index (0, 0, m, 0). */
      zdnnx_tile ta;
      zdnnx_set_tile(&si_a, &ta, NULL, bs, 0, m, 0);
      /* Copy if reuse is off. */
      zdnnx_copy_data_to_tile(&ta);

      // Iterate over the tiles along the second dim of B.
#pragma omp parallel for shared(m, ta) num_threads(num_threads) if (split_n)
      for (uint32_t n = 0; n < NT; ++n) {
        zdnnx_bind_zaiu_thread(master_chip);
        /* Prepare and set B and C tiles at index (0, 0, 0, n). */
        zdnnx_tile tb, tc;
        zdnnx_set_tile(&si_b, &tb, NULL, (is_stacked) ? bs : 0, 0, 0, n);
        zdnnx_set_tile(&si_c, &tc, NULL, (is_stacked) ? bs : 0, 0, 0, n);
        /* Copy if reuse is off. */
        zdnnx_copy_data_to_tile(&tb);
        zdnnx_copy_data_to_tile(&tc);

        /* Prepare and set an output tile at index (0, 0, m, n). */
        zdnnx_tile ty;
        zdnnx_set_tile(&si_y, &ty, NULL, bs, 0, m, n);

        /* Operation */
        // TODO: could we reuse work_area in the parallel scenario?
        zdnn_quantized_matmul_op(&ta.data, &tb.data, &tc.data, op_type,
            clip_min, clip_max, disable_clipping, dequantize, pre_computed,
            NULL, &ty.data);

        /* Copy the output tile at (0, 0, m, n) to the full output. */
        zdnnx_copy_data_to_full(&ty);

        /* Free the B, C and Y tile buffers. */
        zdnnx_free_tile_buffer(&tb);
        zdnnx_free_tile_buffer(&tc);
        zdnnx_free_tile_buffer(&ty);
      }

      // Free the A tile buffer.
      zdnnx_free_tile_buffer(&ta);
    }
  }

  return ZDNN_OK;
}

// Shape of a 4D view of an elementwise operand with as much as possible in
// E4. All operands use the same view, so the element order does not matter,
// but the view must have the same padding as the tensor: E1 must be full
// sticks or one stick, and E2 is split into pages only if it fills them.
static bool get_eltwise_view_shape(
    const uint32_t *shape, uint32_t *view_shape) {
  bool full_sticks = shape[E1] % 64 == 0;
  if (!full_sticks && shape[E1] > 64)
    return false;
  uint32_t e1 = full_sticks ? 64 : shape[E1];
  uint32_t e4 = shape[E4] * shape[E3] * (full_sticks ? shape[E1] / 64 : 1);
  uint32_t e2 = shape[E2];
  if (e2 % 32 == 0) {
    e4 *= e2 / 32;
    e2 = 32;
  }
  view_shape[E4] = e4;
  view_shape[E3] = 1;
  view_shape[E2] = e2;
  view_shape[E1] = e1;
  return true;
}

zdnn_status zdnnx_omp_unary_elementwise(const zdnn_ztensor *input,
    const void *scalar_input, zdnn_ztensor *output, ElemementwiseOp op_type) {
#ifdef ZDNNX_DEBUG
  printf("[OMP UnaryElementwise op_type %d]\n", op_type);
#endif

  uint32_t input_shape[4];
  zdnnx_get_transformed_shape(input, input_shape);
  bool isBigTensor = is_big_eltwise_tensor(input, input_shape);

  // Reshape the input tensor by collapsing dimensions into E4, so that we
  // have enough parallel works and reuse is always possible.
  zdnn_ztensor input_view, output_view;
  // Independent descriptor storage for each view (f036: deep-copy, no alias).
  zdnn_tensor_desc input_view_pre_desc, input_view_tfrmd_desc;
  zdnn_tensor_desc output_view_pre_desc, output_view_tfrmd_desc;
  uint32_t view_shape[4];
  if (isBigTensor && get_eltwise_view_shape(input_shape, view_shape)) {
    zdnn_data_layouts view_layout = ZDNN_4D;
    zdnnx_create_view(input, &input_view, &input_view_pre_desc,
        &input_view_tfrmd_desc, view_shape, view_layout);
    zdnnx_create_view(output, &output_view, &output_view_pre_desc,
        &output_view_tfrmd_desc, view_shape, view_layout);
  } else {
    // View is exactly same as the original tensor.
    input_view = *input;
    output_view = *output;
  }

  // Select suitable tile sizes.
  uint32_t ts_e4 = 0, ts_e3 = 0, ts_e2 = 0, ts_e1 = 0;
  uint32_t num_threads_per_zaiu = zdnnx_get_min_num_threads_per_zaiu();
  uint32_t num_tiles = zdnnx_get_num_zaiu_threads() *
                       ((num_threads_per_zaiu > 2) ? 2 : num_threads_per_zaiu);
  if (isBigTensor) {
    ts_e4 = zdnnx_get_transformed_dim_per_tile(&input_view, num_tiles, E4);
    uint32_t mdis_e4 = zdnnx_get_nnpa_max_dim_size(E4);
    while (ts_e4 > mdis_e4) {
      ts_e4 /= 2;
    }
  }

  // Prepare split information.
  zdnnx_split_info si_x, si_y;
  zdnnx_prepare_split_info(
      &si_x, &input_view, ts_e4, ts_e3, ts_e2, ts_e1, "UnaryElementwise X");
  zdnnx_prepare_split_info(
      &si_y, &output_view, ts_e4, ts_e3, ts_e2, ts_e1, "UnaryElementwise Y");

  // No splitting, call the zdnn op without any changes.
  if (zdnnx_has_one_tile(&si_x))
    return zdnnx_seq_unary_elementwise(input, scalar_input, output, op_type);

  // Call zdnn op on each tile.
  uint32_t num_tiles_e4 = zdnnx_get_num_tiles(&si_x, E4);
  uint32_t num_tiles_e3 = zdnnx_get_num_tiles(&si_x, E3);
  uint32_t num_tiles_e2 = zdnnx_get_num_tiles(&si_x, E2);
  uint32_t num_tiles_e1 = zdnnx_get_num_tiles(&si_x, E1);
  int master_chip = zdnnx_get_master_chip();
#pragma omp parallel for num_threads(num_tiles) collapse(4)
  for (uint32_t e4 = 0; e4 < num_tiles_e4; ++e4) {
    for (uint32_t e3 = 0; e3 < num_tiles_e3; ++e3) {
      for (uint32_t e2 = 0; e2 < num_tiles_e2; ++e2) {
        for (uint32_t e1 = 0; e1 < num_tiles_e1; ++e1) {
          // Prepare tile structs.
          zdnnx_bind_zaiu_thread(master_chip);
          zdnnx_tile tx, ty;
          zdnnx_set_tile(&si_x, &tx, NULL, e4, e3, e2, e1);
          zdnnx_set_tile(&si_y, &ty, NULL, e4, e3, e2, e1);
          zdnnx_copy_data_to_tile(&tx);

          zdnnx_seq_unary_elementwise(
              &tx.data, scalar_input, &ty.data, op_type);

          zdnnx_copy_data_to_full(&ty);

          // Free buffers.
          zdnnx_free_tile_buffer(&tx);
          zdnnx_free_tile_buffer(&ty);
        }
      }
    }
  }

  return ZDNN_OK;
}

zdnn_status zdnnx_omp_binary_elementwise(const zdnn_ztensor *input_a,
    const zdnn_ztensor *input_b, zdnn_ztensor *output,
    ElemementwiseOp op_type) {
#ifdef ZDNNX_DEBUG
  printf("[OMP BinaryElementwise op_type %d]\n", op_type);
#endif

  uint32_t input_shape[4];
  zdnnx_get_transformed_shape(input_a, input_shape);
  bool isBigTensor = is_big_eltwise_tensor(input_a, input_shape);

  // Reshape the input tensor by collapsing dimensions into E4, so that we
  // have enough parallel works and reuse is always possible.
  zdnn_ztensor input_a_view, input_b_view, output_view;
  // Independent descriptor storage for each view (f036: deep-copy, no alias).
  zdnn_tensor_desc input_a_view_pre_desc, input_a_view_tfrmd_desc;
  zdnn_tensor_desc input_b_view_pre_desc, input_b_view_tfrmd_desc;
  zdnn_tensor_desc output_view_pre_desc, output_view_tfrmd_desc;
  uint32_t view_shape[4];
  if (isBigTensor && get_eltwise_view_shape(input_shape, view_shape)) {
    zdnn_data_layouts view_layout = ZDNN_4D;
    zdnnx_create_view(input_a, &input_a_view, &input_a_view_pre_desc,
        &input_a_view_tfrmd_desc, view_shape, view_layout);
    zdnnx_create_view(input_b, &input_b_view, &input_b_view_pre_desc,
        &input_b_view_tfrmd_desc, view_shape, view_layout);
    zdnnx_create_view(output, &output_view, &output_view_pre_desc,
        &output_view_tfrmd_desc, view_shape, view_layout);
  } else {
    // View is exactly same as the original tensor.
    input_a_view = *input_a;
    input_b_view = *input_b;
    output_view = *output;
  }

  // Select suitable tile sizes.
  uint32_t ts_e4 = 0, ts_e3 = 0, ts_e2 = 0, ts_e1 = 0;
  uint32_t num_threads_per_zaiu = zdnnx_get_min_num_threads_per_zaiu();
  uint32_t num_tiles = zdnnx_get_num_zaiu_threads() *
                       ((num_threads_per_zaiu > 2) ? 2 : num_threads_per_zaiu);
  if (isBigTensor) {
    ts_e4 = zdnnx_get_transformed_dim_per_tile(&input_a_view, num_tiles, E4);
    uint32_t mdis_e4 = zdnnx_get_nnpa_max_dim_size(E4);
    while (ts_e4 > mdis_e4) {
      ts_e4 /= 2;
    }
  }

  // Prepare split information.
  zdnnx_split_info si_a, si_b, si_y;
  zdnnx_prepare_split_info(
      &si_a, &input_a_view, ts_e4, ts_e3, ts_e2, ts_e1, "BinaryElementwise A");
  zdnnx_prepare_split_info(
      &si_b, &input_b_view, ts_e4, ts_e3, ts_e2, ts_e1, "BinaryElementwise B");
  zdnnx_prepare_split_info(
      &si_y, &output_view, ts_e4, ts_e3, ts_e2, ts_e1, "BinaryElementwise Y");

  // No splitting, call the zdnn op without any changes.
  if (zdnnx_has_one_tile(&si_a))
    return zdnnx_seq_binary_elementwise(input_a, input_b, output, op_type);

  // Call zdnn op on each tile.
  uint32_t num_tiles_e4 = zdnnx_get_num_tiles(&si_a, E4);
  uint32_t num_tiles_e3 = zdnnx_get_num_tiles(&si_a, E3);
  uint32_t num_tiles_e2 = zdnnx_get_num_tiles(&si_a, E2);
  uint32_t num_tiles_e1 = zdnnx_get_num_tiles(&si_a, E1);
  int master_chip = zdnnx_get_master_chip();
#pragma omp parallel for num_threads(num_tiles) collapse(4)
  for (uint32_t e4 = 0; e4 < num_tiles_e4; ++e4) {
    for (uint32_t e3 = 0; e3 < num_tiles_e3; ++e3) {
      for (uint32_t e2 = 0; e2 < num_tiles_e2; ++e2) {
        for (uint32_t e1 = 0; e1 < num_tiles_e1; ++e1) {
          // Prepare tile structs.
          zdnnx_bind_zaiu_thread(master_chip);
          zdnnx_tile ta, tb, ty;

          zdnnx_set_tile(&si_a, &ta, NULL, e4, e3, e2, e1);
          zdnnx_set_tile(&si_b, &tb, NULL, e4, e3, e2, e1);
          zdnnx_set_tile(&si_y, &ty, NULL, e4, e3, e2, e1);

          zdnnx_copy_data_to_tile(&ta);
          zdnnx_copy_data_to_tile(&tb);

          zdnnx_seq_binary_elementwise(&ta.data, &tb.data, &ty.data, op_type);

          zdnnx_copy_data_to_full(&ty);

          // Free buffers.
          zdnnx_free_tile_buffer(&ta);
          zdnnx_free_tile_buffer(&tb);
          zdnnx_free_tile_buffer(&ty);
        }
      }
    }
  }

  return ZDNN_OK;
}

zdnn_status zdnnx_omp_softmax(const zdnn_ztensor *input, void *save_area,
    zdnn_softmax_act act_func, zdnn_ztensor *output) {
#ifdef ZDNNX_DEBUG
  printf("[OMP Softmax]\n");
#endif

  uint32_t shape[4];
  zdnnx_get_transformed_shape(input, shape);
  uint32_t mdis_e2 = zdnnx_get_nnpa_max_dim_size(E2);
  uint32_t mdis_e4 = zdnnx_get_nnpa_max_dim_size(E4);
  uint64_t mts = zdnnx_get_nnpa_max_tensor_size();
  uint32_t num_threads_per_zaiu = zdnnx_get_min_num_threads_per_zaiu();
  uint32_t num_tiles = zdnnx_get_num_zaiu_threads() *
                       ((num_threads_per_zaiu > 2) ? 2 : num_threads_per_zaiu);

  // Select suitable tile sizes.
  // For softmax, do not split E1 since it affects accuracy of the final result.
  // Softmax uses 3DS layout, so E3 = 1 and no splitting.
  // Best is to split E4 only. Otherwise, split E2 also.
  uint32_t ts_e4 = 0, ts_e2 = 0;
  ts_e4 = zdnnx_get_transformed_dim_per_tile(input, num_tiles, E4);
  if (ts_e4 > mdis_e4)
    ts_e4 = mdis_e4;
  if (shape[E2] > mdis_e2)
    ts_e2 = mdis_e2;
  // Adjust based on the maximum tensor size.
  uint64_t total_tile_size = (uint64_t)(ts_e4) * (uint64_t)(shape[E3]) *
                             (uint64_t)(ts_e2) * (uint64_t)(shape[E1]);
  if (total_tile_size > mts) {
    // Decreasing ts_e4 to 1 would help?
    if (total_tile_size <= mts * (uint64_t)ts_e4) {
      // Find a good value for ts_e4 ranging from [1 to current ts_e4].
      while ((uint64_t)(ts_e4) * (uint64_t)(shape[E3]) * (uint64_t)(ts_e2) *
                 (uint64_t)(shape[E1]) >
             mts) {
        ts_e4 /= 2;
      }
    } else {
      // Even ts_e4 = 1 does not help, split E2 too.
      ts_e4 = 1;
      while ((uint64_t)(ts_e4) * (uint64_t)(shape[E3]) * (uint64_t)(ts_e2) *
                 (uint64_t)(shape[E1]) >
             mts) {
        ts_e2 /= 2;
      }
    }
  }

  // Prepare split information
  zdnnx_split_info si_x, si_y;
  zdnnx_prepare_split_info(&si_x, input, ts_e4, 0, ts_e2, 0, "Softmax X");
  zdnnx_prepare_split_info(&si_y, output, ts_e4, 0, ts_e2, 0, "Softmax Y");

  // No splitting, call the zdnn softmax without any changes.
  if (zdnnx_has_one_tile(&si_x))
    return zdnnx_seq_softmax(input, save_area, act_func, output);

  // Call zdnn_softmax on each tile. Not use save_area.
  // TODO: could we reuse save_area in particular in the parallel scenario?
  uint32_t num_tiles_e4 = zdnnx_get_num_tiles(&si_x, E4);
  uint32_t num_tiles_e2 = zdnnx_get_num_tiles(&si_x, E2);
  int master_chip = zdnnx_get_master_chip();
#pragma omp parallel for num_threads(num_tiles) collapse(2)
  for (uint32_t e4 = 0; e4 < num_tiles_e4; ++e4) {
    for (uint32_t e2 = 0; e2 < num_tiles_e2; ++e2) {
      // Prepare tile structs.
      zdnnx_bind_zaiu_thread(master_chip);
      zdnnx_tile tx, ty;

      zdnnx_set_tile(&si_x, &tx, NULL, e4, 0, e2, 0);
      zdnnx_set_tile(&si_y, &ty, NULL, e4, 0, e2, 0);

      zdnnx_copy_data_to_tile(&tx);
      zdnnx_seq_softmax(&tx.data, NULL, act_func, &ty.data);
      zdnnx_copy_data_to_full(&ty);

      // Free buffers.
      zdnnx_free_tile_buffer(&tx);
      zdnnx_free_tile_buffer(&ty);
    }
  }
  return ZDNN_OK;
}

// Splits of the SDPA operands. Q and Out tiles are (i4, i2), K and V tiles i4,
// and mask tiles (im4, i2).
typedef struct {
  zdnnx_split_info q, kt, mask, v, out;
} sdpa_3d_split;

static void prepare_sdpa_3d_split(sdpa_3d_split *s, const zdnn_ztensor *Q,
    const zdnn_ztensor *KT, const zdnn_ztensor *Mask, const zdnn_ztensor *V,
    const zdnn_ztensor *output, uint32_t ts_e4, uint32_t mask_ts_e4,
    uint32_t ts_e2) {
  zdnnx_prepare_split_info(&s->q, Q, ts_e4, 0, ts_e2, 0, "SDPA3D Q");
  zdnnx_prepare_split_info(&s->kt, KT, ts_e4, 0, 0, 0, "SDPA3D KT");
  zdnnx_prepare_split_info(
      &s->mask, Mask, mask_ts_e4, 0, ts_e2, 0, "SDPA3D Mask");
  zdnnx_prepare_split_info(&s->v, V, ts_e4, 0, 0, 0, "SDPA3D V");
  zdnnx_prepare_split_info(&s->out, output, ts_e4, 0, ts_e2, 0, "SDPA3D Out");
}

static zdnn_status sdpa_3d_tile(sdpa_3d_split *s, uint32_t i4, uint32_t im4,
    uint32_t i2, bool transpose_kt) {
  zdnnx_tile tq, tkt, tmask, tv, tout;
  zdnnx_set_tile(&s->q, &tq, NULL, i4, 0, i2, 0);
  zdnnx_copy_data_to_tile(&tq);
  zdnnx_set_tile(&s->kt, &tkt, NULL, i4, 0, 0, 0);
  zdnnx_copy_data_to_tile(&tkt);
  zdnnx_set_tile(&s->mask, &tmask, NULL, im4, 0, i2, 0);
  zdnnx_copy_data_to_tile(&tmask);
  zdnnx_set_tile(&s->v, &tv, NULL, i4, 0, 0, 0);
  zdnnx_copy_data_to_tile(&tv);
  zdnnx_set_tile(&s->out, &tout, NULL, i4, 0, i2, 0);

  zdnn_status status = zdnnx_seq_sdpa_3d(
      &tq.data, &tkt.data, &tmask.data, &tv.data, transpose_kt, &tout.data);
  if (status == ZDNN_OK)
    zdnnx_copy_data_to_full(&tout);

  zdnnx_free_tile_buffer(&tq);
  zdnnx_free_tile_buffer(&tkt);
  zdnnx_free_tile_buffer(&tmask);
  zdnnx_free_tile_buffer(&tv);
  zdnnx_free_tile_buffer(&tout);
  return status;
}

// Size of a tile of tile_size batch elements in the mask, or 0 if such a tile
// would cover a mask entry partially. Each mask entry is shared by H
// consecutive batch elements.
static uint32_t get_sdpa_3d_mask_tile_size(uint32_t tile_size, uint32_t H) {
  if (tile_size >= H)
    return (tile_size % H == 0) ? tile_size / H : 0;
  return (H % tile_size == 0) ? 1 : 0;
}

zdnn_status zdnnx_omp_sdpa_3d(const zdnn_ztensor *Q, const zdnn_ztensor *KT,
    const zdnn_ztensor *Mask, const zdnn_ztensor *V, bool transpose_kt,
    zdnn_ztensor *output) {
#ifdef ZDNNX_DEBUG
  printf("[OMP SDPA3D]\n");
#endif

  // The mask has BM entries along E4 and each of them is shared by
  // H = BH / BM consecutive batch elements (H = 1 if not broadcasting).
  uint32_t BH = zdnnx_get_transformed_dim(Q, E4);
  uint32_t BM = zdnnx_get_transformed_dim(Mask, E4);
  assert(BH % BM == 0 && "BH must be divisible by BM for broadcasting");
  uint32_t H = BH / BM;
  uint32_t S = zdnnx_get_transformed_dim(Q, E2);
  uint32_t num_threads = zdnnx_get_num_zaiu_threads();
  // First error reported by any thread.
  zdnn_status status = ZDNN_OK;

  // Balanced split: each thread gets F whole batch elements in one tile, and
  // the R remaining ones are split along the Q rows into P parts each, so
  // that each thread also gets at most one part. E.g. 12 heads on 8 threads:
  // one head and half a head per thread, instead of two heads on 6 threads.
  // A part needs a copy of its mask rows, but none of its Q and Out rows when
  // E1 fits in one stick.
  uint32_t F = BH / num_threads;
  uint32_t R = BH % num_threads;
  uint32_t P = R ? num_threads / R : 0;
  uint32_t rows =
      P ? CEIL(CEIL(S, P), AIU_STICKS_PER_PAGE) * AIU_STICKS_PER_PAGE : S;
  P = CEIL(S, rows);
  uint32_t mask_ts = F ? get_sdpa_3d_mask_tile_size(F, H) : 1;
  if (R && P >= 2 && mask_ts) {
    sdpa_3d_split full, part;
    if (F)
      prepare_sdpa_3d_split(&full, Q, KT, Mask, V, output, F, mask_ts, 0);
    prepare_sdpa_3d_split(&part, Q, KT, Mask, V, output, 1, 1, rows);
    // Items [0, NF) are the whole tiles, [NF, NF + R * P) the parts.
    uint32_t NF = F ? num_threads : 0;
    uint32_t num_items = NF + R * P;
    int master_chip = zdnnx_get_master_chip();
#pragma omp parallel num_threads(num_threads)
    {
      uint32_t n = omp_get_num_threads(), tid = omp_get_thread_num();
      zdnnx_bind_zaiu_thread(master_chip);
      for (uint32_t w = tid; w < num_items; w += n) {
        zdnn_status tile_status;
        if (w < NF) {
          uint32_t im = (w * F / H) / mask_ts;
          tile_status = sdpa_3d_tile(&full, w, im, 0, transpose_kt);
        } else {
          uint32_t b = F * num_threads + (w - NF) / P;
          tile_status =
              sdpa_3d_tile(&part, b, b / H, (w - NF) % P, transpose_kt);
        }
        if (tile_status != ZDNN_OK) {
#pragma omp critical(zdnnx_omp_sdpa_3d_status)
          {
            if (status == ZDNN_OK)
              status = tile_status;
          }
        }
      }
    }
    return status;
  }

  // Split E4 into one tile per thread so that zdnnx_seq_sdpa_3d works on many
  // batch elements per call. A tile must not cover a mask entry partially, so
  // its size is either a multiple of H (tile_size / H mask entries) or a
  // divisor of H (one mask entry).
  uint32_t tile_size = CEIL(BH, num_threads);
  if (tile_size >= H)
    tile_size = CEIL(tile_size, H) * H;
  else
    while (H % tile_size != 0)
      --tile_size;
  uint32_t mask_tile_size = get_sdpa_3d_mask_tile_size(tile_size, H);

  sdpa_3d_split split;
  prepare_sdpa_3d_split(
      &split, Q, KT, Mask, V, output, tile_size, mask_tile_size, 0);
  if (zdnnx_has_one_tile(&split.q))
    return zdnnx_seq_sdpa_3d(Q, KT, Mask, V, transpose_kt, output);

  uint32_t num_tiles = zdnnx_get_num_tiles(&split.q, E4);
  int master_chip = zdnnx_get_master_chip();
#pragma omp parallel for num_threads(num_threads)
  for (uint32_t i = 0; i < num_tiles; ++i) {
    zdnnx_bind_zaiu_thread(master_chip);
    // Mask entry of the first batch element (i * tile_size) in this tile.
    uint32_t im = (i * tile_size / H) / mask_tile_size;
    zdnn_status tile_status = sdpa_3d_tile(&split, i, im, 0, transpose_kt);
    if (tile_status != ZDNN_OK) {
#pragma omp critical(zdnnx_omp_sdpa_3d_status)
      {
        if (status == ZDNN_OK)
          status = tile_status;
      }
    }
  }

  return status;
}

#endif // ZDNNX_WITH_OMP
