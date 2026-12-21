/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===-------------------------- omp_ops.c ---------------------------------===//
//
// Copyright 2025-2026 The IBM Research Authors.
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

#include "cost_model.h"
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

// Each chip has one zAIU, used by the CPUs of that chip, so the threads of a
// region use as many zAIUs as the chips they run on. zdnnx leaves their
// placement to the OpenMP runtime: OMP_PLACES=sockets OMP_PROC_BIND=close puts
// each thread of a region on its own chip, up to the number of chips. When it
// starts, libomp takes the CPU mask of the initial thread as the machine. In a
// process with several OpenMP runtimes, such as the libgomp that PyTorch loads
// next to the models' libomp (or the libomp embedded in each model compiled
// with --omp-runtime=static), the first runtime to start binds that thread to
// one chip, and the later ones confine all their threads to it.
// KMP_AFFINITY=granularity=socket,scatter,reset, which only libomp reads, keeps
// that mask, including one set by taskset, and restores the initial thread's
// mask after each outermost region, so that the next runtime sees it too, at
// about 1.3 us more per region. With norespect instead of reset, each libomp
// uses all the CPUs and ignores that mask, which suits a process that owns the
// machine. Without placement, the threads may share chips.
//
// When there are several zAIU threads and none of OMP_PLACES, OMP_PROC_BIND,
// GOMP_CPU_AFFINITY and KMP_AFFINITY is set, set
// KMP_AFFINITY=granularity=socket,scatter,reset as the default of the libomp
// this model uses. That libomp is shared with the other models of the process
// (--omp-runtime=shared, the default), and possibly with other libraries: it
// may be one that another library loaded first, and libraries loaded later
// may use ours. So the default applies to all their OpenMP code too. libomp
// sets up its places at its first parallel region or query of places, so
// this must be called before, from zdnnx_init; if another user of that libomp
// already started it, the default has no effect, and the placement is the
// one that user's settings gave. The default is also put in the environment
// (KMP_AFFINITY, so also for child processes), so that the zDNNx of the next
// model, which shares that libomp, sees it set and does not set it again
// (libomp would print "OMP: Warning #229 ... ignored").
//
// Warn once if the places of the threads all have the same CPUs: there is at
// most one place with libgomp without OMP_PLACES, with OMP_PROC_BIND=false, or
// with OMP_PLACES=sockets when another runtime has bound the initial thread to
// a chip, and KMP_AFFINITY scatter without reset or norespect then gives one
// place per CPU of that chip, each with the whole chip.
//
// From libomp, which zDNNx with OpenMP always runs on. Declared in LLVM's
// omp.h, but not in GCC's, used when gcc builds this file.
extern void kmp_set_defaults(const char *str);

// The first CPU of OpenMP place p, or -1 if there is none. The places used
// here are disjoint or equal, so two places with the same first CPU are equal.
static int get_place_first_cpu(int p) {
  int n = omp_get_place_num_procs(p);
  int *ids = (n > 0) ? malloc(n * sizeof(int)) : NULL;
  if (!ids)
    return -1;
  omp_get_place_proc_ids(p, ids);
  int first = ids[0];
  free(ids);
  return first;
}

void zdnnx_init_placement() {
  uint32_t num_threads = zdnnx_get_num_zaiu_threads();
  if (num_threads <= 1)
    return;
#if defined(__linux__)
  if (!getenv("OMP_PLACES") && !getenv("OMP_PROC_BIND") &&
      !getenv("GOMP_CPU_AFFINITY") && !getenv("KMP_AFFINITY")) {
    kmp_set_defaults("KMP_AFFINITY=granularity=socket,scatter,reset");
    setenv("KMP_AFFINITY", "granularity=socket,scatter,reset", 0);
  }
#endif
  int num_places = omp_get_num_places();
  int n = ((int)num_threads < num_places) ? (int)num_threads : num_places;
  bool same_cpus = true;
  for (int p = 1; p < n && same_cpus; ++p)
    same_cpus = get_place_first_cpu(p) == get_place_first_cpu(0);
  if (same_cpus)
    fprintf(stderr,
        "[zdnnx] Warning: the %u zAIU threads are not bound to distinct CPUs, "
        "so they may share zAIUs. Set OMP_PLACES=sockets OMP_PROC_BIND=close, "
        "or, in a process with other OpenMP runtimes or several models, "
        "KMP_AFFINITY=granularity=socket,scatter,reset.\n",
        num_threads);
}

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

// Record the status of a tile in *status, which ends with the first error of
// the tiles, or if none failed, their first warning, as one call on the full
// tensors would return.
static void record_tile_status(zdnn_status *status, zdnn_status tile_status) {
  if (tile_status == ZDNN_OK)
    return;
#pragma omp critical(zdnnx_tile_status)
  {
    if (*status == ZDNN_OK ||
        (zdnnx_is_computed(*status) && !zdnnx_is_computed(tile_status)))
      *status = tile_status;
  }
}

// Whether an elementwise op on tensor t, whose transformed shape is `shape`
// ([E4, E3, E2, E1]), is large enough to split over the zAIUs (the AI
// accelerators, one per chip). Elementwise ops on smaller tensors run on one
// zAIU. Without the z17 parameters (zdnnx_use_cost_params), split from 3 MB.
// On z17 with 8 zAIUs, splitting pays off from about 64 KB
// (eltwise_split_kb): a [1,128,384] add (96 KB) is 20% faster split, a
// [1,64,384] add (48 KB) is not. It pays off even more when the inputs come
// from a multi-zAIU op, as each zAIU then reads the part that its own chip
// wrote. A zAIU processes 4 KB stick pages, each holding 32 rows along E2 of
// 64 elements along E1, so a tensor with fewer than 16 rows along E2 leaves
// most of each page empty. Such a tensor runs faster on one zAIU up to about
// 80 KB, even when its data was written by other chips, so it is split only
// from 96 KB (eltwise_short_split_kb). On z17 with 8 threads, one per zAIU,
// an add on [1,1,1024] takes 2.3 us on one zAIU and 3.3 us split, while an
// add on [1,32,1024] (the same 64 KB, with full pages) takes 4.3 and 3.4 us.
static bool is_big_eltwise_tensor(
    const zdnn_ztensor *t, const uint32_t *shape) {
  double min_kb = 3 * 1024;
  if (zdnnx_use_cost_params()) {
    const zdnnx_cost_params *params = zdnnx_get_cost_params();
    min_kb = (shape[E2] < 16) ? params->eltwise_short_split_kb
                              : params->eltwise_split_kb;
  }
  return t->buffer_size >= min_kb * 1024;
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
  // the M and N tiles by cost and run all tiles in one parallel loop, if the
  // cost parameters apply to this machine (zdnnx_use_cost_params).
  uint32_t num_threads = zdnnx_get_num_zaiu_threads();
  uint32_t BS = zdnnx_get_transformed_dim(input_a, E4);
  uint32_t N = zdnnx_get_transformed_dim(input_b, E1);
  bool by_cost = zdnnx_use_cost_params() && !split_bs_only && !split_m &&
                 !transpose_a && !transpose_b &&
                 N <= zdnnx_get_nnpa_max_dim_size(E1) &&
                 BS == zdnnx_get_transformed_dim(output, E4);
  if (by_cost)
    zdnnx_choose_matmul_tile_sizes(BS, zdnnx_get_transformed_dim(input_a, E2),
        zdnnx_get_transformed_dim(input_a, E1), N, num_threads,
        zdnnx_get_matmul_tile_cost, true, AIU_2BYTE_CELLS_PER_STICK, &ts_e2,
        &ts_e1);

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
  // Every region uses the whole zAIU team, even with fewer tiles: with threads
  // bound to places, a region with fewer threads than the previous one costs
  // in libomp 2 to 4 us more with OMP_PROC_BIND=close, 7 to 9 us with spread.
  if (by_cost) {
    zdnn_status status = ZDNN_OK;
#pragma omp parallel for num_threads(num_threads)
    for (uint32_t i = 0; i < BT * MT * NT; ++i) {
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
      if (zdnnx_is_computed(s))
        zdnnx_copy_data_to_full(&ty);
      zdnnx_free_tile_buffer(&ta);
      zdnnx_free_tile_buffer(&tb);
      zdnnx_free_tile_buffer(&tc);
      zdnnx_free_tile_buffer(&ty);
      record_tile_status(&status, s);
    }
    return status;
  }

  // Iterate over the tiles along the first dim of A.
  // Only enable parallelism at this level if there are enough work.
  zdnn_status status = ZDNN_OK;
#pragma omp parallel for num_threads(num_threads) if (split_bs_only)
  for (uint32_t bs = 0; bs < BT; ++bs) {
#pragma omp parallel for num_threads(num_threads) if (split_m)
    for (uint32_t m = 0; m < MT; ++m) {
      /* Prepare and set an A tile at index (0, 0, m, 0). */
      zdnnx_tile ta;
      zdnnx_set_tile(&si_a, &ta, NULL, bs, 0, m, 0);
      /* Copy if reuse is off. */
      zdnnx_copy_data_to_tile(&ta);

      // Iterate over the tiles along the second dim of B.
#pragma omp parallel for shared(m, ta, is_bcast)                               \
    num_threads(num_threads) if (split_n)
      for (uint32_t n = 0; n < NT; ++n) {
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
        zdnn_status s = zdnnx_seq_matmul(&ta.data, &tb.data, &tc.data,
            transpose_a, transpose_b, op_type, &ty.data, is_bcast);

        /* Copy the output tile at (0, 0, m, n) to the full output. */
        if (zdnnx_is_computed(s))
          zdnnx_copy_data_to_full(&ty);

        /* Free the B, C and Y tile buffers. */
        zdnnx_free_tile_buffer(&tb);
        zdnnx_free_tile_buffer(&tc);
        zdnnx_free_tile_buffer(&ty);
        record_tile_status(&status, s);
      }

      // Free the A tile buffer.
      zdnnx_free_tile_buffer(&ta);
    }
  }

  return status;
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
  // one parallel loop, if the cost parameters apply to this machine
  // (zdnnx_use_cost_params).
  uint32_t num_threads = zdnnx_get_num_zaiu_threads();
  uint32_t BS = zdnnx_get_transformed_dim(input_a, E4);
  uint32_t N = zdnnx_get_transformed_dim(input_b, E1);
  bool by_cost = zdnnx_use_cost_params() && !split_bs_only && !split_m &&
                 N <= zdnnx_get_nnpa_max_dim_size(E1) &&
                 BS == zdnnx_get_transformed_dim(output, E4);
  if (by_cost)
    zdnnx_choose_matmul_tile_sizes(BS, zdnnx_get_transformed_dim(input_a, E2),
        zdnnx_get_transformed_dim(input_a, E1), N, num_threads,
        zdnnx_get_quantized_matmul_tile_cost, !int8_a, n_unit, &ts_e2, &ts_e1);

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
  // Every region uses the whole zAIU team, even with fewer tiles: with threads
  // bound to places, a region with fewer threads than the previous one costs
  // in libomp 2 to 4 us more with OMP_PROC_BIND=close, 7 to 9 us with spread.
  if (by_cost) {
    zdnn_status status = ZDNN_OK;
#pragma omp parallel for num_threads(num_threads)
    for (uint32_t i = 0; i < BT * MT * NT; ++i) {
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
      if (zdnnx_is_computed(s))
        zdnnx_copy_data_to_full(&ty);
      zdnnx_free_tile_buffer(&ta);
      zdnnx_free_tile_buffer(&tb);
      zdnnx_free_tile_buffer(&tc);
      zdnnx_free_tile_buffer(&ty);
      record_tile_status(&status, s);
    }
    return status;
  }

  // Iterate over the tiles along the first dim of A.
  // Only enable parallelism at this level if there are enough work.
  zdnn_status status = ZDNN_OK;
#pragma omp parallel for num_threads(num_threads) if (split_bs_only)
  for (uint32_t bs = 0; bs < BT; ++bs) {
#pragma omp parallel for num_threads(num_threads) if (split_m)
    for (uint32_t m = 0; m < MT; ++m) {
      /* Prepare and set an A tile at index (0, 0, m, 0). */
      zdnnx_tile ta;
      zdnnx_set_tile(&si_a, &ta, NULL, bs, 0, m, 0);
      /* Copy if reuse is off. */
      zdnnx_copy_data_to_tile(&ta);

      // Iterate over the tiles along the second dim of B.
#pragma omp parallel for shared(m, ta) num_threads(num_threads) if (split_n)
      for (uint32_t n = 0; n < NT; ++n) {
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
        zdnn_status s = zdnn_quantized_matmul_op(&ta.data, &tb.data, &tc.data,
            op_type, clip_min, clip_max, disable_clipping, dequantize,
            pre_computed, NULL, &ty.data);

        /* Copy the output tile at (0, 0, m, n) to the full output. */
        if (zdnnx_is_computed(s))
          zdnnx_copy_data_to_full(&ty);

        /* Free the B, C and Y tile buffers. */
        zdnnx_free_tile_buffer(&tb);
        zdnnx_free_tile_buffer(&tc);
        zdnnx_free_tile_buffer(&ty);
        record_tile_status(&status, s);
      }

      // Free the A tile buffer.
      zdnnx_free_tile_buffer(&ta);
    }
  }

  return status;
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

  // Collapse the input dimensions into E4 to expose enough parallel work while
  // preserving reuse.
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
  zdnn_status status = ZDNN_OK;
#pragma omp parallel for num_threads(num_tiles) collapse(4)
  for (uint32_t e4 = 0; e4 < num_tiles_e4; ++e4) {
    for (uint32_t e3 = 0; e3 < num_tiles_e3; ++e3) {
      for (uint32_t e2 = 0; e2 < num_tiles_e2; ++e2) {
        for (uint32_t e1 = 0; e1 < num_tiles_e1; ++e1) {
          // Prepare tile structs.
          zdnnx_tile tx, ty;
          zdnnx_set_tile(&si_x, &tx, NULL, e4, e3, e2, e1);
          zdnnx_set_tile(&si_y, &ty, NULL, e4, e3, e2, e1);
          zdnnx_copy_data_to_tile(&tx);

          zdnn_status s = zdnnx_seq_unary_elementwise(
              &tx.data, scalar_input, &ty.data, op_type);
          if (zdnnx_is_computed(s))
            zdnnx_copy_data_to_full(&ty);

          // Free buffers.
          zdnnx_free_tile_buffer(&tx);
          zdnnx_free_tile_buffer(&ty);
          record_tile_status(&status, s);
        }
      }
    }
  }

  return status;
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

  // Collapse the input dimensions into E4 to expose enough parallel work while
  // preserving reuse.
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
  zdnn_status status = ZDNN_OK;
#pragma omp parallel for num_threads(num_tiles) collapse(4)
  for (uint32_t e4 = 0; e4 < num_tiles_e4; ++e4) {
    for (uint32_t e3 = 0; e3 < num_tiles_e3; ++e3) {
      for (uint32_t e2 = 0; e2 < num_tiles_e2; ++e2) {
        for (uint32_t e1 = 0; e1 < num_tiles_e1; ++e1) {
          // Prepare tile structs.
          zdnnx_tile ta, tb, ty;

          zdnnx_set_tile(&si_a, &ta, NULL, e4, e3, e2, e1);
          zdnnx_set_tile(&si_b, &tb, NULL, e4, e3, e2, e1);
          zdnnx_set_tile(&si_y, &ty, NULL, e4, e3, e2, e1);

          zdnnx_copy_data_to_tile(&ta);
          zdnnx_copy_data_to_tile(&tb);

          zdnn_status s = zdnnx_seq_binary_elementwise(
              &ta.data, &tb.data, &ty.data, op_type);
          if (zdnnx_is_computed(s))
            zdnnx_copy_data_to_full(&ty);

          // Free buffers.
          zdnnx_free_tile_buffer(&ta);
          zdnnx_free_tile_buffer(&tb);
          zdnnx_free_tile_buffer(&ty);
          record_tile_status(&status, s);
        }
      }
    }
  }

  return status;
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
  zdnn_status status = ZDNN_OK;
#pragma omp parallel for num_threads(num_tiles) collapse(2)
  for (uint32_t e4 = 0; e4 < num_tiles_e4; ++e4) {
    for (uint32_t e2 = 0; e2 < num_tiles_e2; ++e2) {
      // Prepare tile structs.
      zdnnx_tile tx, ty;

      zdnnx_set_tile(&si_x, &tx, NULL, e4, 0, e2, 0);
      zdnnx_set_tile(&si_y, &ty, NULL, e4, 0, e2, 0);

      zdnnx_copy_data_to_tile(&tx);
      zdnn_status s = zdnnx_seq_softmax(&tx.data, NULL, act_func, &ty.data);
      if (zdnnx_is_computed(s))
        zdnnx_copy_data_to_full(&ty);

      // Free buffers.
      zdnnx_free_tile_buffer(&tx);
      zdnnx_free_tile_buffer(&ty);
      record_tile_status(&status, s);
    }
  }
  return status;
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
  if (zdnnx_is_computed(status))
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
  // First error of the tiles, or if none failed, their first warning.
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
#pragma omp parallel num_threads(num_threads)
    {
      uint32_t n = omp_get_num_threads(), tid = omp_get_thread_num();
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
        record_tile_status(&status, tile_status);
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
#pragma omp parallel for num_threads(num_threads)
  for (uint32_t i = 0; i < num_tiles; ++i) {
    // Mask entry of the first batch element (i * tile_size) in this tile.
    uint32_t im = (i * tile_size / H) / mask_tile_size;
    zdnn_status tile_status = sdpa_3d_tile(&split, i, im, 0, transpose_kt);
    record_tile_status(&status, tile_status);
  }

  return status;
}

#endif // ZDNNX_WITH_OMP
