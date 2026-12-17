/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===-------------------------- seq_ops.c ---------------------------------===//
//
// Copyright 2025-2026 The IBM Research Authors.
//
// =============================================================================
//
// Sequential operations that split ztensors into tiles but use a single zAIU to
// run with the tiles.
//
//===----------------------------------------------------------------------===//

#include <assert.h>
#include <float.h>
#ifdef ZDNNX_WITH_OMP
#include <omp.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#include "../OMMemoryCache.h"
#include "seq_ops.h"
#include "zdnnx.h"
#include "zdnnx_ops.h"
#include "zdnnx_private.h"
// -----------------------------------------------------------------------------
// Element-wise operations
// -----------------------------------------------------------------------------

/**
 * Select tile sizes so that the sizes do not exceed the maximum values in NNPA,
 * e.g. max dim sizes and max tensor size.
 */
static void select_tile_sizes(const zdnn_ztensor *t, uint32_t *ts_e4,
    uint32_t *ts_e3, uint32_t *ts_e2, uint32_t *ts_e1) {
  uint32_t shape[4];
  zdnnx_get_transformed_shape(t, shape);
  uint32_t max_dim_size_e4 = zdnnx_get_nnpa_max_dim_size(E4);
  uint32_t max_dim_size_e3 = zdnnx_get_nnpa_max_dim_size(E3);
  uint32_t max_dim_size_e2 = zdnnx_get_nnpa_max_dim_size(E2);
  uint32_t max_dim_size_e1 = zdnnx_get_nnpa_max_dim_size(E1);
  uint64_t max_tensor_size = zdnnx_get_nnpa_max_tensor_size();

  bool e4_exceeded = (shape[E4] > max_dim_size_e4);
  bool e3_exceeded = (shape[E3] > max_dim_size_e3);
  bool e2_exceeded = (shape[E2] > max_dim_size_e2);
  bool e1_exceeded = (shape[E1] > max_dim_size_e1);

  bool include_e4 = (ts_e4 != NULL);
  bool include_e3 = (ts_e3 != NULL);
  bool include_e2 = (ts_e2 != NULL);
  bool include_e1 = (ts_e1 != NULL);

  // If there is a tile dimension exceeding the max dim size, use the max dim
  // size.
  // Stickification: (e4, e3, e2, e1) -> (e4, e1/64, e3, e2/32, 32, 64)
  uint32_t tmp_e4 = shape[E4];
  uint32_t tmp_e3 = shape[E3];
  uint32_t tmp_e2 = shape[E2];
  uint32_t tmp_e1 = shape[E1];

  if (include_e4 && e4_exceeded)
    tmp_e4 = max_dim_size_e4;
  if (include_e1 && e1_exceeded) {
    tmp_e1 = max_dim_size_e1;
    // E4 is the outer loop of E1 in stickified tensor.
    // To avoid data copy, split E4 into chunks of 1 element.
    if (include_e4)
      tmp_e4 = 1;
  }
  if (include_e3 && e3_exceeded) {
    tmp_e3 = max_dim_size_e3;
    // E4, E1 are the outer loops of E3 in stickified tensor.
    // To avoid data copy, split E4, E1 into chunks of 1 element.
    if (include_e4)
      tmp_e4 = 1;
    if (include_e1 && (tmp_e1 > 64))
      tmp_e1 = 64;
  }
  if (include_e2 && e2_exceeded) {
    tmp_e2 = max_dim_size_e2;
    // E4, E1, E3 are the outer loops of E2 in stickified tensor.
    // To avoid data copy, split E4, E1, E3 into chunks of 1 element.
    if (include_e4)
      tmp_e4 = 1;
    if (include_e1 && (tmp_e1 > 64))
      tmp_e1 = 64;
    if (include_e3)
      tmp_e3 = 1;
  }

  // If exceeded the max tensor size, decrease dim size in this order E4, E1,
  // E3, E2 to maximize the buffer reuse:
  uint64_t total_tile_size = (uint64_t)(tmp_e4) * (uint64_t)(tmp_e3) *
                             (uint64_t)(tmp_e2) * (uint64_t)(tmp_e1);
  if (total_tile_size > max_tensor_size) {
    uint32_t *tmp_ptrs[4] = {&tmp_e4, &tmp_e1, &tmp_e3, &tmp_e2};
    bool includes[4] = {include_e4, include_e1, include_e3, include_e2};
    for (int i = 0; i < 4; ++i) {
      if (!includes[i])
        continue;
      // Minimum value, nothing to adjust.
      if (*tmp_ptrs[i] == 1)
        continue;
        // Select a new dim size that makes total_tile_size smaller than
        // max_tensor_size.
#ifdef ZDNNX_DEBUG
      int e_idx = 0;
      if (i == 0)
        e_idx = 4;
      else if (i == 1)
        e_idx = 1;
      else if (i == 2)
        e_idx = 3;
      else if (i == 3)
        e_idx = 2;
      printf("Exceeding the max tensor size: tile_size: %ld, "
             "max_tensor_size: %ld. Adjusting E%d... \n",
          total_tile_size, max_tensor_size, e_idx);
#endif
      *tmp_ptrs[i] = CEIL(*tmp_ptrs[i], CEIL(total_tile_size, max_tensor_size));
      total_tile_size = (uint64_t)(tmp_e4) * (uint64_t)(tmp_e3) *
                        (uint64_t)(tmp_e2) * (uint64_t)(tmp_e1);
      // Good tile size. Stop searching.
      if (total_tile_size <= max_tensor_size) {
        break;
      }
    }
  }

  // Dimensions are unchanged, return false.
  if (tmp_e1 == shape[E1] && tmp_e2 == shape[E2] && tmp_e3 == shape[E3] &&
      tmp_e4 == shape[E4])
    return;

  if (include_e4)
    *ts_e4 = tmp_e4;
  if (include_e3)
    *ts_e3 = tmp_e3;
  if (include_e2)
    *ts_e2 = tmp_e2;
  if (include_e1)
    *ts_e1 = tmp_e1;
}

zdnn_status zdnnx_seq_unary_elementwise(const zdnn_ztensor *input,
    const void *scalar_input, zdnn_ztensor *output, ElemementwiseOp op_type) {
#ifdef ZDNNX_DEBUG
  printf("[UnaryElementwise op_type %d]\n", op_type);
#endif

  // Select suitable tile sizes.
  uint32_t ts_e4 = 0, ts_e3 = 0, ts_e2 = 0, ts_e1 = 0;
  select_tile_sizes(input, &ts_e4, &ts_e3, &ts_e2, &ts_e1);

  // Prepare split information, unless no tile size is set.
  zdnnx_split_info si_x, si_y;
  bool one_tile = (ts_e4 | ts_e3 | ts_e2 | ts_e1) == 0;
#ifdef ZDNNX_DEBUG
  one_tile = false; // Prepare it anyway, to print it.
#endif
  if (!one_tile) {
    zdnnx_prepare_split_info(
        &si_x, input, ts_e4, ts_e3, ts_e2, ts_e1, "UnaryElementwise X");
    zdnnx_prepare_split_info(
        &si_y, output, ts_e4, ts_e3, ts_e2, ts_e1, "UnaryElementwise Y");
    one_tile = zdnnx_has_one_tile(&si_x);
  }

  // No splitting, call the zdnn op without any changes.
  if (one_tile) {
    zdnn_status status;
    if (op_type == ZDNNX_EXP_OP)
      status = zdnn_exp(input, output);
    else if (op_type == ZDNNX_GELU_OP)
      status = zdnn_gelu(input, output);
    else if (op_type == ZDNNX_INVSQRT_OP)
      status = zdnn_invsqrt(input, *(const float *)scalar_input, output);
    else if (op_type == ZDNNX_LOG_OP)
      status = zdnn_log(input, output);
    else if (op_type == ZDNNX_RELU_OP)
      status = zdnn_relu(input, scalar_input, output);
    else if (op_type == ZDNNX_SIGMOID_OP)
      status = zdnn_sigmoid(input, output);
    else if (op_type == ZDNNX_SQRT_OP)
      status = zdnn_sqrt(input, output);
    else if (op_type == ZDNNX_TANH_OP)
      status = zdnn_tanh(input, output);
    else
      status = ZDNN_UNAVAILABLE_FUNCTION;
    return status;
  }

  // Prepare a shared buffer for all tiles if data copy occurs.
  char *tile_buff_x = NULL;
  char *tile_buff_y = NULL;
  if (zdnnx_has_no_buffer_reuse(&si_x))
    tile_buff_x = zdnnx_alloc_buffer(&si_x);
  if (zdnnx_has_no_buffer_reuse(&si_y))
    tile_buff_y = zdnnx_alloc_buffer(&si_y);
  // Prepare tile structs.
  zdnnx_tile tx, ty;

  // Call zdnn op on each tile.
  zdnn_status status = ZDNN_UNAVAILABLE_FUNCTION;
  uint32_t num_tiles_e4 = zdnnx_get_num_tiles(&si_x, E4);
  uint32_t num_tiles_e3 = zdnnx_get_num_tiles(&si_x, E3);
  uint32_t num_tiles_e2 = zdnnx_get_num_tiles(&si_x, E2);
  uint32_t num_tiles_e1 = zdnnx_get_num_tiles(&si_x, E1);
  for (uint32_t e4 = 0; e4 < num_tiles_e4; ++e4) {
    for (uint32_t e3 = 0; e3 < num_tiles_e3; ++e3) {
      for (uint32_t e2 = 0; e2 < num_tiles_e2; ++e2) {
        for (uint32_t e1 = 0; e1 < num_tiles_e1; ++e1) {
          zdnnx_set_tile(&si_x, &tx, tile_buff_x, e4, e3, e2, e1);
          zdnnx_set_tile(&si_y, &ty, tile_buff_y, e4, e3, e2, e1);
          zdnnx_copy_data_to_tile(&tx);

          if (op_type == ZDNNX_EXP_OP)
            status = zdnn_exp(&tx.data, &ty.data);
          else if (op_type == ZDNNX_GELU_OP)
            status = zdnn_gelu(&tx.data, &ty.data);
          else if (op_type == ZDNNX_INVSQRT_OP)
            status =
                zdnn_invsqrt(&tx.data, *(const float *)scalar_input, &ty.data);
          else if (op_type == ZDNNX_LOG_OP)
            status = zdnn_log(&tx.data, &ty.data);
          else if (op_type == ZDNNX_RELU_OP)
            status = zdnn_relu(&tx.data, scalar_input, &ty.data);
          else if (op_type == ZDNNX_SIGMOID_OP)
            status = zdnn_sigmoid(&tx.data, &ty.data);
          else if (op_type == ZDNNX_SQRT_OP)
            status = zdnn_sqrt(&tx.data, &ty.data);
          else if (op_type == ZDNNX_TANH_OP)
            status = zdnn_tanh(&tx.data, &ty.data);

          zdnnx_copy_data_to_full(&ty);
        }
      }
    }
  }

  // Free buffers.
  zdnnx_free_buffer(tile_buff_x);
  zdnnx_free_buffer(tile_buff_y);

  return status;
}

zdnn_status zdnnx_seq_binary_elementwise(const zdnn_ztensor *input_a,
    const zdnn_ztensor *input_b, zdnn_ztensor *output,
    ElemementwiseOp op_type) {
#ifdef ZDNNX_DEBUG
  printf("[BinaryElementwise op_type %d]\n", op_type);
#endif

  // Select suitable tile sizes.
  uint32_t ts_e4 = 0, ts_e3 = 0, ts_e2 = 0, ts_e1 = 0;
  select_tile_sizes(input_a, &ts_e4, &ts_e3, &ts_e2, &ts_e1);

  // Prepare split information, unless no tile size is set.
  zdnnx_split_info si_a, si_b, si_y;
  bool one_tile = (ts_e4 | ts_e3 | ts_e2 | ts_e1) == 0;
#ifdef ZDNNX_DEBUG
  one_tile = false; // Prepare it anyway, to print it.
#endif
  if (!one_tile) {
    zdnnx_prepare_split_info(
        &si_a, input_a, ts_e4, ts_e3, ts_e2, ts_e1, "BinaryElementwise A");
    zdnnx_prepare_split_info(
        &si_b, input_b, ts_e4, ts_e3, ts_e2, ts_e1, "BinaryElementwise B");
    zdnnx_prepare_split_info(
        &si_y, output, ts_e4, ts_e3, ts_e2, ts_e1, "BinaryElementwise Y");
    one_tile = zdnnx_has_one_tile(&si_a);
  }

  // No splitting, call the zdnn op without any changes.
  if (one_tile) {
    zdnn_status status;
    if (op_type == ZDNNX_ADD_OP)
      status = zdnn_add(input_a, input_b, output);
    else if (op_type == ZDNNX_SUB_OP)
      status = zdnn_sub(input_a, input_b, output);
    else if (op_type == ZDNNX_MUL_OP)
      status = zdnn_mul(input_a, input_b, output);
    else if (op_type == ZDNNX_DIV_OP)
      status = zdnn_div(input_a, input_b, output);
    else if (op_type == ZDNNX_MAX_OP)
      status = zdnn_max(input_a, input_b, output);
    else if (op_type == ZDNNX_MIN_OP)
      status = zdnn_min(input_a, input_b, output);
    else
      status = ZDNN_UNAVAILABLE_FUNCTION;
    return status;
  }

  // Prepare a shared buffer for all tiles if data copy occurs.
  char *tile_buff_a = NULL;
  char *tile_buff_b = NULL;
  char *tile_buff_y = NULL;
  if (zdnnx_has_no_buffer_reuse(&si_a))
    tile_buff_a = zdnnx_alloc_buffer(&si_a);
  if (zdnnx_has_no_buffer_reuse(&si_b))
    tile_buff_b = zdnnx_alloc_buffer(&si_b);
  if (zdnnx_has_no_buffer_reuse(&si_y))
    tile_buff_y = zdnnx_alloc_buffer(&si_y);
  // Prepare tile structs.
  zdnnx_tile ta, tb, ty;

  // Call zdnn op on each tile.
  zdnn_status status = ZDNN_UNAVAILABLE_FUNCTION;
  uint32_t num_tiles_e4 = zdnnx_get_num_tiles(&si_a, E4);
  uint32_t num_tiles_e3 = zdnnx_get_num_tiles(&si_a, E3);
  uint32_t num_tiles_e2 = zdnnx_get_num_tiles(&si_a, E2);
  uint32_t num_tiles_e1 = zdnnx_get_num_tiles(&si_a, E1);
  for (uint32_t e4 = 0; e4 < num_tiles_e4; ++e4) {
    for (uint32_t e3 = 0; e3 < num_tiles_e3; ++e3) {
      for (uint32_t e2 = 0; e2 < num_tiles_e2; ++e2) {
        for (uint32_t e1 = 0; e1 < num_tiles_e1; ++e1) {
          zdnnx_set_tile(&si_a, &ta, tile_buff_a, e4, e3, e2, e1);
          zdnnx_set_tile(&si_b, &tb, tile_buff_b, e4, e3, e2, e1);
          zdnnx_set_tile(&si_y, &ty, tile_buff_y, e4, e3, e2, e1);

          zdnnx_copy_data_to_tile(&ta);
          zdnnx_copy_data_to_tile(&tb);

          if (op_type == ZDNNX_ADD_OP)
            status = zdnn_add(&ta.data, &tb.data, &ty.data);
          else if (op_type == ZDNNX_SUB_OP)
            status = zdnn_sub(&ta.data, &tb.data, &ty.data);
          else if (op_type == ZDNNX_MUL_OP)
            status = zdnn_mul(&ta.data, &tb.data, &ty.data);
          else if (op_type == ZDNNX_DIV_OP)
            status = zdnn_div(&ta.data, &tb.data, &ty.data);
          else if (op_type == ZDNNX_MAX_OP)
            status = zdnn_max(&ta.data, &tb.data, &ty.data);
          else if (op_type == ZDNNX_MIN_OP)
            status = zdnn_min(&ta.data, &tb.data, &ty.data);

          zdnnx_copy_data_to_full(&ty);
        }
      }
    }
  }

  // Free buffers.
  zdnnx_free_buffer(tile_buff_a);
  zdnnx_free_buffer(tile_buff_b);
  zdnnx_free_buffer(tile_buff_y);

  return status;
}

zdnn_status zdnnx_seq_softmax(const zdnn_ztensor *input, void *save_area,
    zdnn_softmax_act act_func, zdnn_ztensor *output) {
#ifdef ZDNNX_DEBUG
  printf("[Softmax]\n");
#endif

  // Select suitable tile sizes.
  // For softmax, do not split E1 since it affects accuracy of the final result.
  uint32_t ts_e4 = 0, ts_e3 = 0, ts_e2 = 0;
  select_tile_sizes(input, &ts_e4, &ts_e3, &ts_e2, NULL);

  // Prepare split information, unless no tile size is set.
  zdnnx_split_info si_x, si_y;
  bool one_tile = (ts_e4 | ts_e3 | ts_e2) == 0;
#ifdef ZDNNX_DEBUG
  one_tile = false; // Prepare it anyway, to print it.
#endif
  if (!one_tile) {
    zdnnx_prepare_split_info(&si_x, input, ts_e4, ts_e3, ts_e2, 0, "Softmax X");
    zdnnx_prepare_split_info(
        &si_y, output, ts_e4, ts_e3, ts_e2, 0, "Softmax Y");
    one_tile = zdnnx_has_one_tile(&si_x);
  }

  // No splitting, call the zdnn softmax without any changes.
  if (one_tile) {
#ifdef ZDNNX_DEBUG
    printf("[Softmax] calling the original zdnn softmax.\n");
#endif
    return zdnn_softmax(input, save_area, act_func, output);
  }

  // Prepare a shared buffer for all tiles if data copy occurs.
  char *tile_buff_x = NULL;
  char *tile_buff_y = NULL;
  if (zdnnx_has_no_buffer_reuse(&si_x))
    tile_buff_x = zdnnx_alloc_buffer(&si_x);
  if (zdnnx_has_no_buffer_reuse(&si_y))
    tile_buff_y = zdnnx_alloc_buffer(&si_y);
  // Prepare tile structs.
  zdnnx_tile tx, ty;

  // Call zdnn_softmax on each tile. Not use save_area.
  // TODO: could we reuse save_area in particular in the parallel scenario?
  zdnn_status status = ZDNN_OK;
  uint32_t num_tiles_e4 = zdnnx_get_num_tiles(&si_x, E4);
  uint32_t num_tiles_e3 = zdnnx_get_num_tiles(&si_x, E3);
  uint32_t num_tiles_e2 = zdnnx_get_num_tiles(&si_x, E2);
  for (uint32_t e4 = 0; e4 < num_tiles_e4; ++e4) {
    for (uint32_t e3 = 0; e3 < num_tiles_e3; ++e3) {
      for (uint32_t e2 = 0; e2 < num_tiles_e2; ++e2) {
        zdnnx_set_tile(&si_x, &tx, tile_buff_x, e4, e3, e2, 0);
        zdnnx_set_tile(&si_y, &ty, tile_buff_y, e4, e3, e2, 0);

        zdnnx_copy_data_to_tile(&tx);
        status = zdnn_softmax(&tx.data, NULL, act_func, &ty.data);
        zdnnx_copy_data_to_full(&ty);
      }
    }
  }

  // Free buffers.
  zdnnx_free_buffer(tile_buff_x);
  zdnnx_free_buffer(tile_buff_y);

  return status;
}

static inline zdnn_status call_zdnn_matmul_op(const zdnn_ztensor *input_a,
    const zdnn_ztensor *input_b, const zdnn_ztensor *input_c, bool transpose_a,
    bool transpose_b, int op_type, zdnn_ztensor *output, bool is_bcast) {
  if (transpose_a || transpose_b)
    return zdnn_matmul_transpose_op(input_a, input_b, input_c,
        transpose_a ? 1 : 0, transpose_b ? 1 : 0, op_type, output);
  if (is_bcast)
    return zdnn_matmul_bcast_op(
        input_a, input_b, input_c, (zdnn_matmul_bcast_ops)op_type, output);
  return zdnn_matmul_op(
      input_a, input_b, input_c, (zdnn_matmul_ops)op_type, output);
}

zdnn_status zdnnx_seq_matmul(const zdnn_ztensor *input_a,
    const zdnn_ztensor *input_b, const zdnn_ztensor *input_c, bool transpose_a,
    bool transpose_b, int op_type, zdnn_ztensor *output, bool is_bcast) {
#ifdef ZDNNX_DEBUG
  printf("[MatMul, tranpsose_a: %s, tranpsose_b: %s, is_bcast: %s]\n",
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

  // Select suitable tile sizes for E4, E2, E1 tile size. E3 is always 1.
  // If a tensor is transposed,  only split its E4.
  uint32_t ts_e4 = 0, ts_e2 = 0, ts_e1 = 0;
  select_tile_sizes(input_a, &ts_e4, NULL, transpose_a ? NULL : &ts_e2, NULL);
  select_tile_sizes(input_b, &ts_e4, NULL, NULL, transpose_b ? NULL : &ts_e1);
  select_tile_sizes(output, &ts_e4, NULL, transpose_a ? NULL : &ts_e2,
      transpose_b ? NULL : &ts_e1);

  // Prepare split information, unless no tile size is set.
  zdnnx_split_info si_a, si_b, si_c, si_y;
  bool one_tile = (ts_e4 | ts_e2 | ts_e1) == 0;
#ifdef ZDNNX_DEBUG
  one_tile = false; // Prepare it anyway, to print it.
#endif
  if (!one_tile) {
    zdnnx_prepare_split_info(&si_a, input_a, ts_e4, 0, ts_e2, 0, "MatMul A");
    zdnnx_prepare_split_info(&si_b, input_b, ts_e4, 0, 0, ts_e1, "MatMul B");
    zdnnx_prepare_split_info(&si_c, input_c, ts_e4, 0, 0, ts_e1, "MatMul C");
    zdnnx_prepare_split_info(&si_y, output, ts_e4, 0, ts_e2, ts_e1, "MatMul Y");
    one_tile = zdnnx_has_one_tile(&si_a) && zdnnx_has_one_tile(&si_b);
  }

  // No splitting, call the zdnn matmul without any changes.
  if (one_tile) {
#ifdef ZDNNX_DEBUG
    printf("[MatMul] calling the original zdnn matmul.\n");
#endif
    zdnn_status status = call_zdnn_matmul_op(input_a, input_b, input_c,
        transpose_a, transpose_b, op_type, output, is_bcast);
    return status;
  }

  // Prepare a shared buffer for all tiles if data copy occurs.
  char *tile_buff_a = NULL;
  char *tile_buff_b = NULL;
  char *tile_buff_c = NULL;
  char *tile_buff_y = NULL;
  if (zdnnx_has_no_buffer_reuse(&si_a))
    tile_buff_a = zdnnx_alloc_buffer(&si_a);
  if (zdnnx_has_no_buffer_reuse(&si_b))
    tile_buff_b = zdnnx_alloc_buffer(&si_b);
  if (zdnnx_has_no_buffer_reuse(&si_c))
    tile_buff_c = zdnnx_alloc_buffer(&si_c);
  if (zdnnx_has_no_buffer_reuse(&si_y))
    tile_buff_y = zdnnx_alloc_buffer(&si_y);
  // Prepare tile structs.
  zdnnx_tile ta, tb, tc, ty;

  // Call zdnn_matmul_op on each tile.
  // For each output tile at index (m, n): Y(m, n) = A(m, K) * B(K, n).
  zdnn_status status = ZDNN_OK;
  uint32_t B = zdnnx_get_num_tiles(&si_a, E4);
  uint32_t M = zdnnx_get_num_tiles(&si_a, E2);
  uint32_t N = zdnnx_get_num_tiles(&si_b, E1);
  for (uint32_t b = 0; b < B; ++b) {
    for (uint32_t m = 0; m < M; ++m) {
      /* Prepare and set an A tile at index (0, 0, m, 0). */
      zdnnx_set_tile(&si_a, &ta, tile_buff_a, b, 0, m, 0);
      /* Copy if reuse is off. */
      zdnnx_copy_data_to_tile(&ta);

      // Iterate over the tiles along the second dim of B.
      for (uint32_t n = 0; n < N; ++n) {
        /* Prepare and set B and C tiles at index (0, 0, 0, n). */
        zdnnx_set_tile(&si_b, &tb, tile_buff_b, (is_stacked) ? b : 0, 0, 0, n);
        zdnnx_set_tile(&si_c, &tc, tile_buff_c, (is_stacked) ? b : 0, 0, 0, n);
        /* Copy if reuse is off. */
        zdnnx_copy_data_to_tile(&tb);
        zdnnx_copy_data_to_tile(&tc);

        /* Prepare and set an output tile at index (0, 0, m, n). */
        zdnnx_set_tile(&si_y, &ty, tile_buff_y, b, 0, m, n);

        /* Operation */
        status = call_zdnn_matmul_op(&ta.data, &tb.data, &tc.data, transpose_a,
            transpose_b, op_type, &ty.data, is_bcast);

        /* Copy the output tile at (0, 0, m, n) to the full output. */
        zdnnx_copy_data_to_full(&ty);
      }
    }
  }

  // Free buffers.
  zdnnx_free_buffer(tile_buff_a);
  zdnnx_free_buffer(tile_buff_b);
  zdnnx_free_buffer(tile_buff_c);
  zdnnx_free_buffer(tile_buff_y);
  return status;
}

#define PAGE_4K 4096
#define HUGE_PAGE_SIZE (1024 * 1024)
// Smallest size of a scratch buffer, i.e. the buffer of an intermediate
// ztensor allocated by huge_page_malloc_4k, that is taken from the memory cache
// of the onnx-mlir runtime (OMCacheTryAllocLocal), which keeps freed buffers
// for reuse. The cache saves the page faults of first touching a large buffer,
// but its lock and its buffers are shared by the threads on all chips, which
// slows down the many small buffers allocated by tiles running in parallel, one
// thread per chip: an SDPA on 16 heads with one query row takes 43 us on 8
// threads with the cache, and 27 us without.
#define CACHED_SCRATCH_MIN_SIZE HUGE_PAGE_SIZE

// Locality of the cache buffers of the calling thread: its OpenMP place, so
// that a buffer is preferably reused on the place that last used it, or -1 when
// threads are not bound to places and may move. A place is a chip with the
// recommended settings (OMP_PLACES=sockets, or KMP_AFFINITY with
// granularity=socket). With OMP_PLACES=cores, it is a core, and a buffer is
// preferably reused on the same core.
static int get_cache_locality(void) {
#ifdef ZDNNX_WITH_OMP
  return (omp_get_num_places() > 1) ? omp_get_place_num() : -1;
#else
  return -1;
#endif
}

static void *huge_page_malloc_4k(size_t size) {
  if (size == 0)
    return malloc(size);
  // Reuse a block freed by an earlier call when the size is in the cached
  // range. Cached blocks are 4 KB aligned, and 1 MB aligned from 1 MB up.
  void *ptr = size >= CACHED_SCRATCH_MIN_SIZE
                  ? OMCacheTryAllocLocal(size, get_cache_locality())
                  : NULL;
  if (ptr)
    return ptr;
#if defined(__linux__) && defined(MADV_HUGEPAGE)
  if (size >= HUGE_PAGE_SIZE) {
    if (posix_memalign(&ptr, HUGE_PAGE_SIZE, size) == 0) {
      madvise(ptr, size, MADV_HUGEPAGE);
      return ptr;
    }
  }
#endif
  if (posix_memalign(&ptr, PAGE_4K, size) == 0)
    return ptr;
  return malloc(size);
}

// Use the portable __builtin_prefetch on all platforms, including z/OS.
// ibm-clang64 does not provide the XL C intrinsics __dcbt/__dcbtst/__dcbf
// (they are not declared by <builtins.h> there), so calling them left
// unresolved symbols at link time.
static inline void prefetch_read(const void *ptr, uintptr_t offset) {
  __builtin_prefetch((void *)((uintptr_t)ptr + offset), 0);
}

static inline void prefetch_write(const void *ptr, uintptr_t offset) {
  __builtin_prefetch((void *)((uintptr_t)ptr + offset), 1);
}

// There is no portable built-in equivalent of __dcbf (cache line flush), so
// this is intentionally a no-op. It is only a performance hint.
static inline void cache_flush(const void *ptr, uintptr_t offset) {
  (void)ptr;
  (void)offset;
}

// Broadcast a column vector [1, S, 1] to a tile [1, S, T] in stickified space.
// 3DS layout: (e4, e2, e1) -> (e4, ceil(e1/64), 1, ceil(e2/32), 32, 64).
// Each stick row in the source has one DLFLOAT16 value at position 0.
// We replicate it across all 64 positions, then copy page 0 to all ceil(T/64)
// pages.
static void broadcast_column_to_tile(
    const zdnn_ztensor *col, zdnn_ztensor *tile) {
  uint32_t S = col->pre_transformed_desc->dim2;
  uint32_t T = tile->pre_transformed_desc->dim1;
  uint32_t num_stick_groups = (S + 31) / 32;
  uint32_t num_pages = (T + 63) / 64;
  uint32_t page_bytes = num_stick_groups * 4096;

  const char *src = (const char *)col->buffer;
  char *dst = (char *)tile->buffer;

  for (uint32_t c = 0; c < num_stick_groups; c++) {
    uint64_t group_offset = (uint64_t)c * 4096;
    prefetch_read(src, group_offset);
    for (uint32_t r = 0; r < 32; r++) {
      uint64_t offset = group_offset + r * 128;
      if (r + 1 < 32)
        prefetch_read(src, offset + 128);
      prefetch_write(dst, offset);
      uint16_t val;
      memcpy(&val, src + offset, sizeof(val));
      uint16_t *row = (uint16_t *)(dst + offset);
      for (uint32_t j = 0; j < 64; j++)
        row[j] = val;
      cache_flush(dst, offset);
    }
  }

  for (uint32_t p = 1; p < num_pages; p++)
    memcpy(dst + (uint64_t)p * page_bytes, dst, page_bytes);

  tile->is_transformed = true;
}

// Free buffer and heap-allocated descriptors of an intermediate ztensor, then
// clear it, so that freeing it again (e.g. at the final cleanup, after a
// failed re-create) does nothing.
static void free_ztensor(zdnn_ztensor *zt) {
  // Consistency check of the ztensor (see swap_ztensor_buffers): the free
  // below depends on buffer_size, the size given to huge_page_malloc_4k.
  assert((!zt->buffer ||
             zt->buffer_size == zdnn_getsize_ztensor(zt->transformed_desc)) &&
         "ztensor buffer_size does not match its descriptor");
  // A buffer smaller than CACHED_SCRATCH_MIN_SIZE was not taken from the memory
  // cache, so it is freed directly, without the cache lock. A larger one is
  // given back to the cache (OMCacheFree), which finds it by address, or frees
  // it if the cache does not own it.
  if (zt->buffer_size >= CACHED_SCRATCH_MIN_SIZE)
    OMCacheFree(zt->buffer);
  else
    free(zt->buffer);
  free(zt->pre_transformed_desc);
  free(zt->transformed_desc);
  memset(zt, 0, sizeof(*zt));
}

// Swap the buffers of two intermediate ztensors, each with its buffer_size, so
// that each ztensor stays self-consistent. The descriptors are not swapped:
// both ztensors must have the same shape and layout.
static void swap_ztensor_buffers(zdnn_ztensor *a, zdnn_ztensor *b) {
  void *buffer = a->buffer;
  uint64_t bufferSize = a->buffer_size;
  a->buffer = b->buffer;
  a->buffer_size = b->buffer_size;
  b->buffer = buffer;
  b->buffer_size = bufferSize;
}

// Helper to create a 3DS ztensor, allocate buffer, and optionally stickify.
static zdnn_status create_3ds_ztensor(
    uint32_t s, uint32_t m, uint32_t n, zdnn_ztensor *zt, float *fp32_data) {
  zdnn_tensor_desc *pre = malloc(sizeof(zdnn_tensor_desc));
  zdnn_tensor_desc *trans = malloc(sizeof(zdnn_tensor_desc));
  if (!pre || !trans) {
    free(pre);
    free(trans);
    return ZDNN_ALLOCATION_FAILURE;
  }
  zdnn_init_pre_transformed_desc(ZDNN_3DS, FP32, pre, s, m, n);
  zdnn_status rc = zdnn_generate_transformed_desc(pre, trans);
  if (rc != ZDNN_OK) {
    free(pre);
    free(trans);
    return rc;
  }
  zdnn_init_ztensor(pre, trans, zt);
  uint64_t buf_size = zdnn_getsize_ztensor(trans);
  zt->buffer = huge_page_malloc_4k(buf_size);
  if (!zt->buffer) {
    free(pre);
    free(trans);
    memset(zt, 0, sizeof(*zt)); // Nothing left for free_ztensor.
    return ZDNN_ALLOCATION_FAILURE;
  }
  zt->buffer_size = buf_size;
  if (fp32_data) {
    rc = zdnn_transform_ztensor(zt, fp32_data);
  } else {
    zt->is_transformed = true;
  }
  return rc;
}

// Helper to create a 2DS ztensor and allocate its buffer, not initialized.
static zdnn_status create_2ds_ztensor(
    uint32_t s, uint32_t n, zdnn_ztensor *zt) {
  zdnn_tensor_desc *pre = malloc(sizeof(zdnn_tensor_desc));
  zdnn_tensor_desc *trans = malloc(sizeof(zdnn_tensor_desc));
  if (!pre || !trans) {
    free(pre);
    free(trans);
    return ZDNN_ALLOCATION_FAILURE;
  }
  zdnn_init_pre_transformed_desc(ZDNN_2DS, FP32, pre, s, n);
  zdnn_status rc = zdnn_generate_transformed_desc(pre, trans);
  if (rc != ZDNN_OK) {
    free(pre);
    free(trans);
    return rc;
  }
  zdnn_init_ztensor(pre, trans, zt);
  uint64_t buf_size = zdnn_getsize_ztensor(trans);
  zt->buffer = huge_page_malloc_4k(buf_size);
  if (!zt->buffer) {
    free(pre);
    free(trans);
    memset(zt, 0, sizeof(*zt)); // Nothing left for free_ztensor.
    return ZDNN_ALLOCATION_FAILURE;
  }
  zt->buffer_size = buf_size;
  zt->is_transformed = true;
  return ZDNN_OK;
}

static zdnn_status create_2ds_zero_bias(
    uint32_t s, uint32_t n, zdnn_ztensor *zt) {
  zdnn_status rc = create_2ds_ztensor(s, n, zt);
  if (rc == ZDNN_OK)
    memset(zt->buffer, 0, zt->buffer_size);
  return rc;
}

// Access to the rows of a ztensor whose transformed shape [E4, E3, E2, E1] has
// E3 = 1, where a row is the E1 elements at one index of E4 and E2. The
// ztensor stores a row in sticks of 64 elements (128 bytes), and 32 sticks of
// consecutive rows along E2 in a stick page of 4 KB. Two layouts are handled:
// one row per batch element (E4 > 1, E2 = 1), each row in its own stick pages,
// or all rows packed along E2 (E4 = 1), 32 rows per stick page.
typedef struct {
  char *buffer;
  bool batched; // One row per batch element (E4 > 1).
  uint32_t NC;  // Sticks per row, ceil(E1 / 64).
  uint32_t PB;  // Stick pages along E2, ceil(E2 / 32).
} ztensor_rows;

static void init_ztensor_rows(ztensor_rows *r, const zdnn_ztensor *zt) {
  r->buffer = (char *)zt->buffer;
  r->batched = zdnnx_get_transformed_dim(zt, E4) > 1;
  r->NC = CEIL(zdnnx_get_transformed_dim(zt, E1), AIU_2BYTE_CELLS_PER_STICK);
  r->PB = CEIL(zdnnx_get_transformed_dim(zt, E2), AIU_STICKS_PER_PAGE);
}

// Address of the stick that holds elements [64 c, 64 c + 64) of row `row`.
static inline char *get_row_stick(
    const ztensor_rows *r, uint32_t row, uint32_t c) {
  uint32_t e4 = r->batched ? row : 0;
  uint32_t e2 = r->batched ? 0 : row;
  uint64_t page = ((uint64_t)e4 * r->NC + c) * r->PB + e2 / AIU_STICKS_PER_PAGE;
  return r->buffer + page * AIU_PAGESIZE_IN_BYTES +
         (e2 % AIU_STICKS_PER_PAGE) * AIU_BYTES_PER_STICK;
}

// Zero the padding rows of the last stick page of each stick column of zt,
// whose rows are packed along E2 (E4 = 1). The zAIU also reads these rows in
// ops along E1, such as softmax, and buffers under 1 MB come uninitialized
// from the heap, where leftover data can make zDNN warn about out-of-range
// values.
static void zero_padding_rows(zdnn_ztensor *zt) {
  ztensor_rows r;
  init_ztensor_rows(&r, zt);
  uint32_t rows = zdnnx_get_transformed_dim(zt, E2);
  uint32_t pad = r.PB * AIU_STICKS_PER_PAGE - rows;
  if (pad == 0)
    return;
  for (uint32_t c = 0; c < r.NC; ++c)
    memset(get_row_stick(&r, rows, c), 0, (uint64_t)pad * AIU_BYTES_PER_STICK);
}

// Copy row b / h of src to row b of dst for b in [0, B), so that each src row
// fills h consecutive dst rows (h = 1 copies row by row). src and dst have the
// same E1 and may use either layout of ztensor_rows.
static void copy_rows(
    const zdnn_ztensor *src, zdnn_ztensor *dst, uint32_t B, uint32_t h) {
  ztensor_rows rs, rd;
  init_ztensor_rows(&rs, src);
  init_ztensor_rows(&rd, dst);
  for (uint32_t b = 0; b < B; ++b)
    for (uint32_t c = 0; c < rd.NC; ++c)
      memcpy(get_row_stick(&rd, b, c), get_row_stick(&rs, b / h, c),
          AIU_BYTES_PER_STICK);
}

// Status s of an op in the chains of the SDPA functions below, where each op
// uses the outputs of the ops before it and the chain stops at the first error.
// A warning, with which the op still computed its whole output
// (zdnnx_is_computed), gives ZDNN_OK so that the chain goes on, and the first
// one is kept in *warning, which the SDPA returns if no op failed.
static zdnn_status continue_on_warning(zdnn_status s, zdnn_status *warning) {
  if (s == ZDNN_OK || !zdnnx_is_computed(s))
    return s;
  if (*warning == ZDNN_OK)
    *warning = s;
  return ZDNN_OK;
}

// Basic SDPA: Output = Softmax(Q * KT + Mask) * V
//
// Dimension key: B=batches*heads, S=seq_len, SK=key_seq_len, H=head_dim,
//                HV=value_dim.
//
// Inputs (all 3DS stickified):
//   Q      [B, S, H]   -- queries
//   KT     [B, H, SK]  -- transposed keys
//   Mask   [BM, S, SK] -- attention mask (additive), B % BM == 0. When BM != B,
//                         mask entry b / (B / BM) is used for batch element b.
//   V      [B, SK, HV] -- values
// Output:
//   output [B, S, HV]
//
// Allocates full scratch [B,S,SK] internally, does matmul+add+softmax, then
// trailing matmul with V. Used for small S and as fallback when
// ZDNNX_SDPA_3D_BASIC is set.
static zdnn_status sdpa_3d_basic(const zdnn_ztensor *Q, const zdnn_ztensor *KT,
    const zdnn_ztensor *mask, const zdnn_ztensor *V, bool transpose_kt,
    zdnn_ztensor *output) {
#ifdef ZDNNX_DEBUG
  printf("[SDPA3D Basic, transpose_kt: %s]\n", transpose_kt ? "true" : "false");
#endif
  zdnn_status status = ZDNN_OK, warning = ZDNN_OK;

  uint32_t B = zdnnx_get_transformed_dim(Q, E4);
  uint32_t S = zdnnx_get_transformed_dim(Q, E2);
  // KT=[B,H,SK] when transpose_kt=false: SK is E1.
  // K=[B,SK,H]  when transpose_kt=true:  SK is E2.
  uint32_t SK = transpose_kt ? zdnnx_get_transformed_dim(KT, E2)
                             : zdnnx_get_transformed_dim(KT, E1);
  uint32_t HV = zdnnx_get_transformed_dim(V, E1);

  zdnn_ztensor scores = {0}, masked_scores = {0}, probs = {0}, bias1 = {0},
               bias2 = {0};

  // scores = Q * KT (or Q * K when transpose_kt)
  status = create_3ds_ztensor(B, S, SK, &scores, NULL);
  if (status == ZDNN_OK)
    status = create_2ds_zero_bias(B, SK, &bias1);
  if (status == ZDNN_OK) {
    if (transpose_kt)
      status = zdnnx_matmul_transpose_op(
          Q, KT, &bias1, 0, 1, MATMUL_OP_ADDITION, &scores);
    else
      status = zdnnx_matmul_op(Q, KT, &bias1, MATMUL_OP_ADDITION, &scores);
    status = continue_on_warning(status, &warning);
  }
  free_ztensor(&bias1);

  // masked_scores = scores + mask
  if (status == ZDNN_OK)
    status = create_3ds_ztensor(B, S, SK, &masked_scores, NULL);
  if (status == ZDNN_OK) {
    uint32_t BM = zdnnx_get_transformed_dim(mask, E4);
    if (BM == B) {
      status = continue_on_warning(
          zdnnx_add(&scores, mask, &masked_scores), &warning);
    } else {
      // zdnn_add does not broadcast, so add mask entry b / H to each batch
      // element b of scores. Splitting along E4 only gives zero-copy views.
      assert(B % BM == 0 && "B must be divisible by BM for broadcasting");
      uint32_t H = B / BM;
      zdnnx_split_info si_scores, si_mask, si_masked_scores;
      zdnnx_prepare_split_info(
          &si_scores, &scores, 1, 0, 0, 0, "SDPA3D Basic scores");
      zdnnx_prepare_split_info(&si_mask, mask, 1, 0, 0, 0, "SDPA3D Basic Mask");
      zdnnx_prepare_split_info(&si_masked_scores, &masked_scores, 1, 0, 0, 0,
          "SDPA3D Basic masked scores");
      for (uint32_t b = 0; b < B && status == ZDNN_OK; ++b) {
        zdnnx_tile ts, tm, tms;
        zdnnx_set_tile(&si_scores, &ts, NULL, b, 0, 0, 0);
        zdnnx_set_tile(&si_mask, &tm, NULL, b / H, 0, 0, 0);
        zdnnx_set_tile(&si_masked_scores, &tms, NULL, b, 0, 0, 0);
        status = continue_on_warning(
            zdnnx_add(&ts.data, &tm.data, &tms.data), &warning);
      }
    }
  }
  free_ztensor(&scores);

  // probs = softmax(masked_scores);
  if (status == ZDNN_OK)
    status = create_3ds_ztensor(B, S, SK, &probs, NULL);

  if (status == ZDNN_OK)
    status = continue_on_warning(
        zdnnx_softmax(&masked_scores, NULL, SOFTMAX_ACT_NONE, &probs),
        &warning);
  free_ztensor(&masked_scores);

  // output = probs * V
  if (status == ZDNN_OK)
    status = create_2ds_zero_bias(B, HV, &bias2);
  if (status == ZDNN_OK)
    status = continue_on_warning(
        zdnnx_matmul_op(&probs, V, &bias2, MATMUL_OP_ADDITION, output),
        &warning);
  free_ztensor(&bias2);
  free_ztensor(&probs);

  return (status == ZDNN_OK) ? warning : status;
}

// SDPA with one query row (S = 1, e.g. in decoding):
//   output = softmax(Q x KT + mask) x V,
// with B = batches * heads, SK the key length, H the head size and HV the value
// size, on 3DS ztensors:
//   Q [B, 1, H], KT [B, H, SK] (or K [B, SK, H] when transpose_kt),
//   mask [BM, 1, SK] with B % BM == 0, V [B, SK, HV], output [B, 1, HV].
// A 3DS ztensor [B, 1, SK] holds the single row of each batch element b in its
// own stick pages (4 KB, 32 rows of 64 elements), so it uses only 1 of the 32
// rows of each page, and the zAIU time of an op follows the number of pages.
// So:
// - the mask is added by the first matmul as its 2DS bias [B, SK], which has
//   the same layout as the 3DS [B, 1, SK]: the bias is a view of the mask, or,
//   if the mask is broadcast (BM < B), a copy of mask entry b / (B / BM) for
//   each batch element b;
// - the softmax runs on the rows packed into [1, B, SK], which has up to 32
//   times fewer pages, and its result is copied back to [B, 1, SK] for the
//   matmul with V.
static zdnn_status sdpa_3d_one_row(const zdnn_ztensor *Q,
    const zdnn_ztensor *KT, const zdnn_ztensor *mask, const zdnn_ztensor *V,
    bool transpose_kt, zdnn_ztensor *output) {
#ifdef ZDNNX_DEBUG
  printf(
      "[SDPA3D One Row, transpose_kt: %s]\n", transpose_kt ? "true" : "false");
#endif
  zdnn_status status = ZDNN_OK, warning = ZDNN_OK;

  uint32_t B = zdnnx_get_transformed_dim(Q, E4);
  uint32_t SK = transpose_kt ? zdnnx_get_transformed_dim(KT, E2)
                             : zdnnx_get_transformed_dim(KT, E1);
  uint32_t HV = zdnnx_get_transformed_dim(V, E1);
  uint32_t BM = zdnnx_get_transformed_dim(mask, E4);
  assert(B % BM == 0 && "B must be divisible by BM for broadcasting");

  zdnn_ztensor scores = {0}, packed_scores = {0}, packed_probs = {0},
               mask_rows = {0}, bias2 = {0};
  zdnn_tensor_desc mask_bias_pre, mask_bias_trans;
  zdnn_ztensor mask_bias;
  const zdnn_ztensor *bias = &mask_bias;

  // scores = Q * KT + mask (or Q * K + mask when transpose_kt)
  status = create_3ds_ztensor(B, 1, SK, &scores, NULL);
  if (status == ZDNN_OK && BM == B) {
    zdnn_init_pre_transformed_desc(
        ZDNN_2DS, mask->pre_transformed_desc->type, &mask_bias_pre, B, SK);
    status = zdnn_generate_transformed_desc(&mask_bias_pre, &mask_bias_trans);
    zdnn_init_ztensor(&mask_bias_pre, &mask_bias_trans, &mask_bias);
    mask_bias.buffer = mask->buffer;
    mask_bias.buffer_size = zdnn_getsize_ztensor(&mask_bias_trans);
    mask_bias.is_transformed = true;
    assert(
        mask_bias.buffer_size == zdnn_getsize_ztensor(mask->transformed_desc) &&
        "mask [B, 1, SK] and bias [B, SK] must have the same layout");
  } else if (status == ZDNN_OK) {
    status = create_2ds_ztensor(B, SK, &mask_rows);
    if (status == ZDNN_OK)
      copy_rows(mask, &mask_rows, B, B / BM);
    bias = &mask_rows;
  }
  if (status == ZDNN_OK) {
    if (transpose_kt)
      status = zdnnx_matmul_transpose_op(
          Q, KT, bias, 0, 1, MATMUL_OP_ADDITION, &scores);
    else
      status = zdnnx_matmul_op(Q, KT, bias, MATMUL_OP_ADDITION, &scores);
    status = continue_on_warning(status, &warning);
  }
  free_ztensor(&mask_rows);

  // probs = softmax(scores), computed on the packed rows and copied back into
  // the scores buffer.
  if (status == ZDNN_OK)
    status = create_3ds_ztensor(1, B, SK, &packed_scores, NULL);
  if (status == ZDNN_OK)
    status = create_3ds_ztensor(1, B, SK, &packed_probs, NULL);
  if (status == ZDNN_OK) {
    zero_padding_rows(&packed_scores);
    copy_rows(&scores, &packed_scores, B, 1);
    status = continue_on_warning(
        zdnnx_softmax(&packed_scores, NULL, SOFTMAX_ACT_NONE, &packed_probs),
        &warning);
  }
  if (status == ZDNN_OK)
    copy_rows(&packed_probs, &scores, B, 1);
  free_ztensor(&packed_scores);
  free_ztensor(&packed_probs);

  // output = probs * V
  if (status == ZDNN_OK)
    status = create_2ds_zero_bias(B, HV, &bias2);
  if (status == ZDNN_OK)
    status = continue_on_warning(
        zdnnx_matmul_op(&scores, V, &bias2, MATMUL_OP_ADDITION, output),
        &warning);
  free_ztensor(&bias2);
  free_ztensor(&scores);

  return (status == ZDNN_OK) ? warning : status;
}

// clang-format off
// FlashAttention for standard scaled dot-product attention (SDPA):
//   Output = Softmax(Q * KT + Mask) * V
//
// Dimension key: B=batches*heads, S=seq_len, SK=key_seq_len, H=head_dim,
//                HV=value_dim, T=tile_size (SK is tiled into N_t tiles of T).
//
// Inputs (all 3DS stickified):
//   Q      [B, S, H]   -- queries
//   KT     [B, H, SK]  -- transposed keys
//   Mask   [B, S, SK]  -- attention mask (additive, -inf for masked positions)
//   V      [B, SK, HV] -- values
// Output:
//   output [B, S, HV]
//
// Computes exact attention without materializing the full [B, S, SK]
// probability matrix. Instead, tiles KT/Mask/V along the key dimension
// (SK = N_t * T) and maintains per batch element:
//   M   [S,1]   -- running row-wise max of scores (for numerical stability)
//   D   [S,1]   -- running row-wise sum of exp(scores - M)
//   O   [S,HV]  -- running weighted output accumulator
//
// First tile (c=0) -- no prior state, write directly to accumulators:
//   1. scores   = Q * KT[0] + Mask[0]                  [S, T]
//   2. M        = row_max(scores)                       [S, 1]
//   3. P        = exp(scores - M)                       [S, T]
//   4. D        = row_sum(P)                            [S, 1]
//   5. O        = P * V[0]                              [S, HV]
//
// Remaining tiles (c=1..N_t-1) -- online softmax update:
//   1. scores   = Q * KT[c] + Mask[c]                  [S, T]
//   2. new_max  = max(M, row_max(scores))              [S, 1]
//   3. corr     = exp(M - new_max)                     [S, 1]
//   4. M        = new_max
//   6. P        = exp(scores - new_max)                [S, T]
//   5. D        = D * corr + row_sum(P)
//   7. O        = O * corr + P * V[c]
//
// After all tiles:
//   output = O / D   (broadcast D across columns)
//
// Memory footprint (per batch element):
//   scratch_tile [S,T]   -- scores before softmax
//   p_tile       [S,T]   -- exp(scores - new_max), separate buffer because
//                           broadcast_column_to_tile overwrites its target
//   o_acc        [S,HV]  -- output accumulator
//   pv_tmp       [S,HV]  -- scratch for P*V[c] and broadcast temporaries
//   block_max    [S,1]   -- reused as tile_rowsum (non-overlapping lifetimes)
//   + several    [S,1]   -- M, D, old_max, correction
// clang-format on
static zdnn_status flash_attention(const zdnn_ztensor *Q,
    const zdnn_ztensor *KT, const zdnn_ztensor *mask, const zdnn_ztensor *V,
    uint32_t tile_size, bool transpose_kt, zdnn_ztensor *output) {
#ifdef ZDNNX_DEBUG
  printf("[SDPA3D Flash, transpose_kt: %s]\n", transpose_kt ? "true" : "false");
#endif
  zdnn_status status = ZDNN_OK, warning = ZDNN_OK;
  uint32_t S = zdnnx_get_transformed_dim(Q, E2);
  uint32_t HV = zdnnx_get_transformed_dim(V, E1);
  // T tiles SK, the K and V rows.
  uint32_t SK_kt = zdnnx_get_transformed_dim(KT, transpose_kt ? E2 : E1);
  uint32_t T = (tile_size < SK_kt) ? tile_size : SK_kt;

#ifdef ZDNNX_DEBUG
  uint32_t SK = zdnnx_get_transformed_dim(mask, E1);
  uint32_t B = zdnnx_get_transformed_dim(Q, E4);
  printf("[SDPA3D Flash] S=%u, SK=%u, T=%u, B=%u, HV=%u\n", S, SK, T, B, HV);
#endif

  float *fp32_buf = NULL;
  zdnn_ztensor ones_zt = {0};
  zdnn_ztensor max_row_zt = {0}, sum_row_zt = {0};
  zdnn_ztensor old_max_zt = {0}, block_max_zt = {0};
  zdnn_ztensor correction_zt = {0};
  zdnn_ztensor scratch_tile = {0}, p_tile = {0}, bias_qkt = {0}, bias_1 = {0};
  zdnn_ztensor o_acc = {0}, pv_tmp = {0}, bias_v = {0};

  // ones [1, T, 1] for row-sum matmul.
  fp32_buf = (float *)malloc(T * sizeof(float));
  if (!fp32_buf)
    status = ZDNN_ALLOCATION_FAILURE;
  if (status == ZDNN_OK) {
    for (uint32_t i = 0; i < T; i++)
      fp32_buf[i] = 1.0f;
    status = create_3ds_ztensor(1, T, 1, &ones_zt, fp32_buf);
  }
  // Helper [1, S, 1] tensors (reused across tiles).
  // Running max [1, S, 1]
  if (status == ZDNN_OK)
    status = create_3ds_ztensor(1, S, 1, &max_row_zt, NULL);
  // Running sum [1, S, 1]
  if (status == ZDNN_OK)
    status = create_3ds_ztensor(1, S, 1, &sum_row_zt, NULL);
  if (status == ZDNN_OK)
    status = create_3ds_ztensor(1, S, 1, &old_max_zt, NULL);
  // block_max_zt is also reused as tile_rowsum (non-overlapping lifetimes).
  if (status == ZDNN_OK)
    status = create_3ds_ztensor(1, S, 1, &block_max_zt, NULL);
  if (status == ZDNN_OK)
    status = create_3ds_ztensor(1, S, 1, &correction_zt, NULL);

  // scratch_tile [1, S, T] -- holds scores.
  if (status == ZDNN_OK)
    status = create_3ds_ztensor(1, S, T, &scratch_tile, NULL);
  // p_tile [1, S, T] -- holds P = exp(scores - max).
  if (status == ZDNN_OK)
    status = create_3ds_ztensor(1, S, T, &p_tile, NULL);

  // Zero bias for Q*KT matmul: 2DS{1, T}, reused across all tiles.
  if (status == ZDNN_OK)
    status = create_2ds_zero_bias(1, T, &bias_qkt);
  // Zero bias for sum matmul: 2DS{1, 1}.
  if (status == ZDNN_OK)
    status = create_2ds_zero_bias(1, 1, &bias_1);
  // Output accumulator O [1, S, HV].
  if (status == ZDNN_OK)
    status = create_3ds_ztensor(1, S, HV, &o_acc, NULL);
  // Temp buffer for P * V[c] [1, S, HV].
  if (status == ZDNN_OK)
    status = create_3ds_ztensor(1, S, HV, &pv_tmp, NULL);
  // Zero bias for P*V matmul: 2DS{1, HV}.
  if (status == ZDNN_OK)
    status = create_2ds_zero_bias(1, HV, &bias_v);

  if (status == ZDNN_OK) {
    zdnnx_split_info si_q, si_kt, si_mask, si_v, si_out;
    zdnnx_prepare_split_info(&si_q, Q, 1, 0, 0, 0, "Flash Q");
    // When transpose_kt, K=[B,SK,H]: split SK along E2.
    // Otherwise, KT=[B,H,SK]: split SK along E1.
    if (transpose_kt)
      zdnnx_prepare_split_info(&si_kt, KT, 1, 0, T, 0, "Flash K(transKT)");
    else
      zdnnx_prepare_split_info(&si_kt, KT, 1, 0, 0, T, "Flash KT");
    zdnnx_prepare_split_info(&si_mask, mask, 1, 0, 0, T, "Flash Mask");
    zdnnx_prepare_split_info(&si_v, V, 1, 0, T, 0, "Flash V");
    zdnnx_prepare_split_info(&si_out, output, 1, 0, 0, 0, "Flash Out");

    uint32_t num_tiles_batch = zdnnx_get_num_tiles(&si_q, E4);
    uint32_t num_tiles_sequence = transpose_kt
                                      ? zdnnx_get_num_tiles(&si_kt, E2)
                                      : zdnnx_get_num_tiles(&si_kt, E1);

    bool has_tail_tile = !zdnnx_is_equal_split(&si_kt);

    zdnnx_tile tq, tkt, tmask, tv, tout;

    for (uint32_t b = 0; b < num_tiles_batch && status == ZDNN_OK; ++b) {
      zdnnx_set_tile(&si_q, &tq, NULL, b, 0, 0, 0);
      /* Copy if reuse is off. */
      zdnnx_copy_data_to_tile(&tq);

      // -- First tile (c=0): no correction needed, write directly to
      // accumulators.
      zdnnx_set_tile(&si_kt, &tkt, NULL, b, 0, 0, 0);
      /* Copy if reuse is off. */
      zdnnx_copy_data_to_tile(&tkt);
      zdnnx_set_tile(&si_mask, &tmask, NULL, b, 0, 0, 0);
      /* Copy if reuse is off. */
      zdnnx_copy_data_to_tile(&tmask);
      zdnnx_set_tile(&si_v, &tv, NULL, b, 0, 0, 0);
      /* Copy if reuse is off. */
      zdnnx_copy_data_to_tile(&tv);

      // 1. scores = Q * KT[0] + Mask[0]
      status = continue_on_warning(
          call_zdnn_matmul_op(&tq.data, &tkt.data, &bias_qkt, false,
              transpose_kt, MATMUL_OP_ADDITION, &scratch_tile, false),
          &warning);
      if (status == ZDNN_OK)
        status = continue_on_warning(
            zdnn_add(&scratch_tile, &tmask.data, &scratch_tile), &warning);

      // 2. max_row = row_max(scores) -- directly into max_row
      if (status == ZDNN_OK)
        status = continue_on_warning(
            zdnn_reduce(&scratch_tile, NULL, REDUCE_OP_MAXIMUM, &max_row_zt),
            &warning);

      // 3. P = exp(scores - max_row)
      if (status == ZDNN_OK) {
        broadcast_column_to_tile(&max_row_zt, &p_tile);
        status = continue_on_warning(
            zdnn_sub(&scratch_tile, &p_tile, &p_tile), &warning);
      }
      if (status == ZDNN_OK)
        status = continue_on_warning(zdnn_exp(&p_tile, &p_tile), &warning);

      // 4. D = row_sum(P) -- directly into sum_row
      if (status == ZDNN_OK)
        status = continue_on_warning(zdnn_matmul_op(&p_tile, &ones_zt, &bias_1,
                                         MATMUL_OP_ADDITION, &sum_row_zt),
            &warning);

      // 5. O = P * V[0] -- directly into o_acc
      if (status == ZDNN_OK)
        status = continue_on_warning(zdnn_matmul_op(&p_tile, &tv.data, &bias_v,
                                         MATMUL_OP_ADDITION, &o_acc),
            &warning);

      // -- Remaining tiles (c=1..N_t-1): full online softmax update.
      for (uint32_t c = 1; c < num_tiles_sequence && status == ZDNN_OK; ++c) {
        // If the last tile is partial, allocate smaller intermediate buffers.
        // - ones_zt [1, T, 1]
        // - scratch_tile [1, S, T]
        // - p_tile [1, S, T]
        // - bias_qkt [1, T]
        if ((c == num_tiles_sequence - 1) && has_tail_tile) {
          // Free old buffers.
          free_ztensor(&ones_zt);
          free_ztensor(&scratch_tile);
          free_ztensor(&p_tile);
          free_ztensor(&bias_qkt);
          uint32_t last_T = transpose_kt ? si_kt.last_tile_shape[E2]
                                         : si_kt.last_tile_shape[E1];

          // ones [1, T, 1] for row-sum matmul.
          // Reuse fp32_buf that is larger than last_T.
          status = create_3ds_ztensor(1, last_T, 1, &ones_zt, fp32_buf);
          // scratch_tile [1, S, T] -- holds scores.
          if (status == ZDNN_OK)
            status = create_3ds_ztensor(1, S, last_T, &scratch_tile, NULL);
          // p_tile [1, S, T] -- holds P = exp(scores - max).
          if (status == ZDNN_OK)
            status = create_3ds_ztensor(1, S, last_T, &p_tile, NULL);
          // Zero bias for Q*KT matmul: 2DS{1, T}, reused across all tiles.
          if (status == ZDNN_OK)
            status = create_2ds_zero_bias(1, last_T, &bias_qkt);
        }

        if (transpose_kt)
          zdnnx_set_tile(&si_kt, &tkt, NULL, b, 0, c, 0);
        else
          zdnnx_set_tile(&si_kt, &tkt, NULL, b, 0, 0, c);
        /* Copy if reuse is off. */
        zdnnx_copy_data_to_tile(&tkt);
        zdnnx_set_tile(&si_mask, &tmask, NULL, b, 0, 0, c);
        /* Copy if reuse is off. */
        zdnnx_copy_data_to_tile(&tmask);
        zdnnx_set_tile(&si_v, &tv, NULL, b, 0, c, 0);
        /* Copy if reuse is off. */
        zdnnx_copy_data_to_tile(&tv);

        // 1. scores = Q * KT[c] + Mask[c]  [S, T]
        if (status == ZDNN_OK)
          status = continue_on_warning(
              call_zdnn_matmul_op(&tq.data, &tkt.data, &bias_qkt, false,
                  transpose_kt, MATMUL_OP_ADDITION, &scratch_tile, false),
              &warning);
        if (status == ZDNN_OK)
          status = continue_on_warning(
              zdnn_add(&scratch_tile, &tmask.data, &scratch_tile), &warning);

        // 2. block_max = row_max(scores)  [S, 1]
        if (status == ZDNN_OK)
          status = continue_on_warning(zdnn_reduce(&scratch_tile, NULL,
                                           REDUCE_OP_MAXIMUM, &block_max_zt),
              &warning);

        // 3. Update running max via buffer swap.
        if (status == ZDNN_OK) {
          swap_ztensor_buffers(&old_max_zt, &max_row_zt);
          status = continue_on_warning(
              zdnn_max(&old_max_zt, &block_max_zt, &max_row_zt), &warning);
        }

        // 4. correction = exp(old_max - new_max)  [S, 1]
        if (status == ZDNN_OK)
          status = continue_on_warning(
              zdnn_sub(&old_max_zt, &max_row_zt, &correction_zt), &warning);
        if (status == ZDNN_OK)
          status = continue_on_warning(
              zdnn_exp(&correction_zt, &correction_zt), &warning);

        // 5. D = D * correction
        if (status == ZDNN_OK)
          status = continue_on_warning(
              zdnn_mul(&sum_row_zt, &correction_zt, &sum_row_zt), &warning);

        // 6. P = exp(scores - max_row)  [S, T]
        if (status == ZDNN_OK)
          broadcast_column_to_tile(&max_row_zt, &p_tile);
        if (status == ZDNN_OK)
          status = continue_on_warning(
              zdnn_sub(&scratch_tile, &p_tile, &p_tile), &warning);
        if (status == ZDNN_OK)
          status = continue_on_warning(zdnn_exp(&p_tile, &p_tile), &warning);

        // 7. D = D + row_sum(P)  (reuse block_max_zt as tile_rowsum)
        if (status == ZDNN_OK)
          status =
              continue_on_warning(zdnn_matmul_op(&p_tile, &ones_zt, &bias_1,
                                      MATMUL_OP_ADDITION, &block_max_zt),
                  &warning);
        if (status == ZDNN_OK)
          status = continue_on_warning(
              zdnn_add(&sum_row_zt, &block_max_zt, &sum_row_zt), &warning);

        // 8. O = O * correction + P * V[c]
        if (status == ZDNN_OK) {
          broadcast_column_to_tile(&correction_zt, &pv_tmp);
          status =
              continue_on_warning(zdnn_mul(&o_acc, &pv_tmp, &o_acc), &warning);
        }
        if (status == ZDNN_OK)
          status =
              continue_on_warning(zdnn_matmul_op(&p_tile, &tv.data, &bias_v,
                                      MATMUL_OP_ADDITION, &pv_tmp),
                  &warning);
        if (status == ZDNN_OK)
          status =
              continue_on_warning(zdnn_add(&o_acc, &pv_tmp, &o_acc), &warning);
      }

      // Restore full-size tile buffers after processing a tail tile so
      // that the next batch iteration starts with correctly-sized buffers.
      // After an error, the loop over b stops, and they are only freed.
      if (has_tail_tile && status == ZDNN_OK) {
        free_ztensor(&ones_zt);
        free_ztensor(&scratch_tile);
        free_ztensor(&p_tile);
        free_ztensor(&bias_qkt);
        status = create_3ds_ztensor(1, T, 1, &ones_zt, fp32_buf);
        if (status == ZDNN_OK)
          status = create_3ds_ztensor(1, S, T, &scratch_tile, NULL);
        if (status == ZDNN_OK)
          status = create_3ds_ztensor(1, S, T, &p_tile, NULL);
        if (status == ZDNN_OK)
          status = create_2ds_zero_bias(1, T, &bias_qkt);
      }

      // Final normalization: output = O / D.
      if (status == ZDNN_OK) {
        broadcast_column_to_tile(&sum_row_zt, &pv_tmp);
        zdnnx_set_tile(&si_out, &tout, NULL, b, 0, 0, 0);
        status = continue_on_warning(
            zdnn_div(&o_acc, &pv_tmp, &tout.data), &warning);
        /* Copy if reuse is off. */
        zdnnx_copy_data_to_full(&tout);
      }
    }
  }

  free_ztensor(&bias_v);
  free_ztensor(&pv_tmp);
  free_ztensor(&o_acc);
  free_ztensor(&bias_1);
  free_ztensor(&bias_qkt);
  free_ztensor(&p_tile);
  free_ztensor(&scratch_tile);
  free_ztensor(&correction_zt);
  free_ztensor(&block_max_zt);
  free_ztensor(&old_max_zt);
  free_ztensor(&sum_row_zt);
  free_ztensor(&max_row_zt);
  free_ztensor(&ones_zt);
  free(fp32_buf);
  return (status == ZDNN_OK) ? warning : status;
}

zdnn_status zdnnx_seq_sdpa_3d(const zdnn_ztensor *Q, const zdnn_ztensor *KT,
    const zdnn_ztensor *mask, const zdnn_ztensor *V, bool transpose_kt,
    zdnn_ztensor *output) {
#ifdef ZDNNX_DEBUG
  printf("[SDPA3D, transpose_kt: %s]\n", transpose_kt ? "true" : "false");
#endif

  static int use_basic = -1;
  if (use_basic == -1)
    use_basic = (getenv("ZDNNX_SDPA_3D_BASIC") != NULL);

  uint32_t S = zdnnx_get_transformed_dim(Q, E2);
  uint32_t tile_size = 1024;
  // sdpa_3d_one_row and sdpa_3d_basic handle a broadcast mask (fewer mask
  // entries than batch elements) by themselves.
  if (!use_basic && S == 1)
    return sdpa_3d_one_row(Q, KT, mask, V, transpose_kt, output);
  if (use_basic || S <= tile_size)
    return sdpa_3d_basic(Q, KT, mask, V, transpose_kt, output);

  // For flash attention, the mask has B entries along E4 while Q has B*H
  // entries. Process one batch element at a time, and use the mask entry
  // (b / H) for each of them.
  uint32_t BH = zdnnx_get_transformed_dim(Q, E4);
  uint32_t BM = zdnnx_get_transformed_dim(mask, E4);
  if (BM != BH) {
    assert(BH % BM == 0 && "BH must be divisible by BM for broadcasting");
    uint32_t H = BH / BM;
    zdnn_status status = ZDNN_OK, warning = ZDNN_OK;
    zdnnx_split_info si_q, si_kt, si_mask, si_v, si_out;
    zdnnx_prepare_split_info(&si_q, Q, 1, 0, 0, 0, "SDPA3D bcast Q");
    zdnnx_prepare_split_info(&si_kt, KT, 1, 0, 0, 0, "SDPA3D bcast KT");
    zdnnx_prepare_split_info(&si_mask, mask, 1, 0, 0, 0, "SDPA3D bcast Mask");
    zdnnx_prepare_split_info(&si_v, V, 1, 0, 0, 0, "SDPA3D bcast V");
    zdnnx_prepare_split_info(&si_out, output, 1, 0, 0, 0, "SDPA3D bcast Out");
    for (uint32_t b = 0; b < BH && status == ZDNN_OK; ++b) {
      zdnnx_tile tq, tkt, tmask, tv, tout;
      zdnnx_set_tile(&si_q, &tq, NULL, b, 0, 0, 0);
      zdnnx_copy_data_to_tile(&tq);
      zdnnx_set_tile(&si_kt, &tkt, NULL, b, 0, 0, 0);
      zdnnx_copy_data_to_tile(&tkt);
      zdnnx_set_tile(&si_mask, &tmask, NULL, b / H, 0, 0, 0);
      zdnnx_copy_data_to_tile(&tmask);
      zdnnx_set_tile(&si_v, &tv, NULL, b, 0, 0, 0);
      zdnnx_copy_data_to_tile(&tv);
      zdnnx_set_tile(&si_out, &tout, NULL, b, 0, 0, 0);
      status = continue_on_warning(
          flash_attention(&tq.data, &tkt.data, &tmask.data, &tv.data, tile_size,
              transpose_kt, &tout.data),
          &warning);
      if (status == ZDNN_OK)
        zdnnx_copy_data_to_full(&tout);
      zdnnx_free_tile_buffer(&tq);
      zdnnx_free_tile_buffer(&tkt);
      zdnnx_free_tile_buffer(&tmask);
      zdnnx_free_tile_buffer(&tv);
      zdnnx_free_tile_buffer(&tout);
    }
    return (status == ZDNN_OK) ? warning : status;
  }

  // Choose tile size T: aligned to 64.
  return flash_attention(
      Q, KT, mask, V, /*tile_size*/ tile_size, transpose_kt, output);
}
