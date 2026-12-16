/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===-------------------------- omp_ops.h ---------------------------------===//
//
// Copyright 2025 The IBM Research Authors.
//
// =============================================================================
//
// Parallel operations that split ztensors into tiles and use OpenMP to run
// with the tiles on multiple zAIUs.
//
//===----------------------------------------------------------------------===//

#ifndef ZDNNX_OMP_OPS_H
#define ZDNNX_OMP_OPS_H

#ifdef ZDNNX_WITH_OMP

#include "zdnnx_ops.h"
#include "zdnnx_ops_private.h"

// Set the default placement of the zAIU threads if the user set none, and warn
// if they are not bound to chips. Called by zdnnx_init.
void zdnnx_init_placement();

// Get the number of threads for multiple zAIUs.
uint32_t zdnnx_get_num_zaiu_threads();

// Override the number of threads for multiple zAIUs (used by benchmarks to
// compare thread counts in one process).
void zdnnx_set_num_zaiu_threads(uint32_t num_threads);

zdnn_status zdnnx_omp_matmul(const zdnn_ztensor *input_a,
    const zdnn_ztensor *input_b, const zdnn_ztensor *input_c, bool transpose_a,
    bool transpose_b, int op_type, zdnn_ztensor *output, bool is_bcast);

zdnn_status zdnnx_omp_quantized_matmul(const zdnn_ztensor *input_a,
    const zdnn_ztensor *input_b, const zdnn_ztensor *input_c,
    zdnn_matmul_ops op_type, const int8_t clip_min, const int8_t clip_max,
    const bool disable_clipping, const bool dequantize, const bool pre_computed,
    void *work_area, zdnn_ztensor *output);

zdnn_status zdnnx_omp_unary_elementwise(const zdnn_ztensor *input,
    const void *scalar_input, zdnn_ztensor *output, ElemementwiseOp op_type);

zdnn_status zdnnx_omp_binary_elementwise(const zdnn_ztensor *inputA,
    const zdnn_ztensor *inputB, zdnn_ztensor *output, ElemementwiseOp op_type);

zdnn_status zdnnx_omp_softmax(const zdnn_ztensor *input, void *save_area,
    zdnn_softmax_act act_func, zdnn_ztensor *output);

zdnn_status zdnnx_omp_sdpa_3d(const zdnn_ztensor *Q, const zdnn_ztensor *KT,
    const zdnn_ztensor *Mask, const zdnn_ztensor *V, bool transpose_kt,
    zdnn_ztensor *output);

#endif // ZDNNX_WITH_OMP

#endif // ZDNNX_OMP_OPS_H
