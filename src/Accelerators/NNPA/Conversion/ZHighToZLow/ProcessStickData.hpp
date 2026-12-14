/*
 * SPDX-License-Identifier: Apache-2.0
 */

//====---------- ProcessStickData.cpp - Process Stick data ----------------===//
//
// Copyright 2024-25 The IBM Research Authors.
//
// =============================================================================
//
// This file implements the lowering of ZHigh operations to Krnl/Affine/SCF
// operations that operates on stickified input/output data.
//
//===----------------------------------------------------------------------===//

#ifndef ONNX_MLIR_PROCESS_STICK_DATA_H
#define ONNX_MLIR_PROCESS_STICK_DATA_H

#include "src/Accelerators/NNPA/Dialect/ZLow/DialectBuilder.hpp"
#include "src/Conversion/ONNXToKrnl/ONNXToKrnlCommon.hpp"

namespace onnx_mlir {

// Callbacks of IterateOverSticks. outerIndices are the actual (not tiled)
// indices of the first value of the current stick.
// Called once per stick, before the loop within the stick.
using StickBeforeLoopFn =
    std::function<void(const KrnlBuilder &b, DimsExpr &outerIndices)>;
// Process one vector of archVL (8) values, starting at offsetWithinStick +
// archVL * offsetWithinVector within the current stick.
using StickVectorFn = std::function<void(const KrnlBuilder &b,
    IndexExpr offsetWithinStick, int64_t offsetWithinVector)>;
// Process the last remainingScalarValues (1 to archVL-1) values of the
// innermost dim, starting at lastL within the current (last) stick.
using StickTailFn = std::function<void(const KrnlBuilder &b,
    DimsExpr &outerIndices, IndexExpr lastL, IndexExpr remainingScalarValues)>;

// Generic loop nest over the sticks of an iteration space whose innermost dim
// has E1 values. The loops iterate over [tiledLbs, tiledUbs), where the
// innermost bound is counted in sticks of 64 values and all others in values;
// the whole space is tiledLbs = {0...0} and tiledUbs = {dims[0], ...,
// ceil(E1/64)}. A caller that runs a sub-range per thread passes its own
// bounds (and enableParallel = false). Because the innermost bounds count
// sticks, a sub-range always starts on a stick boundary: only the last stick
// of the innermost dim may be partial, and it is detected against E1, not
// against tiledUbs.
// The outer loops are Krnl loops, unless useSCFLoops is set: SCF loops are
// needed when the bounds are not affine, e.g. a thread's sub-range computed by
// an explicit parallel loop.
// For each stick, beforeStickLoop is called, then processVector for each
// archVL vector of a full stick, unrolled unrollVL times. A partial stick
// calls processVector for each full archVL vector, and then processTail for
// the last E1 % archVL values, if any. With writePastBounds (stickified
// output), the last partial vector is also given to processVector, and
// processTail is never called.
void IterateOverSticks(const KrnlBuilder &kb, mlir::Operation *op,
    DimsExpr &tiledLbs, DimsExpr &tiledUbs, IndexExpr E1, int64_t unrollVL,
    bool enableParallel, bool useSCFLoops, const WorkMix &workPerStick,
    bool writePastBounds, StickBeforeLoopFn beforeStickLoop,
    StickVectorFn processVector, StickTailFn processTail);

// By definition of the conversion from dlf16 to f32, vecOfF32Vals should always
// contain pairs of vectors.
using ContiguousVectorOfF32IterateBodyFn = std::function<void(
    const KrnlBuilder &b, mlir::SmallVectorImpl<mlir::Value> &vecOfF32Vals,
    DimsExpr &loopIndices)>;

using ScalarF32IterateBodyFn = std::function<void(
    const KrnlBuilder &b, mlir::Value scalarF32Val, DimsExpr &loopIndices)>;

// TODO: eventually this method can be replaced by the one used by elementwise
// operations.

// Iterate over each values in the input's sticks, processing vectors (of 4 F32)
// with processVectorOfF32Vals, and scalars (1 F32) with processScalarF32Val, By
// definition, processVectorOfF32Vals contains either 2 or 2*unrollVL vectors.
// And processScalarF32Val process only 1 scalar value. Output is only used for
// prefetching. If output is null, skip output prefetching. In general, we
// expects lbs={0...0} and ubs=dims. WHen parallelized outside of this loop,
// then lbs and ubs can reflect the subset of iterations assigned to this
// thread. Iterations cannot be partitioned on the innermost dim.
template <class BUILDER>
void IterateOverStickInputData(const BUILDER &b, mlir::Operation *op,
    DimsExpr &lbs, DimsExpr &ubs, DimsExpr &dims, mlir::StringAttr layout,
    mlir::Value input, mlir::Value output, int64_t unrollVL,
    bool enableParallel, bool enablePrefetch,
    ContiguousVectorOfF32IterateBodyFn processVectorOfF32Vals,
    ScalarF32IterateBodyFn processScalarF32Val);

// Compute min/max from stickified input. Supports the layouts of the compiler
// generated stick code (2D, 3D, 3DS, 4D, NHWC). inputTensor is the original
// (tensor) input, used to identify its zTensor layout; input is its memref.
void emitDynamicQuantizationLinearMinMaxFromStickifiedInput(
    mlir::ConversionPatternRewriter &rewriter, mlir::Location loc,
    mlir::Operation *op, mlir::Value inputTensor, mlir::Value input,
    mlir::StringAttr inputLayout, mlir::Value &inputMin, mlir::Value &inputMax,
    bool enableSIMD, bool enableParallel);

} // namespace onnx_mlir

// Include template code.
#include "src/Accelerators/NNPA/Conversion/ZHighToZLow/ProcessStickData.hpp.inc"

#endif
