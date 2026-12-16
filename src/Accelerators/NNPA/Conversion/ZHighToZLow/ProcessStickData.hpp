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

#include "src/Accelerators/NNPA/Conversion/ZHighToZLow/ProcessStickDataHelper.hpp"
#include "src/Accelerators/NNPA/Dialect/ZLow/DialectBuilder.hpp"
#include "src/Conversion/ONNXToKrnl/ONNXToKrnlCommon.hpp"

namespace onnx_mlir {

// Callbacks of IterateOverSticks. outerIndices are the actual (not tiled)
// indices of the first value of the current stick.
// Called once per stick, before the loop within the stick.
using StickBeforeLoopFn =
    std::function<void(const KrnlBuilder &b, DimsExpr &outerIndices)>;

// Processing the values of a stick, from the smallest unit of work up.
//
// The unit of work is one vector of archVL (8) values: a StickVectorFn
// processes the vector that starts at offsetWithinStick + archVL *
// offsetWithinVector within the current stick.
using StickVectorFn = std::function<void(const KrnlBuilder &b,
    IndexExpr offsetWithinStick, int64_t offsetWithinVector)>;
//
// Within a stick, vectors come in chunks of numVectors (the unroll factor)
// vectors: vector i of a chunk starts at offsetWithinStick + archVL * i. The
// loops are given a StickChunkFn, called once per chunk.
using StickChunkFn = std::function<void(
    const KrnlBuilder &b, IndexExpr offsetWithinStick, int64_t numVectors)>;
//
// In most cases, each vector can be processed on its own: forEachVector turns
// a StickVectorFn into a StickChunkFn that processes the vectors of the chunk
// one after the other.
StickChunkFn forEachVector(StickVectorFn processVector);
//
// Sometimes it is better to write the whole chunk explicitly, as its own
// StickChunkFn, to choose the order of its code. E.g. a reduction loads all
// the vectors of the chunk first, then computes and stores them, so that its
// loads are not held back behind the stores of the previous vectors.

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
// For each stick, beforeStickLoop is called, then processChunk for each chunk
// of unrollVL archVL vectors of a full stick. A partial stick calls
// processChunk with a single vector for each full archVL vector, and then
// processTail for the last E1 % archVL values, if any. With writePastBounds
// (stickified output), the last partial vector is also given to processChunk,
// and processTail is never called.
void IterateOverSticks(const KrnlBuilder &kb, mlir::Operation *op,
    DimsExpr &tiledLbs, DimsExpr &tiledUbs, IndexExpr E1, int64_t unrollVL,
    bool enableParallel, bool useSCFLoops, const WorkMix &workPerStick,
    bool writePastBounds, StickBeforeLoopFn beforeStickLoop,
    StickChunkFn processChunk, StickTailFn processTail);

// By definition of the conversion from dlf16 to f32, vecOfF32Vals should always
// contain pairs of vectors.
// Elementwise-style loop over the sticks of the output: stickCS holds the
// references, any number of reads and exactly one write (the output, stored in
// alloc, whose dims are outputDims). For each archVL vector,
// processVectorOfF32Vals computes the output from the read values (see
// UnifiedStickSupportList::loadComputeStore). Handles partial sticks: with a
// normal output, the last E1 % archVL values go through a small buffer,
// allocated outside of the loops' full/partial stick test so that it is hoisted
// out of the loops (or, when parallel, to the parallel region, per thread).
void IterateOverStickInputOutput(const KrnlBuilder &kb, mlir::Operation *op,
    UnifiedStickSupportList &stickCS, mlir::Value alloc, DimsExpr &outputDims,
    int64_t unrollVL, bool enableParallel, const WorkMix &workPerStick,
    UnifiedStickSupportList::IterateFctOver4xF32 processVectorOfF32Vals);

// Compute min/max from stickified input. Supports the layouts of the compiler
// generated stick code (2D, 3D, 3DS, 4D, NHWC). inputTensor is the original
// (tensor) input, used to identify its zTensor layout; input is its memref.
void emitDynamicQuantizationLinearMinMaxFromStickifiedInput(
    mlir::ConversionPatternRewriter &rewriter, mlir::Location loc,
    mlir::Operation *op, mlir::Value inputTensor, mlir::Value input,
    mlir::StringAttr inputLayout, mlir::Value &inputMin, mlir::Value &inputMax,
    bool enableSIMD, bool enableParallel);

} // namespace onnx_mlir

#endif
