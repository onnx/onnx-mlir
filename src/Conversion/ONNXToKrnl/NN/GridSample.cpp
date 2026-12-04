/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===-------------- GridSample.cpp - Lowering GridSample Op ---------------===//
//
// Copyright 2026 The IBM Research Authors.
//
// =============================================================================
//
// This file lowers the ONNX GridSample Operator to Krnl dialect.
//
//===----------------------------------------------------------------------===//

#include "src/Conversion/ONNXToKrnl/ONNXToKrnlCommon.hpp"
#include "src/Dialect/ONNX/ONNXOps/ShapeHelper.hpp"

// Enable optimized bilinear 2D GridSample implementation (0 is disabled).
// See docs/optimization-onnx-lowering/GridSample.md for explanation of the
// approach.
#define ENABLE_GRIDSAMPLE_BILINEAR_OPT 1

using namespace mlir;

namespace onnx_mlir {

//===----------------------------------------------------------------------===//
// Helper functions for coordinate transformation
//===----------------------------------------------------------------------===//

// Transform normalized grid coordinate [-1,1] to input coordinate.
// align_corners=0: [-1,1] -> [-0.5, size-0.5].
// align_corners=1: [-1,1] -> [0, size-1].
static Value transformCoordinate(MathBuilder &math, Location loc,
    Value gridCoord, Value inputSize, int64_t alignCorners) {
  Type floatType = gridCoord.getType();

  // Convert inputSize (index) to float.
  Value inputSizeFloat = math.cast(floatType, inputSize);

  if (alignCorners == 1) {
    // x_input = ((x_grid + 1) * (size - 1)) / 2
    Value one = math.constant(floatType, 1.0);
    Value two = math.constant(floatType, 2.0);
    Value sizeMinus1 = math.sub(inputSizeFloat, one);
    Value gridPlus1 = math.add(gridCoord, one);
    Value scaled = math.mul(gridPlus1, sizeMinus1);
    return math.div(scaled, two);
  } else {
    // x_input = ((x_grid + 1) * size - 1) / 2
    Value one = math.constant(floatType, 1.0);
    Value two = math.constant(floatType, 2.0);
    Value gridPlus1 = math.add(gridCoord, one);
    Value scaled = math.mul(gridPlus1, inputSizeFloat);
    Value scaledMinus1 = math.sub(scaled, one);
    return math.div(scaledMinus1, two);
  }
}

// Check if coordinate is in bounds [0, size-1].
static Value isInBounds(
    MathBuilder &math, Location loc, Value coord, Value size) {
  Type floatType = coord.getType();
  Value zero = math.constant(floatType, 0.0);
  Value sizeFloat = math.cast(floatType, size);
  Value one = math.constant(floatType, 1.0);
  Value sizeMinus1 = math.sub(sizeFloat, one);

  Value geZero = math.sge(coord, zero);
  Value leSize = math.sle(coord, sizeMinus1);
  return math.andi(geZero, leSize);
}

// Helper to load value with padding mode handling (2D case).
// Returns zero for out-of-bounds (zeros mode) or clamped value (border mode).
static Value loadWithPadding(const KrnlBuilder &createKrnl, MathBuilder &math,
    Location loc, Value input, ArrayRef<Value> indices, Value yCoord,
    Value xCoord, Value H, Value W, StringRef paddingMode, Value zero) {
  Type floatType = yCoord.getType();

  if (paddingMode == "border") {
    // Clamp coordinates to [0, size-1].
    Value one = math.constant(floatType, 1.0);
    Value zeroFloat = math.constant(floatType, 0.0);
    Value hFloat = math.cast(floatType, H);
    Value wFloat = math.cast(floatType, W);
    Value hMax = math.sub(hFloat, one);
    Value wMax = math.sub(wFloat, one);

    Value xClamped = math.min(math.max(xCoord, zeroFloat), wMax);
    Value yClamped = math.min(math.max(yCoord, zeroFloat), hMax);
    Value xIdx = math.castToIndex(xClamped);
    Value yIdx = math.castToIndex(yClamped);

    // Build full index array.
    SmallVector<Value, 4> fullIndices(indices.begin(), indices.end());
    fullIndices.push_back(yIdx);
    fullIndices.push_back(xIdx);
    return createKrnl.load(input, fullIndices);
  } else {
    // Zeros padding: check bounds and return zero if out of bounds.
    Value inBounds = math.andi(
        isInBounds(math, loc, xCoord, W), isInBounds(math, loc, yCoord, H));
    Value xIdx = math.castToIndex(xCoord);
    Value yIdx = math.castToIndex(yCoord);

    // Build full index array.
    SmallVector<Value, 4> fullIndices(indices.begin(), indices.end());
    fullIndices.push_back(yIdx);
    fullIndices.push_back(xIdx);
    Value val = createKrnl.load(input, fullIndices);
    return math.select(inBounds, val, zero);
  }
}

// Helper to load value with padding mode handling (3D case).
// Returns zero for out-of-bounds (zeros mode) or clamped value (border mode).
static Value loadWithPadding3D(const KrnlBuilder &createKrnl, MathBuilder &math,
    Location loc, Value input, ArrayRef<Value> indices, Value zCoord,
    Value yCoord, Value xCoord, Value D, Value H, Value W,
    StringRef paddingMode, Value zero) {
  Type floatType = zCoord.getType();

  if (paddingMode == "border") {
    // Clamp coordinates to [0, size-1].
    Value one = math.constant(floatType, 1.0);
    Value zeroFloat = math.constant(floatType, 0.0);
    Value dFloat = math.cast(floatType, D);
    Value hFloat = math.cast(floatType, H);
    Value wFloat = math.cast(floatType, W);
    Value dMax = math.sub(dFloat, one);
    Value hMax = math.sub(hFloat, one);
    Value wMax = math.sub(wFloat, one);

    Value xClamped = math.min(math.max(xCoord, zeroFloat), wMax);
    Value yClamped = math.min(math.max(yCoord, zeroFloat), hMax);
    Value zClamped = math.min(math.max(zCoord, zeroFloat), dMax);
    Value xIdx = math.castToIndex(xClamped);
    Value yIdx = math.castToIndex(yClamped);
    Value zIdx = math.castToIndex(zClamped);

    // Build full index array.
    SmallVector<Value, 5> fullIndices(indices.begin(), indices.end());
    fullIndices.push_back(zIdx);
    fullIndices.push_back(yIdx);
    fullIndices.push_back(xIdx);
    return createKrnl.load(input, fullIndices);
  } else {
    // Zeros padding: check bounds and return zero if out of bounds.
    Value inBounds = math.andi(math.andi(isInBounds(math, loc, xCoord, W),
                                   isInBounds(math, loc, yCoord, H)),
        isInBounds(math, loc, zCoord, D));
    Value xIdx = math.castToIndex(xCoord);
    Value yIdx = math.castToIndex(yCoord);
    Value zIdx = math.castToIndex(zCoord);

    // Build full index array.
    SmallVector<Value, 5> fullIndices(indices.begin(), indices.end());
    fullIndices.push_back(zIdx);
    fullIndices.push_back(yIdx);
    fullIndices.push_back(xIdx);
    Value val = createKrnl.load(input, fullIndices);
    return math.select(inBounds, val, zero);
  }
}

// Compute cubic interpolation weight using Robert G. Keys method.
// Reference: https://ieeexplore.ieee.org/document/1163711
static Value computeCubicWeight(
    MathBuilder &math, Location loc, Value s, double a) {
  Type floatType = s.getType();
  Value abs_s = math.abs(s);
  Value s2 = math.mul(abs_s, abs_s);
  Value s3 = math.mul(s2, abs_s);

  Value aVal = math.constant(floatType, a);
  Value one = math.constant(floatType, 1.0);
  Value two = math.constant(floatType, 2.0);
  Value three = math.constant(floatType, 3.0);
  Value four = math.constant(floatType, 4.0);
  Value five = math.constant(floatType, 5.0);
  Value eight = math.constant(floatType, 8.0);

  // For |s| <= 1: w(s) = (a+2)|s|³ - (a+3)|s|² + 1
  Value aPlusTwo = math.add(aVal, two);
  Value aPlusThree = math.add(aVal, three);
  Value term1 = math.mul(aPlusTwo, s3);
  Value term2 = math.mul(aPlusThree, s2);
  Value w1 = math.add(math.sub(term1, term2), one);

  // For 1 < |s| < 2: w(s) = a|s|³ - 5a|s|² + 8a|s| - 4a
  Value fiveA = math.mul(five, aVal);
  Value eightA = math.mul(eight, aVal);
  Value fourA = math.mul(four, aVal);
  Value t1 = math.mul(aVal, s3);
  Value t2 = math.mul(fiveA, s2);
  Value t3 = math.mul(eightA, abs_s);
  Value w2 = math.sub(math.add(math.sub(t1, t2), t3), fourA);

  // Select based on |s|.
  Value isLessOne = math.sle(abs_s, one);
  Value isLessTwo = math.sle(abs_s, two);
  Value zero = math.constant(floatType, 0.0);
  Value result = math.select(isLessTwo, w2, zero);
  return math.select(isLessOne, w1, result);
}

//===----------------------------------------------------------------------===//
// Optimized 2D BiLinear GridSample with Precomputed Sampling Plan
//===----------------------------------------------------------------------===//

// Compute sampling plan for bilinear interpolation for a single batch.
// Creates 3 HxW arrays: indices (HxWx4), weights (HxWx4), and mask (HxW with 4
// bits).
static void computeBilinearSamplingPlan(const KrnlBuilder &createKrnl,
    MathBuilder &math, Location loc, Value grid, Value H, Value W, Value h_out,
    Value w_out, Value n, int64_t alignCorners, StringRef paddingMode,
    Type elementType, Type indexType, Value indicesAlloc, Value weightsAlloc,
    Value maskAlloc) {

  // Load grid coordinates.
  Value gridX = createKrnl.load(grid, {n, h_out, w_out, math.constantIndex(0)});
  Value gridY = createKrnl.load(grid, {n, h_out, w_out, math.constantIndex(1)});

  // Cast to element type.
  Value gridXCast = math.cast(elementType, gridX);
  Value gridYCast = math.cast(elementType, gridY);

  // Transform coordinates.
  Value x = transformCoordinate(math, loc, gridXCast, W, alignCorners);
  Value y = transformCoordinate(math, loc, gridYCast, H, alignCorners);

  // Compute floor coordinates.
  Value one = math.constant(elementType, 1.0);
  Value x0 = math.floor(x);
  Value x1 = math.add(x0, one);
  Value y0 = math.floor(y);
  Value y1 = math.add(y0, one);

  // Compute interpolation weights.
  Value wx = math.sub(x, x0);
  Value wy = math.sub(y, y0);
  Value wx1 = math.sub(one, wx);
  Value wy1 = math.sub(one, wy);

  // Compute 4 corner weights: w11, w12, w21, w22.
  Value w11 = math.mul(wy1, wx1); // (1-wy) * (1-wx) for corner (y0, x0)
  Value w12 = math.mul(wy1, wx);  // (1-wy) * wx for corner (y0, x1)
  Value w21 = math.mul(wy, wx1);  // wy * (1-wx) for corner (y1, x0)
  Value w22 = math.mul(wy, wx);   // wy * wx for corner (y1, x1)

  // Store weights in HxWx4 array.
  createKrnl.store(w11, weightsAlloc, {h_out, w_out, math.constantIndex(0)});
  createKrnl.store(w12, weightsAlloc, {h_out, w_out, math.constantIndex(1)});
  createKrnl.store(w21, weightsAlloc, {h_out, w_out, math.constantIndex(2)});
  createKrnl.store(w22, weightsAlloc, {h_out, w_out, math.constantIndex(3)});

  // Handle coordinates based on padding mode.
  if (paddingMode == "border") {
    // Clamp coordinates to [0, size-1].
    Value zeroFloat = math.constant(elementType, 0.0);
    Value hFloat = math.cast(elementType, H);
    Value wFloat = math.cast(elementType, W);
    Value hMax = math.sub(hFloat, one);
    Value wMax = math.sub(wFloat, one);

    x0 = math.min(math.max(x0, zeroFloat), wMax);
    x1 = math.min(math.max(x1, zeroFloat), wMax);
    y0 = math.min(math.max(y0, zeroFloat), hMax);
    y1 = math.min(math.max(y1, zeroFloat), hMax);
  }

  // Convert to indices.
  Value x0_idx = math.castToIndex(x0);
  Value x1_idx = math.castToIndex(x1);
  Value y0_idx = math.castToIndex(y0);
  Value y1_idx = math.castToIndex(y1);

  // Store indices in HxWx4 array.
  createKrnl.store(x0_idx, indicesAlloc, {h_out, w_out, math.constantIndex(0)});
  createKrnl.store(x1_idx, indicesAlloc, {h_out, w_out, math.constantIndex(1)});
  createKrnl.store(y0_idx, indicesAlloc, {h_out, w_out, math.constantIndex(2)});
  createKrnl.store(y1_idx, indicesAlloc, {h_out, w_out, math.constantIndex(3)});

  // Compute mask with 4 bits for the 4 corners (only for zeros padding).
  if (paddingMode == "zeros") {
    Type i8Type = IntegerType::get(math.getBuilder().getContext(), 8);

    // Check bounds for each corner and set corresponding bit.
    Value inBounds00 =
        math.andi(isInBounds(math, loc, x0, W), isInBounds(math, loc, y0, H));
    Value inBounds01 =
        math.andi(isInBounds(math, loc, x1, W), isInBounds(math, loc, y0, H));
    Value inBounds10 =
        math.andi(isInBounds(math, loc, x0, W), isInBounds(math, loc, y1, H));
    Value inBounds11 =
        math.andi(isInBounds(math, loc, x1, W), isInBounds(math, loc, y1, H));

    // Build mask: bit 0 for (y0,x0), bit 1 for (y0,x1), bit 2 for (y1,x0), bit
    // 3 for (y1,x1).
    Value bit0 = math.constant(i8Type, 1);
    Value bit1 = math.constant(i8Type, 2);
    Value bit2 = math.constant(i8Type, 4);
    Value bit3 = math.constant(i8Type, 8);
    Value zero_i8 = math.constant(i8Type, 0);

    Value mask0 = math.select(inBounds00, bit0, zero_i8);
    Value mask1 = math.select(inBounds01, bit1, zero_i8);
    Value mask2 = math.select(inBounds10, bit2, zero_i8);
    Value mask3 = math.select(inBounds11, bit3, zero_i8);

    Value mask = math.ori(math.ori(mask0, mask1), math.ori(mask2, mask3));

    // Store mask in HxW array.
    createKrnl.store(mask, maskAlloc, {h_out, w_out});
  }
  // For border mode: no mask needed, coordinates are clamped.
}

// Optimized bilinear interpolation using precomputed sampling plan.
static LogicalResult lowerGridSample2DBilinearOptimized(ONNXGridSampleOp op,
    ONNXGridSampleOpAdaptor adaptor, ConversionPatternRewriter &rewriter,
    Location loc, Value alloc, ONNXGridSampleOpShapeHelper &shapeHelper,
    bool enableParallel, bool enableCollapse) {

  Value input = adaptor.getX();
  Value grid = adaptor.getGrid();
  int64_t alignCorners = op.getAlignCorners();
  StringRef paddingMode = op.getPaddingMode();

  MultiDialectBuilder<KrnlBuilder, IndexExprBuilderForKrnl, MathBuilder,
      MemRefBuilder>
      create(rewriter, loc);

  // Get dimensions.
  MemRefType inputType = mlir::cast<MemRefType>(input.getType());
  Type elementType = inputType.getElementType();

  // Input shape: [N, C, H, W].
  DimsExpr inputDims;
  create.krnlIE.getShapeAsDims(input, inputDims);
  IndexExpr N = inputDims[0];
  IndexExpr H = inputDims[2];
  IndexExpr W = inputDims[3];
  Value H_val = H.getValue();
  Value W_val = W.getValue();

  // Output shape: [N, C, H_out, W_out].
  DimsExpr outputDims = shapeHelper.getOutputDims();
  IndexExpr H_out = outputDims[2];
  IndexExpr W_out = outputDims[3];

  // Allocate sampling plan arrays (reused for each batch):
  // 1. Indices: HxWx4 (x0, x1, y0, y1).
  // 2. Weights: HxWx4 (w11, w12, w21, w22).
  // 3. Mask: HxW (4 bits for 4 corners) - only for "zeros" padding mode.
  Type indexType = rewriter.getIndexType();
  DimsExpr indicesWeightsDims = {H_out, W_out, LitIE(4)};
  MemRefType indicesType = create.mem.getType(indicesWeightsDims, indexType);
  MemRefType weightsType = create.mem.getType(indicesWeightsDims, elementType);
  Value indicesAlloc = create.mem.alignedAlloc(indicesType, indicesWeightsDims);
  Value weightsAlloc = create.mem.alignedAlloc(weightsType, indicesWeightsDims);

  // Only allocate mask for "zeros" padding mode.
  Value maskAlloc;
  if (paddingMode == "zeros") {
    Type i8Type = IntegerType::get(rewriter.getContext(), 8);
    DimsExpr maskDims = {H_out, W_out};
    MemRefType maskType = create.mem.getType(maskDims, i8Type);
    maskAlloc = create.mem.alignedAlloc(maskType, maskDims);
  }

  // Outer loop over batches (N).
  ValueRange nLoopDef = create.krnl.defineLoops(1);
  SmallVector<IndexExpr, 1> nLbs = {LitIE(0)};
  SmallVector<IndexExpr, 1> nUbs = {N};

  create.krnl.iterateIE(nLoopDef, nLoopDef, nLbs, nUbs,
      [&](const KrnlBuilder &createKrnl, ValueRange nLoopInd) {
        MultiDialectBuilder<KrnlBuilder, IndexExprBuilderForKrnl, MathBuilder>
            create(createKrnl);
        IndexExprScope outerScope(createKrnl);
        Value n = nLoopInd[0];

        // Phase 1: Compute sampling plan for this batch.
        // Loop over H_out, W_out to precompute sampling plan.
        int64_t planRank = 2;
        ValueRange planLoopDef = create.krnl.defineLoops(planRank);
        SmallVector<IndexExpr, 2> planLbs(planRank, LitIE(0));
        SmallVector<IndexExpr, 2> planUbs = {SymIE(H_out), SymIE(W_out)};

        create.krnl.iterateIE(planLoopDef, planLoopDef, planLbs, planUbs,
            [&](const KrnlBuilder &createKrnl, ValueRange loopInd) {
              MultiDialectBuilder<KrnlBuilder, MathBuilder> create(createKrnl);
              Value h_out = loopInd[0];
              Value w_out = loopInd[1];

              computeBilinearSamplingPlan(createKrnl, create.math, loc, grid,
                  H_val, W_val, h_out, w_out, n, alignCorners, paddingMode,
                  elementType, indexType, indicesAlloc, weightsAlloc,
                  maskAlloc);
            });

        // Phase 2: Apply sampling plan to compute output for all channels.
        // Loop over C, H_out, W_out.
        int64_t applyRank = 3;
        ValueRange applyLoopDef = create.krnl.defineLoops(applyRank);
        SmallVector<IndexExpr, 3> applyLbs(applyRank, LitIE(0));
        SmallVector<IndexExpr, 3> applyUbs = {
            SymIE(outputDims[1]), SymIE(H_out), SymIE(W_out)};

        // out[n, c, h, w] is written once per iteration, which reads only the
        // input and this batch's sampling plan (phase 1 is done), so the nest
        // is order-independent and the collapse claim can be all of it: with
        // few channels, C x H_out (x W_out) still makes a wide region.
        //
        // bodyCost: eight plan loads (four indices, four weights), four pixel
        // gathers with their address adds, a weighted sum and a store; zeros
        // padding adds a mask load and a test and a select per tap. The region
        // is entered once per batch, by the N loop around this nest, which the
        // plan does not see; with its work declared, each entry must repay its
        // own fork cost.
        bool hasMask = paddingMode == "zeros";
        WorkMix applyWork = WorkMix().addScalar({{GenericOps::FmaGop, 4},
            {GenericOps::ScalarOnlyGop, 4}, {GenericOps::MemGop, 13}});
        if (hasMask)
          applyWork.addScalar({{GenericOps::LogicalGop, 4},
              {GenericOps::SelectGop, 4}, {GenericOps::MemGop, 1}});
        KrnlParallelPlan plan(applyLoopDef, enableCollapse,
            /*parFirstInclusiveDim=*/0, /*parLastExclusiveDim=*/3,
            /*collapseLastExclusiveDim=*/3,
            {.minTripCount = 4, .bodyCost = applyWork});
        if (enableParallel) {
          plan.tryCreateParallel(create.krnl, op, "gridsample 2d bilinear opt",
              applyLbs, applyUbs);
        }

        Value zero = create.math.constant(elementType, 0.0);

        create.krnl.iterateIE(applyLoopDef, plan.optimizedLoopDef(), applyLbs,
            applyUbs, [&](const KrnlBuilder &createKrnl, ValueRange loopInd) {
              MultiDialectBuilder<KrnlBuilder, MathBuilder> create(createKrnl);
              IndexExprScope outputSpacialScope(createKrnl);

              Value c = loopInd[0];
              Value h_out = loopInd[1];
              Value w_out = loopInd[2];

              // Load precomputed indices.
              Value x0_idx = createKrnl.load(
                  indicesAlloc, {h_out, w_out, create.math.constantIndex(0)});
              Value x1_idx = createKrnl.load(
                  indicesAlloc, {h_out, w_out, create.math.constantIndex(1)});
              Value y0_idx = createKrnl.load(
                  indicesAlloc, {h_out, w_out, create.math.constantIndex(2)});
              Value y1_idx = createKrnl.load(
                  indicesAlloc, {h_out, w_out, create.math.constantIndex(3)});

              // Load precomputed weights.
              Value w11 = createKrnl.load(
                  weightsAlloc, {h_out, w_out, create.math.constantIndex(0)});
              Value w12 = createKrnl.load(
                  weightsAlloc, {h_out, w_out, create.math.constantIndex(1)});
              Value w21 = createKrnl.load(
                  weightsAlloc, {h_out, w_out, create.math.constantIndex(2)});
              Value w22 = createKrnl.load(
                  weightsAlloc, {h_out, w_out, create.math.constantIndex(3)});

              // Load 4 corner values.
              Value v00 = createKrnl.load(input, {n, c, y0_idx, x0_idx});
              Value v01 = createKrnl.load(input, {n, c, y0_idx, x1_idx});
              Value v10 = createKrnl.load(input, {n, c, y1_idx, x0_idx});
              Value v11 = createKrnl.load(input, {n, c, y1_idx, x1_idx});

              // Apply mask only for zeros padding mode.
              if (paddingMode == "zeros") {
                // Load precomputed mask.
                Value mask = createKrnl.load(maskAlloc, {h_out, w_out});

                // Apply mask bits to zero out out-of-bounds values.
                Type i8Type = mask.getType();
                Value bit0 = create.math.constant(i8Type, 1);
                Value bit1 = create.math.constant(i8Type, 2);
                Value bit2 = create.math.constant(i8Type, 4);
                Value bit3 = create.math.constant(i8Type, 8);

                Value mask0 = create.math.andi(mask, bit0);
                Value mask1 = create.math.andi(mask, bit1);
                Value mask2 = create.math.andi(mask, bit2);
                Value mask3 = create.math.andi(mask, bit3);

                Value zero_i8 = create.math.constant(i8Type, 0);
                Value cond00 = create.math.eq(mask0, zero_i8);
                Value cond01 = create.math.eq(mask1, zero_i8);
                Value cond10 = create.math.eq(mask2, zero_i8);
                Value cond11 = create.math.eq(mask3, zero_i8);

                v00 = create.math.select(cond00, zero, v00);
                v01 = create.math.select(cond01, zero, v01);
                v10 = create.math.select(cond10, zero, v10);
                v11 = create.math.select(cond11, zero, v11);
              }
              // For border mode, no masking needed - all values are in bounds.

              // Compute bilinear interpolation.
              Value t0 = create.math.mul(w11, v00);
              Value t1 = create.math.mul(w12, v01);
              Value t2 = create.math.mul(w21, v10);
              Value t3 = create.math.mul(w22, v11);

              Value result = create.math.add(
                  create.math.add(t0, t1), create.math.add(t2, t3));

              // Store result.
              createKrnl.store(result, alloc, {n, c, h_out, w_out});
            });
      });

  return success();
}

// Work of one output element of a direct (unplanned) GridSample, for the
// parallel bodyCost: `rank` grid coordinates loaded and unnormalized (two
// fmas each) and converted to indices (rounded for nearest, floored with their
// two fractions otherwise), then `numTaps` taps, each bounds-checked in every
// dimension (two compares and a select) with ~1 scalar op of address
// arithmetic per dimension and a gather, `weightFmas` fmas for the weights,
// one fma per tap for the blend, and a store.
static WorkMix gridSampleElementWork(
    int64_t rank, int64_t numTaps, int64_t weightFmas) {
  bool nearest = numTaps == 1;
  GenOpMix mix;
  mix[GenericOps::FmaGop] = 2 * rank + weightFmas + (nearest ? 0 : numTaps);
  mix[GenericOps::ConversionGop] = rank;
  if (nearest) {
    mix[GenericOps::roundEvenGop] = rank;
  } else {
    mix[GenericOps::FloorGop] = rank;
    mix[GenericOps::ArithmeticGop] = 2 * rank;
  }
  mix[GenericOps::CompareGop] = 2 * rank * numTaps;
  mix[GenericOps::SelectGop] = numTaps;
  mix[GenericOps::ScalarOnlyGop] = rank * numTaps;
  mix[GenericOps::MemGop] = rank + numTaps + 1;
  return WorkMix().addScalar(mix);
}

//===----------------------------------------------------------------------===//
// 2D GridSample Lowering
//===----------------------------------------------------------------------===//

static LogicalResult lowerGridSample2D(ONNXGridSampleOp op,
    ONNXGridSampleOpAdaptor adaptor, ConversionPatternRewriter &rewriter,
    Location loc, Value alloc, ONNXGridSampleOpShapeHelper &shapeHelper,
    bool enableParallel, bool enableCollapse) {

  Value input = adaptor.getX();
  Value grid = adaptor.getGrid();
  StringRef mode = op.getMode();
  int64_t alignCorners = op.getAlignCorners();
  StringRef paddingMode = op.getPaddingMode();

  MultiDialectBuilder<KrnlBuilder, IndexExprBuilderForKrnl, MathBuilder,
      MemRefBuilder>
      create(rewriter, loc);

  // Get dimensions.
  MemRefType inputType = mlir::cast<MemRefType>(input.getType());
  Type elementType = inputType.getElementType();

  // Input shape: [N, C, H, W]
  DimsExpr inputDims;
  create.krnlIE.getShapeAsDims(input, inputDims);
  Value H = inputDims[2].getValue();
  Value W = inputDims[3].getValue();

  // Output shape: [N, C, H_out, W_out]
  int64_t outputRank = 4;
  ValueRange loopDef = create.krnl.defineLoops(outputRank);
  SmallVector<IndexExpr, 4> lbs(outputRank, LitIE(0));
  DimsExpr ubs = shapeHelper.getOutputDims();

  // Parallelize outer loops (N, C, H_out). Each iteration writes its own
  // output element and reads only the input and the grid, so the nest is
  // order-independent and any run of these levels may be collapsed: with a
  // small batch and few channels, N x C x H_out still makes a wide region.
  //
  // bodyCost: one output element, by mode: nearest is one tap, bilinear four
  // taps, cubic sixteen taps and eight cubic weights of three fmas each.
  int64_t numTaps = mode == "nearest" ? 1 : (mode == "cubic" ? 16 : 4);
  int64_t weightFmas = mode == "cubic" ? 24 : 0;
  KrnlParallelPlan plan(loopDef, enableCollapse, /*parFirstInclusiveDim=*/0,
      /*parLastExclusiveDim=*/3, /*collapseLastExclusiveDim=*/3,
      {.minTripCount = 4,
          .bodyCost = gridSampleElementWork(/*rank=*/2, numTaps, weightFmas)});
  if (enableParallel) {
    plan.tryCreateParallel(create.krnl, op, "gridsample 2d", lbs, ubs);
  }

  // Constants.
  Value zero = create.math.constant(elementType, 0.0);
  Value one = create.math.constant(elementType, 1.0);

  create.krnl.iterateIE(loopDef, plan.optimizedLoopDef(), lbs, ubs,
      [&](const KrnlBuilder &createKrnl, ValueRange loopInd) {
        MultiDialectBuilder<KrnlBuilder, MathBuilder> create(createKrnl);

        Value n = loopInd[0];
        Value c = loopInd[1];
        Value h_out = loopInd[2];
        Value w_out = loopInd[3];

        // Load grid coordinates: grid[n, h_out, w_out, :].
        Value gridX = createKrnl.load(
            grid, {n, h_out, w_out, create.math.constantIndex(0)});
        Value gridY = createKrnl.load(
            grid, {n, h_out, w_out, create.math.constantIndex(1)});

        // Cast grid coordinates to input element type if needed.
        Value gridXCast = create.math.cast(elementType, gridX);
        Value gridYCast = create.math.cast(elementType, gridY);

        // Transform coordinates from [-1,1] to input space.
        Value x =
            transformCoordinate(create.math, loc, gridXCast, W, alignCorners);
        Value y =
            transformCoordinate(create.math, loc, gridYCast, H, alignCorners);

        Value result;

        if (mode == "nearest") {
          // Nearest neighbor interpolation; use KrnlBuilder's roundEven which
          // handles macOS compatibility.
          Value x_nearest = createKrnl.roundEven(x);
          Value y_nearest = createKrnl.roundEven(y);
          result = loadWithPadding(createKrnl, create.math, loc, input, {n, c},
              y_nearest, x_nearest, H, W, paddingMode, zero);

        } else if (mode == "linear" || mode == "bilinear") {
          // Bilinear interpolation.
          Value x0 = create.math.floor(x);
          Value x1 = create.math.add(x0, one);
          Value y0 = create.math.floor(y);
          Value y1 = create.math.add(y0, one);

          // Compute weights.
          Value wx = create.math.sub(x, x0);
          Value wy = create.math.sub(y, y0);
          Value wx1 = create.math.sub(one, wx);
          Value wy1 = create.math.sub(one, wy);

          // Load 4 corner values with padding.
          Value v00 = loadWithPadding(createKrnl, create.math, loc, input,
              {n, c}, y0, x0, H, W, paddingMode, zero);
          Value v01 = loadWithPadding(createKrnl, create.math, loc, input,
              {n, c}, y0, x1, H, W, paddingMode, zero);
          Value v10 = loadWithPadding(createKrnl, create.math, loc, input,
              {n, c}, y1, x0, H, W, paddingMode, zero);
          Value v11 = loadWithPadding(createKrnl, create.math, loc, input,
              {n, c}, y1, x1, H, W, paddingMode, zero);

          // Bilinear formula.
          Value t0 = create.math.mul(create.math.mul(wy1, wx1), v00);
          Value t1 = create.math.mul(create.math.mul(wy1, wx), v01);
          Value t2 = create.math.mul(create.math.mul(wy, wx1), v10);
          Value t3 = create.math.mul(create.math.mul(wy, wx), v11);

          result =
              create.math.add(create.math.add(t0, t1), create.math.add(t2, t3));

        } else if (mode == "cubic") {
          // Bicubic interpolation using Robert G. Keys method.
          Value x1 = create.math.floor(x);
          Value y1 = create.math.floor(y);

          // Get 16 neighboring points (4x4 grid).
          Value x0 = create.math.sub(x1, one);
          Value x2 = create.math.add(x1, one);
          Value x3 = create.math.add(x2, one);
          Value y0 = create.math.sub(y1, one);
          Value y2 = create.math.add(y1, one);
          Value y3 = create.math.add(y2, one);

          // Compute cubic weights.
          Value dx = create.math.sub(x, x1);
          Value dy = create.math.sub(y, y1);

          double a = -0.75; // cubic_coeff_a
          Value wx0 =
              computeCubicWeight(create.math, loc, create.math.add(dx, one), a);
          Value wx1 = computeCubicWeight(create.math, loc, dx, a);
          Value wx2 =
              computeCubicWeight(create.math, loc, create.math.sub(one, dx), a);
          Value wx3 = computeCubicWeight(create.math, loc,
              create.math.sub(create.math.constant(elementType, 2.0), dx), a);

          Value wy0 =
              computeCubicWeight(create.math, loc, create.math.add(dy, one), a);
          Value wy1 = computeCubicWeight(create.math, loc, dy, a);
          Value wy2 =
              computeCubicWeight(create.math, loc, create.math.sub(one, dy), a);
          Value wy3 = computeCubicWeight(create.math, loc,
              create.math.sub(create.math.constant(elementType, 2.0), dy), a);

          // Compute bicubic interpolation.
          Value sum = zero;
          SmallVector<Value, 4> xCoords = {x0, x1, x2, x3};
          SmallVector<Value, 4> yCoords = {y0, y1, y2, y3};
          SmallVector<Value, 4> wxWeights = {wx0, wx1, wx2, wx3};
          SmallVector<Value, 4> wyWeights = {wy0, wy1, wy2, wy3};

          for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
              Value val = loadWithPadding(createKrnl, create.math, loc, input,
                  {n, c}, yCoords[i], xCoords[j], H, W, paddingMode, zero);
              Value weight = create.math.mul(wyWeights[i], wxWeights[j]);
              sum = create.math.add(sum, create.math.mul(weight, val));
            }
          }

          result = sum;
        } else {
          // This should not be reached due to checks in matchAndRewrite.
          result = zero;
        }

        // Store result.
        createKrnl.store(result, alloc, loopInd);
      });

  return success();
}

//===----------------------------------------------------------------------===//
// 3D GridSample Lowering
//===----------------------------------------------------------------------===//

static LogicalResult lowerGridSample3D(ONNXGridSampleOp op,
    ONNXGridSampleOpAdaptor adaptor, ConversionPatternRewriter &rewriter,
    Location loc, Value alloc, ONNXGridSampleOpShapeHelper &shapeHelper,
    bool enableParallel, bool enableCollapse) {

  Value input = adaptor.getX();
  Value grid = adaptor.getGrid();
  StringRef mode = op.getMode();
  int64_t alignCorners = op.getAlignCorners();
  StringRef paddingMode = op.getPaddingMode();

  MultiDialectBuilder<KrnlBuilder, IndexExprBuilderForKrnl, MathBuilder,
      MemRefBuilder>
      create(rewriter, loc);

  // Get dimensions.
  MemRefType inputType = mlir::cast<MemRefType>(input.getType());
  Type elementType = inputType.getElementType();

  // Input shape: [N, C, D, H, W].
  DimsExpr inputDims;
  create.krnlIE.getShapeAsDims(input, inputDims);
  Value D = inputDims[2].getValue();
  Value H = inputDims[3].getValue();
  Value W = inputDims[4].getValue();

  // Output shape: [N, C, D_out, H_out, W_out].
  int64_t outputRank = 5;
  ValueRange loopDef = create.krnl.defineLoops(outputRank);
  SmallVector<IndexExpr, 5> lbs(outputRank, LitIE(0));
  DimsExpr ubs = shapeHelper.getOutputDims();

  // Parallelize outer loops (N, C, D_out), as in the 2-D case.
  //
  // bodyCost: one output element, by mode: nearest is one tap, trilinear
  // eight taps.
  int64_t numTaps = mode == "nearest" ? 1 : 8;
  KrnlParallelPlan plan(loopDef, enableCollapse, /*parFirstInclusiveDim=*/0,
      /*parLastExclusiveDim=*/3, /*collapseLastExclusiveDim=*/3,
      {.minTripCount = 4,
          .bodyCost =
              gridSampleElementWork(/*rank=*/3, numTaps, /*weightFmas=*/0)});
  if (enableParallel) {
    plan.tryCreateParallel(create.krnl, op, "gridsample 3d", lbs, ubs);
  }

  // Constants.
  Value zero = create.math.constant(elementType, 0.0);
  Value one = create.math.constant(elementType, 1.0);

  create.krnl.iterateIE(loopDef, plan.optimizedLoopDef(), lbs, ubs,
      [&](const KrnlBuilder &createKrnl, ValueRange loopInd) {
        MultiDialectBuilder<KrnlBuilder, MathBuilder> create(createKrnl);

        Value n = loopInd[0];
        Value c = loopInd[1];
        Value d_out = loopInd[2];
        Value h_out = loopInd[3];
        Value w_out = loopInd[4];

        // Load grid coordinates: grid[n, d_out, h_out, w_out, :].
        Value gridX = createKrnl.load(
            grid, {n, d_out, h_out, w_out, create.math.constantIndex(0)});
        Value gridY = createKrnl.load(
            grid, {n, d_out, h_out, w_out, create.math.constantIndex(1)});
        Value gridZ = createKrnl.load(
            grid, {n, d_out, h_out, w_out, create.math.constantIndex(2)});

        // Cast grid coordinates to input element type if needed.
        Value gridXCast = create.math.cast(elementType, gridX);
        Value gridYCast = create.math.cast(elementType, gridY);
        Value gridZCast = create.math.cast(elementType, gridZ);

        // Transform coordinates from [-1,1] to input space.
        Value x =
            transformCoordinate(create.math, loc, gridXCast, W, alignCorners);
        Value y =
            transformCoordinate(create.math, loc, gridYCast, H, alignCorners);
        Value z =
            transformCoordinate(create.math, loc, gridZCast, D, alignCorners);

        Value result;

        if (mode == "nearest") {
          // Nearest neighbor interpolation.
          Value x_nearest = createKrnl.roundEven(x);
          Value y_nearest = createKrnl.roundEven(y);
          Value z_nearest = createKrnl.roundEven(z);

          result =
              loadWithPadding3D(createKrnl, create.math, loc, input, {n, c},
                  z_nearest, y_nearest, x_nearest, D, H, W, paddingMode, zero);

        } else if (mode == "linear" || mode == "trilinear") {
          // Trilinear interpolation (8 corner points).
          Value x0 = create.math.floor(x);
          Value x1 = create.math.add(x0, one);
          Value y0 = create.math.floor(y);
          Value y1 = create.math.add(y0, one);
          Value z0 = create.math.floor(z);
          Value z1 = create.math.add(z0, one);

          // Compute weights.
          Value wx = create.math.sub(x, x0);
          Value wy = create.math.sub(y, y0);
          Value wz = create.math.sub(z, z0);
          Value wx1 = create.math.sub(one, wx);
          Value wy1 = create.math.sub(one, wy);
          Value wz1 = create.math.sub(one, wz);

          // Load 8 corner values with padding.
          Value v000 = loadWithPadding3D(createKrnl, create.math, loc, input,
              {n, c}, z0, y0, x0, D, H, W, paddingMode, zero);
          Value v001 = loadWithPadding3D(createKrnl, create.math, loc, input,
              {n, c}, z0, y0, x1, D, H, W, paddingMode, zero);
          Value v010 = loadWithPadding3D(createKrnl, create.math, loc, input,
              {n, c}, z0, y1, x0, D, H, W, paddingMode, zero);
          Value v011 = loadWithPadding3D(createKrnl, create.math, loc, input,
              {n, c}, z0, y1, x1, D, H, W, paddingMode, zero);
          Value v100 = loadWithPadding3D(createKrnl, create.math, loc, input,
              {n, c}, z1, y0, x0, D, H, W, paddingMode, zero);
          Value v101 = loadWithPadding3D(createKrnl, create.math, loc, input,
              {n, c}, z1, y0, x1, D, H, W, paddingMode, zero);
          Value v110 = loadWithPadding3D(createKrnl, create.math, loc, input,
              {n, c}, z1, y1, x0, D, H, W, paddingMode, zero);
          Value v111 = loadWithPadding3D(createKrnl, create.math, loc, input,
              {n, c}, z1, y1, x1, D, H, W, paddingMode, zero);

          // Trilinear formula.
          Value t0 = create.math.mul(
              create.math.mul(create.math.mul(wz1, wy1), wx1), v000);
          Value t1 = create.math.mul(
              create.math.mul(create.math.mul(wz1, wy1), wx), v001);
          Value t2 = create.math.mul(
              create.math.mul(create.math.mul(wz1, wy), wx1), v010);
          Value t3 = create.math.mul(
              create.math.mul(create.math.mul(wz1, wy), wx), v011);
          Value t4 = create.math.mul(
              create.math.mul(create.math.mul(wz, wy1), wx1), v100);
          Value t5 = create.math.mul(
              create.math.mul(create.math.mul(wz, wy1), wx), v101);
          Value t6 = create.math.mul(
              create.math.mul(create.math.mul(wz, wy), wx1), v110);
          Value t7 = create.math.mul(
              create.math.mul(create.math.mul(wz, wy), wx), v111);

          result = create.math.add(
              create.math.add(create.math.add(t0, t1), create.math.add(t2, t3)),
              create.math.add(
                  create.math.add(t4, t5), create.math.add(t6, t7)));
        } else {
          // This should not be reached due to checks in matchAndRewrite.
          result = zero;
        }

        // Store result.
        createKrnl.store(result, alloc, loopInd);
      });

  return success();
}

//===----------------------------------------------------------------------===//
// Main GridSample Lowering Pattern
//===----------------------------------------------------------------------===//

struct ONNXGridSampleOpLowering : public OpConversionPattern<ONNXGridSampleOp> {
  ONNXGridSampleOpLowering(TypeConverter &typeConverter, MLIRContext *ctx,
      bool enableParallel, bool enableCollapse)
      : OpConversionPattern(typeConverter, ctx) {
    this->enableParallel =
        enableParallel &&
        OnnxToKrnlLoweringConfiguration::enableSpecificParallelOps.isEnabled(
            ONNXGridSampleOp::getOperationName());
    this->enableCollapse = enableCollapse;
  }

  bool enableParallel = false;
  bool enableCollapse = false;

  LogicalResult matchAndRewrite(ONNXGridSampleOp gridSampleOp,
      ONNXGridSampleOpAdaptor adaptor,
      ConversionPatternRewriter &rewriter) const final {

    Operation *op = gridSampleOp.getOperation();
    Location loc = ONNXLoc<ONNXGridSampleOp>(op);
    ValueRange operands = adaptor.getOperands();

    // Check padding mode - zeros and border supported.
    StringRef paddingMode = gridSampleOp.getPaddingMode();
    if (paddingMode != "zeros" && paddingMode != "border") {
      return emitError(
          loc, "Only zeros and border padding modes are currently supported");
    }

    // Check interpolation mode.
    StringRef mode = gridSampleOp.getMode();
    if (mode != "nearest" && mode != "linear" && mode != "bilinear" &&
        mode != "cubic" && mode != "trilinear") {
      return emitError(loc, "Unsupported interpolation mode: ") << mode;
    }

    MultiDialectBuilder<KrnlBuilder, IndexExprBuilderForKrnl, MemRefBuilder>
        create(rewriter, loc);

    // Get shape using existing shape helper.
    ONNXGridSampleOpShapeHelper shapeHelper(op, operands, &create.krnlIE);
    shapeHelper.computeShapeAndAssertOnFailure();

    // Convert output type to MemRefType.
    Type convertedType = typeConverter->convertType(*op->result_type_begin());
    assert(convertedType && mlir::isa<MemRefType>(convertedType) &&
           "Failed to convert type to MemRefType");
    MemRefType outputMemRefType = mlir::cast<MemRefType>(convertedType);

    // Allocate output.
    Value alloc =
        create.mem.alignedAlloc(outputMemRefType, shapeHelper.getOutputDims());

    // Get input rank to determine 2D vs 3D.
    Value input = adaptor.getX();
    int64_t inputRank = mlir::cast<MemRefType>(input.getType()).getRank();

    // Check mode compatibility with dimensionality.
    if (inputRank == 4) {
      // 2D: supports nearest, linear/bilinear, cubic.
      if (mode == "trilinear") {
        return emitError(
            loc, "trilinear mode is only supported for 3D (5D input)");
      }
    } else if (inputRank == 5) {
      // 3D: supports nearest, linear/trilinear.
      if (mode == "cubic") {
        return emitError(loc, "cubic mode is not supported for 3D (5D input)");
      }
    }

    // Dispatch to 2D or 3D implementation.
    LogicalResult result = success();
    if (inputRank == 4) {
      // Use optimized bilinear path for 2D bilinear interpolation.
      if (ENABLE_GRIDSAMPLE_BILINEAR_OPT &&
          (mode == "linear" || mode == "bilinear")) {
        result = lowerGridSample2DBilinearOptimized(gridSampleOp, adaptor,
            rewriter, loc, alloc, shapeHelper, enableParallel, enableCollapse);
      } else {
        result = lowerGridSample2D(gridSampleOp, adaptor, rewriter, loc, alloc,
            shapeHelper, enableParallel, enableCollapse);
      }
    } else if (inputRank == 5) {
      result = lowerGridSample3D(gridSampleOp, adaptor, rewriter, loc, alloc,
          shapeHelper, enableParallel, enableCollapse);
    } else {
      return emitError(
          loc, "GridSample only supports 2D (4D input) and 3D (5D input)");
    }

    if (failed(result))
      return failure();

    rewriter.replaceOp(op, alloc);
    onnxToKrnlSimdReport(op);
    return success();
  }
};

void populateLoweringONNXGridSampleOpPattern(RewritePatternSet &patterns,
    TypeConverter &typeConverter, MLIRContext *ctx, bool enableParallel,
    bool enableCollapse) {
  patterns.insert<ONNXGridSampleOpLowering>(
      typeConverter, ctx, enableParallel, enableCollapse);
}

} // namespace onnx_mlir
