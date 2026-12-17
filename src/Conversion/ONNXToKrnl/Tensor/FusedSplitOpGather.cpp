/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===------------ FusedSplitOpGather.cpp - Lower simd-split-op-gather ----===//
//
// Copyright 2026 The IBM Research Authors.
//
// =============================================================================
//
// Lowers onnx.Fused(kind="simd-split-op-gather") directly to one or two
// simdIterateIE calls that read/write disjoint offset ranges of the same
// buffers -- instead of materializing the two Slice outputs and the Concat
// output as three separate allocations, which is what happens when this
// kind has no dedicated lowering and FusedOpInlineFallback inlines it back
// to plain Slice.cpp/Concat.cpp/elementwise codegen.
//
//===----------------------------------------------------------------------===//

#include "src/Conversion/ONNXToKrnl/ONNXToKrnlCommon.hpp"
#include "src/Dialect/ONNX/Transforms/ONNXFusionOpHelper.hpp"

// emitScalarOpForElementwiseOp/getGenOpMixForElementwiseOp (declared here,
// defined in Elementwise.cpp) dispatch by runtime Operation* over the same
// canonical op-type list SplitOpGatherFusionHelper's allow-list check pulls
// in (see ONNXFusionOpHelper.cpp) -- keeps detection and lowering
// permanently in sync: adding an op to Elementwise.hpp's list makes it both
// matchable and lowerable with no second list to touch. A null Operation*
// means there is no per-half op at all (a plain copy/gather half); both
// functions handle that case directly.
#include "src/Conversion/ONNXToKrnl/Math/Elementwise.hpp"

using namespace mlir;

namespace onnx_mlir {

struct ONNXFusedSplitOpGatherLowering
    : public FusedOpKindLowering<SplitOpGatherFusionHelper> {
  using Base = FusedOpKindLowering<SplitOpGatherFusionHelper>;
  bool enableSIMD;
  bool enableParallel;
  bool enableCollapse;

  ONNXFusedSplitOpGatherLowering(TypeConverter &tc, MLIRContext *ctx,
      bool enableSIMD, bool enableParallel, bool enableCollapse)
      : Base(tc, ctx), enableSIMD(enableSIMD), enableParallel(enableParallel),
        enableCollapse(enableCollapse) {}

  FailureOr<SmallVector<Value>> lowerVerified(ONNXFusedOp fusedOp,
      OpAdaptor adaptor, ConversionPatternRewriter &rewriter,
      SplitOpGatherFusionHelper &fusion) const override {
    Location loc = fusedOp.getLoc();
    MultiDialectBuilder<KrnlBuilder, IndexExprBuilderForKrnl, MemRefBuilder>
        create(rewriter, loc);
    IndexExprScope scope(create.krnl);

    // ---- Reconstruct the fixed op order & locate external operands. ------
    // See ONNXFusionOpHelper.hpp's "Chain-op order convention": ops is
    // always [sliceLow, opLow?, sliceHigh, opHigh?, concatOp]; the accessors
    // below encode that same layout (the Concat itself isn't needed here).
    ONNXSliceOp sliceLowOp = fusion.getSliceLowOp();
    Operation *opLowNode = fusion.getOpLowNode();
    ONNXSliceOp sliceHighOp = fusion.getSliceHighOp();
    Operation *opHighNode = fusion.getOpHighNode();

    // adaptor.getInputs()[0] is always the shared source tensor: sliceLowOp
    // is always ops[0], and its `data` operand is the first external value
    // FusionOpKindHelper::computeInputsAndInsertionPoint()'s collectExternals
    // walk ever encounters. Each per-half op's external operand (if binary),
    // when present, follows in ops order -- low's before high's.
    Value dataMemref = adaptor.getInputs()[0];
    size_t inputIdx = 1;
    Value externalLowMemref, externalHighMemref;
    bool lowHalfIsFirstOperand = true, highHalfIsFirstOperand = true;
    if (opLowNode && opLowNode->getNumOperands() == 2) {
      externalLowMemref = adaptor.getInputs()[inputIdx++];
      lowHalfIsFirstOperand =
          (opLowNode->getOperand(0) == sliceLowOp.getResult());
    }
    if (opHighNode && opHighNode->getNumOperands() == 2) {
      externalHighMemref = adaptor.getInputs()[inputIdx++];
      highHalfIsFirstOperand =
          (opHighNode->getOperand(0) == sliceHighOp.getResult());
    }

    // ---- Shapes. -----------------------------------------------------------
    MemRefType dataMemRefType = cast<MemRefType>(dataMemref.getType());
    int64_t rank = dataMemRefType.getRank();
    int64_t axis = fusion.axis;
    Type elemType = dataMemRefType.getElementType();
    int64_t D = dataMemRefType.getShape()[axis];
    // Should always be static: Part 1 unconditionally requires this at
    // detection time. Defensive re-check; falls through to
    // FusedOpInlineFallback via pattern competition if it somehow isn't.
    if (D == ShapedType::kDynamic)
      return failure();
    int64_t lenLow = fusion.splitPoint;
    int64_t lenHigh = D - fusion.splitPoint;

    // ---- Allocate the output. -----------------------------------------------
    // Output shares every dim with `data`, including the axis dim's total
    // size -- only its internal partitioning changes.
    Type outputTensorType = fusedOp.getOutputs()[0].getType();
    Type convertedType = typeConverter->convertType(outputTensorType);
    MemRefType outputMemRefType = cast<MemRefType>(convertedType);
    DimsExpr outputDims;
    for (int64_t d = 0; d < rank; ++d)
      outputDims.emplace_back(create.krnlIE.getShapeAsDim(dataMemref, d));
    int64_t alignment =
        KrnlTypeConverter::getDefaultAllocAlignment(outputTensorType);
    Value outputMemref =
        create.mem.alignedAlloc(outputMemRefType, outputDims, alignment);

    // ---- Emit one half's (low or high) simdIterateIE call, given the outer
    // (non-axis) loop induction variables (empty when rank==1). -------------
    auto emitCodeForHalf = [&](ValueRange outerInd, int64_t start, int64_t len,
                               int64_t outputOffset, Operation *opNode,
                               Value externalMemref, bool halfIsFirstOperand) {
      int64_t VL = 1;
      bool fullySimd = false;
      if (enableSIMD) {
        MemRefType halfMemRefType = MemRefType::get({len}, elemType);
        GenOpMix mix = getGenOpMixForElementwiseOp(elemType, opNode);
        // The two halves write into the SAME output buffer at fixed,
        // adjacent offsets (outputOffsetForSplitLow/High) -- unlike ordinary
        // elementwise ops, which own their whole output and may safely
        // overcompute past the logical end (isOverComputeSafe), a wide SIMD
        // store here that overruns `len` would clobber the neighboring
        // half. canOverCompute must stay false regardless of the operands'
        // provenance.
        int64_t simdLoopStaticTripCount;
        bool simdOnly;
        VL = computeSuitableSimdUnrollFactor(halfMemRefType,
            /*collapsedInnermostLoops=*/1, mix, /*canOverCompute=*/false,
            simdLoopStaticTripCount, simdOnly);
        fullySimd = simdOnly;
      }

      DimsExpr dataAF, outAF;
      for (Value v : outerInd) {
        dataAF.emplace_back(DimIE(v));
        outAF.emplace_back(DimIE(v));
      }
      dataAF.emplace_back(LitIE(start));
      outAF.emplace_back(LitIE(outputOffset));

      SmallVector<Value, 2> inputs{dataMemref};
      SmallVector<DimsExpr, 2> inputAFs{dataAF};
      if (externalMemref) {
        // Already sized to exactly `len`; indexed from its own 0, not
        // offset by `start` (that offset is specific to the shared `data`
        // buffer, not to this already-half-sized external operand).
        DimsExpr extAF;
        for (Value v : outerInd)
          extAF.emplace_back(DimIE(v));
        extAF.emplace_back(LitIE(0));
        inputs.push_back(externalMemref);
        inputAFs.push_back(extAF);
      }

      KrnlBuilder::KrnlSimdIterateBodyFn bodyFn = [&](const KrnlBuilder &,
                                                      ArrayRef<Value> inputVals,
                                                      int64_t currVL) -> Value {
        SmallVector<Value, 2> scalarOperands;
        if (externalMemref)
          scalarOperands =
              halfIsFirstOperand
                  ? SmallVector<Value, 2>{inputVals[0], inputVals[1]}
                  : SmallVector<Value, 2>{inputVals[1], inputVals[0]};
        else
          scalarOperands = {inputVals[0]};
        // emitScalarOpFor uses this type as the RESULT type of the op it
        // builds (not just to type-dispatch), so it must reflect the
        // *current* invocation's mode -- SIMD (currVL > 1, e.g. the main
        // loop) or scalar (currVL == 1, e.g. simdIterateIE's own remainder
        // loop) -- not the outer, requested VL. Mirrors Elementwise.cpp's
        // own SIMD body construction of `currElementType` exactly.
        Type currElemType =
            currVL > 1 ? VectorType::get({currVL}, elemType) : elemType;
        return emitScalarOpForElementwiseOp(
            rewriter, loc, opNode, currElemType, scalarOperands);
      };

      create.krnl.simdIterateIE(LitIE(0), LitIE(len), VL, fullySimd,
          /*useParallel=*/false, inputs, inputAFs, {outputMemref}, {outAF},
          {bodyFn});
    };

    if (rank > 1) {
      ValueRange loopDef = create.krnl.defineLoops(rank - 1);
      SmallVector<IndexExpr, 4> lbs(rank - 1, LitIE(0));
      SmallVector<IndexExpr, 4> ubs;
      for (int64_t d = 0; d < rank - 1; ++d)
        ubs.emplace_back(create.krnlIE.getShapeAsDim(dataMemref, d));
      // Each outer iteration computes its own slice of the output (both
      // halves along the split axis) from `data` only, so any run of outer
      // levels may be collapsed. Fusing the top two levels lets a [B, H, S, D]
      // rotate-half spread B*H over the threads instead of sitting on B alone,
      // which is 1 at inference. The window stops at two levels, as at the
      // other collapse sites, so index recovery is a single divide.
      //
      // bodyCost: one outer iteration runs both halves' SIMD loops, D / 2
      // elements each: the half's op (none for a plain slice), a vector load
      // of `data` and a store.
      auto halfOps = [&](Operation *opNode) {
        GenOpMix mix;
        if (opNode)
          mix = getGenOpMixForElementwiseOp(elemType, opNode);
        mix[GenericOps::MemGop] += 2;
        return mix;
      };
      WorkMix bothHalves = WorkMix()
                               .addSimd(halfOps(opLowNode), elemType, D / 2)
                               .addSimd(halfOps(opHighNode), elemType, D / 2);
      int64_t parLevels = std::min(rank - 1, (int64_t)2);
      KrnlParallelPlan plan(loopDef, enableCollapse,
          /*parFirstInclusiveDim=*/0, /*parLastExclusiveDim=*/parLevels,
          /*collapseLastExclusiveDim=*/parLevels,
          {.minTripCount = 4, .bodyCost = bothHalves});
      if (enableParallel) {
        plan.tryCreateParallel(create.krnl, fusedOp.getOperation(),
            "simd-split-op-gather fused outer loop", lbs, ubs);
      }
      create.krnl.iterateIE(loopDef, plan.optimizedLoopDef(), lbs, ubs,
          [&](const KrnlBuilder &, ValueRange outerInd) {
            emitCodeForHalf(outerInd, /*start=*/0, lenLow,
                fusion.outputOffsetForSplitLow, opLowNode, externalLowMemref,
                lowHalfIsFirstOperand);
            emitCodeForHalf(outerInd, /*start=*/fusion.splitPoint, lenHigh,
                fusion.outputOffsetForSplitHigh, opHighNode, externalHighMemref,
                highHalfIsFirstOperand);
          });
    } else {
      emitCodeForHalf({}, /*start=*/0, lenLow, fusion.outputOffsetForSplitLow,
          opLowNode, externalLowMemref, lowHalfIsFirstOperand);
      emitCodeForHalf({}, /*start=*/fusion.splitPoint, lenHigh,
          fusion.outputOffsetForSplitHigh, opHighNode, externalHighMemref,
          highHalfIsFirstOperand);
    }

    return SmallVector<Value>{outputMemref};
  }
};

void populateLoweringONNXFusedSplitOpGatherOpPattern(
    RewritePatternSet &patterns, TypeConverter &typeConverter, MLIRContext *ctx,
    bool enableSIMD, bool enableParallel, bool enableCollapse) {
  patterns.insert<ONNXFusedSplitOpGatherLowering>(
      typeConverter, ctx, enableSIMD, enableParallel, enableCollapse);
}

} // namespace onnx_mlir
