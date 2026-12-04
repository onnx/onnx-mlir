/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===--- ZLowStickExpansion.cpp - ZLow Stick/Unstick Expansion Patterns ---===//
//
// Copyright 2024-2026 The IBM Research Authors.
//
// =============================================================================
//
// This pass implements optimizations for ZLow operations, by substituting calls
// to stick / unstick with explict code to perform the transformation, when
// applicable.
//
// This pass also boost the alignment of zlow.stick inputs to 4k when stick are
// sent to NNPA for march=M15.
//
//===----------------------------------------------------------------------===//

#include "llvm/Support/Debug.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "src/Accelerators/NNPA/Compiler/NNPACompilerOptions.hpp"
#include "src/Accelerators/NNPA/Conversion/ZHighToZLow/ProcessStickData.hpp"
#include "src/Accelerators/NNPA/Conversion/ZHighToZLow/ZHighToZLow.hpp"
#include "src/Accelerators/NNPA/Dialect/ZHigh/ZHighOps/ShapeHelper.hpp"
#include "src/Accelerators/NNPA/Dialect/ZLow/ZLowOps.hpp"
#include "src/Accelerators/NNPA/Pass/NNPAPasses.hpp"
#include "src/Accelerators/NNPA/Support/LayoutHelper.hpp"
#include "src/Accelerators/NNPA/Support/NNPALimit.hpp"
#include "src/Conversion/ONNXToKrnl/ONNXToKrnlCommon.hpp"
#include "src/Dialect/Krnl/DialectBuilder.hpp"
#include "src/Dialect/Krnl/KrnlHelper.hpp"
#include "src/Dialect/Mlir/DialectBuilder.hpp"

#include <map>

#define DEBUG_TYPE "zlow-stick-expansion"

// Prefetching is currently disabled due to issues with LLVM lowering.
// Change this once fixes to prefetch are in LLVM.
// TODO: see if it impacts performance significantly and investigate why
// it causes issues with lowering.

#define PREFETCH_CSU_DIST 0
#define PREFETCH_CSU 0

using namespace mlir;

// Ensure that alignment is a multiple of gAlignment.
static LogicalResult setAlignOfAlloc(memref::AllocOp allocOp) {
  auto alignmentAttr = allocOp.getAlignment();
  int64_t align = alignmentAttr ? alignmentAttr.value() : 1;
  if (align != 0 && align % gAlignment == 0) {
    LLVM_DEBUG(llvm::dbgs() << "  alloc is properly aligned\n");
    return failure();
  }
  align = align < 1 ? 1 : align; // Avoid negative number.
  align = ((align + gAlignment - 1) / gAlignment) * gAlignment;
  LLVM_DEBUG(llvm::dbgs() << "  alloc not aligned ->" << align << "\n");
  ::std::optional<uint64_t> attrValue(align);
  allocOp.setAlignment(attrValue);
  return success();
}

namespace onnx_mlir {
namespace zlow {

using MDBuilder = MultiDialectBuilder<IndexExprBuilderForKrnl, KrnlBuilder,
    MathBuilder, MemRefBuilder, VectorBuilder, AffineBuilder, SCFBuilder>;

// Resize the alignment of the allocate that is the output to Unstick Op, which
// is beneficial for unstick operations that executes on the NNPA accelerator of
// march = arch15.
class UnstickOutputAllocPattern : public OpRewritePattern<ZLowUnstickOp> {
public:
  UnstickOutputAllocPattern(MLIRContext *context)
      : OpRewritePattern<ZLowUnstickOp>(context, 1) {}

  using OpRewritePattern<ZLowUnstickOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(
      ZLowUnstickOp unstickOp, PatternRewriter &rewriter) const override {
    return resizeAllocOfUnstickOutput(unstickOp);
  }

  // Shared functions with other classes in this file.
  static LogicalResult resizeAllocOfUnstickOutput(ZLowUnstickOp unstickOp) {
    memref::AllocOp allocOfOutputOp =
        unstickOp.getOut().getDefiningOp<memref::AllocOp>();
    assert(allocOfOutputOp && "unstick output should always be allocated");
    return setAlignOfAlloc(allocOfOutputOp);
  }
};

/// Expand unstick operation to compiler generated code for suitable patterns,
/// aka all but the 1D and 2DS data layouts at this time.
class UnstickExpansionPattern : public OpRewritePattern<ZLowUnstickOp> {
public:
  UnstickExpansionPattern(MLIRContext *context, bool enableAllocNormalization,
      bool enableParallelism)
      : OpRewritePattern<ZLowUnstickOp>(context, 1),
        enableAllocNormalization(enableAllocNormalization),
        enableParallel(enableParallelism) {}
  bool enableAllocNormalization = true;
  bool enableParallel = true;

  using OpRewritePattern<ZLowUnstickOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(
      ZLowUnstickOp unstickOp, PatternRewriter &rewriter) const override {

    // Generic way to handle all formats listed below.
    // Did not add the HWCK as this is typically for constants and want to
    // preserve the high level constant propagation of constant values into the
    // Convolution filters.  NHWC is supported in ZLow because ONNX->KRNL added
    // an extra loop to go from NHWC to NCHW (default for ONNX).
    StringAttr layout = unstickOp.getLayoutAttr();
    if (zhigh::supportedLayoutForCompilerGeneratedStickUnstick(layout)) {
      return generateUnstickCodeNoBuffer(rewriter, unstickOp);
    }
    // Otherwise, we don't replace and keep the zdnn call. Normalize alloc if
    // necessary.
    if (enableAllocNormalization)
      return UnstickOutputAllocPattern::resizeAllocOfUnstickOutput(unstickOp);
    return failure();
  }

  // The only requirement for this code to generate the proper code is that E1
  // is been sticked by 64.
  LogicalResult generateUnstickCodeNoBuffer(
      PatternRewriter &rewriter, ZLowUnstickOp unstickOp) const {
    Operation *op = unstickOp.getOperation();
    Location loc = unstickOp.getLoc();
    MDBuilder create(rewriter, loc);
    IndexExprScope allocScope(create.krnl);

    // Compute output dims and rank.
    Value input = unstickOp.getX();
    Value alloc = unstickOp.getOut();
    DimsExpr outputDims;
    create.krnlIE.getShapeAsSymbols(alloc, outputDims);

    DimsExpr lbs(outputDims.size(), LitIE(0));
    DimsExpr ubs = outputDims;
    IterateOverStickInputData<KrnlBuilder>(/* Affine, fine to use Krnl.*/
        create.krnl, op, lbs, ubs, outputDims, unstickOp.getLayoutAttr(), input,
        alloc, /*unroll*/ 4, enableParallel, PREFETCH_CSU,
        [&](const KrnlBuilder &b, SmallVectorImpl<Value> &vecOfF32Vals,
            DimsExpr &loopIndices) {
          MultiDialectBuilder<VectorBuilder> create(b);
          // Save the vectors of vecOfF32Vals in consecutive values of alloc.
          int64_t size = vecOfF32Vals.size();
          for (int64_t i = 0; i < size; ++i) {
            Value val = vecOfF32Vals[i];
            IndexExpr offset = LitIE(4 * i); // Vector of float have 4 values.
            create.vec.storeIE(val, alloc, loopIndices, {offset.getValue()});
          }
        },
        [&](const KrnlBuilder &b, mlir::Value scalarF32Val,
            DimsExpr &loopIndices) {
          // Save scalar value in alloc.
          b.storeIE(scalarF32Val, alloc, loopIndices);
        });
    rewriter.eraseOp(unstickOp);
    return success();
  }
};

// Resize the alignment of the allocate that is the input to Stick Op, which is
// beneficial for stick operations that executes on the NNPA accelerator of
// march = arch15.
class StickInputAllocPattern : public OpRewritePattern<ZLowStickOp> {
public:
  StickInputAllocPattern(MLIRContext *context)
      : OpRewritePattern<ZLowStickOp>(context, 1) {}

  using OpRewritePattern<ZLowStickOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(
      ZLowStickOp stickOp, PatternRewriter &rewriter) const override {
    return resizeAllocOfStickInput(stickOp);
  }

  // Shared functions with other classes in this file.
  static LogicalResult resizeAllocOfStickInput(ZLowStickOp stickOp) {
    memref::AllocOp allocOfXOp =
        stickOp.getX().getDefiningOp<memref::AllocOp>();
    if (!allocOfXOp) {
      LLVM_DEBUG(llvm::dbgs() << "  stick input had no alloc (parameter)\n");
      return failure();
    }
    return setAlignOfAlloc(allocOfXOp);
  }
};

/// Expand stick operation to compiler generated code for suitable patterns,
/// aka all but the 1D and 2DS data layouts at this time.
class StickExpansionPattern : public OpRewritePattern<ZLowStickOp> {
public:
  StickExpansionPattern(MLIRContext *context, bool enableAllocNormalization,
      bool enableParallelism)
      : OpRewritePattern<ZLowStickOp>(context, 1),
        enableAllocNormalization(enableAllocNormalization),
        enableParallel(enableParallelism) {}

  bool enableAllocNormalization = true;
  bool enableParallel = true;

  using OpRewritePattern<ZLowStickOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(
      ZLowStickOp stickOp, PatternRewriter &rewriter) const override {

    StringAttr layout = stickOp.getLayoutAttr();

    // Generic way to handle all formats listed below.
    // Did not add the HWCK as this is typically for constants and want to
    // preserve the high level constant propagation of constant values into the
    // Convolution filters. NHWC is supported in ZLow because ONNX->KRNL added
    // an extra loop to go from NHWC to NCHW (default for ONNX).
    if (zhigh::supportedLayoutForCompilerGeneratedStickUnstick(layout)) {
      return generateStickCodeNoBuffer(rewriter, stickOp);
    }
    // Otherwise, we don't replace and keep the zdnn call. Normalize alloc if
    // necessary.
    if (enableAllocNormalization)
      return StickInputAllocPattern::resizeAllocOfStickInput(stickOp);
    return failure();
  }

  // Version without buffer, more like zdnn.
  // The only requirement for this code to generate the proper code is that
  // E1 is been sticked by 64.
  LogicalResult generateStickCodeNoBuffer(
      PatternRewriter &rewriter, ZLowStickOp stickOp) const {
    Operation *op = stickOp.getOperation();
    Location loc = stickOp.getLoc();
    MDBuilder create(rewriter, loc);
    IndexExprScope allocScope(create.krnl);

    // Compute output dims and rank.
    Value input = stickOp.getX();
    Value alloc = stickOp.getOut();
    std::optional<int64_t> noSaturationOpt = stickOp.getNoSaturation();
    bool saturation =
        (!noSaturationOpt.has_value()) || (noSaturationOpt.value() == 0);

    DimsExpr outputDims;
    create.krnlIE.getShapeAsSymbols(alloc, outputDims);
    int64_t rank = outputDims.size();

    // Info for SIMD Vector Length (VL) and associated types.
    int64_t archVL = 8;              // FP16 archVL.
    int64_t archVLHalf = archVL / 2; // FP32 archVL.
    assert(64 % archVL == 0 && "SIMD vector length must divide 64");
    Type f32Type = rewriter.getF32Type();
    VectorType vecF32Type = VectorType::get({archVLHalf}, f32Type);

    // Define useful literals.
    IndexExpr litZero = LitIE(0);
    IndexExpr lit1 = LitIE(1);
    IndexExpr lit64 = LitIE(64);

    // Values for saturation.
    Value vecDlf16Min, vecDlf16Max;
    if (saturation) {
      // Saturation limit: DLF16_MAX unless --nnpa-saturation asks for less.
      float limit = getNNPASaturationLimit();
      Value dlf16Min = create.math.constant(f32Type, -limit);
      vecDlf16Min = create.vec.broadcast(vecF32Type, dlf16Min);
      Value dlf16Max = create.math.constant(f32Type, limit);
      vecDlf16Max = create.vec.broadcast(vecF32Type, dlf16Max);
    }

    // Useful references for indexing dimensions (neg val are not used).
    int64_t E1 = rank - 1;

    // Create loop iterations. Note that we iterate over E1 as tiles of 64
    // elements.
    ValueRange loopDefs = create.krnl.defineLoops(rank);
    DimsExpr lbs(rank, litZero);
    DimsExpr ubs = outputDims;
    IndexExpr T1 = outputDims[E1].ceilDiv(64);
    ubs[E1] = T1; // E1 dim is over tiles.

    // If outputDims[E1] is constant and < 64, then T1 is 1 (ok), and we can
    // iterate over fewer values in the SIMD loop.
    IndexExpr simdLoopUB = lit64;
    // Unrolling of SIMD loop: tried 2 and 8, 4 was best. Max is a const as
    // we allocate array of that max size.
    const int64_t maxUnrollVL = 4;
    int64_t unrollVL = maxUnrollVL;
    if (outputDims[E1].isLiteral()) {
      int64_t d1 = outputDims[E1].getLiteral();
      if (d1 < 64) {
        // Shrink unrollVL if suitable.
        if (d1 <= archVL)
          unrollVL = 1;
        else if (d1 <= 2 * archVL)
          unrollVL = 2;
        else if (d1 <= 3 * archVL)
          unrollVL = 3;
        double trip = unrollVL * archVL;
        int64_t ub = std::ceil((1.0 * d1) / trip) * trip;
        simdLoopUB = LitIE(ub);
      }
    }
    int64_t totVL = unrollVL * archVL;
    assert(totVL <= 64 && "bad unroll");

    // Parallel... One iteration stickifies one tile of 64 values: conversion
    // from f32 and saturation (a min and a max), a load and a store per
    // vector. Small tensors are entered once for little work, so the region
    // must repay its fork cost.
    auto plan = KrnlParallelPlan::noCollapse(loopDefs, /*first*/ 0,
        /*last excl*/ rank,
        {.minTripCount = 8,
            .bodyCost = WorkMix().addSimd(
                {{GenericOps::ConversionGop, 1}, {GenericOps::MinMaxGop, 2},
                    {GenericOps::MemGop, 2}},
                rewriter.getF32Type(), /*len=*/64)});
    if (enableParallel) {
      // TODO: may want to check if ub of rank makes sense here.
      plan.tryCreateParallel(
          create.krnl, op, "compiler-generated stickify", lbs, ubs);
    }

    // Compute max tiles. It is actually not easy to compute the max number
    // of tiles. Since we don't allocate, it is just a "view", we only need
    // to index by the "tile size", it is sufficient to assume 2 or more.
    // Tiles are 64 elements.
    IndexExpr T = LitIE(2);
    DimsExpr reallocTileDims = {T, lit64};
    Value allocAsTx64 = create.mem.reinterpretCast(alloc, reallocTileDims);

    // Outer loop (E1 iterates over tiles of 64 elements).
    create.krnl.iterateIE(loopDefs, plan.optimizedLoopDef(), lbs, ubs,
        [&](const KrnlBuilder &b, ValueRange loopInd) {
          MDBuilder create(b);
          IndexExprScope outerScope(create.krnl, &allocScope);
          DimsExpr outerIndices;
          getIndexExprList<DimIE>(loopInd, outerIndices);
          DimsExpr memAF = outerIndices;
          memAF[E1] = memAF[E1] * 64; // Loop index for E1 is in tiles of 64.
          Value allocOffset = create.krnl.getLinearOffsetIndexIE(alloc, memAF);
          IndexExpr allocTileIndex = DimIE(allocOffset).floorDiv(64);
#if PREFETCH_CSU
          DimsExpr prefetchAF = memAF;
          // Prefetch current lines.
          create.krnl.prefetchIE(input, prefetchAF, /*isWrite*/ false,
              /*locality*/ 1);
          create.krnl.prefetchIE(alloc, prefetchAF, /*isWrite*/ true,
              /*locality*/ 1);
#if PREFETCH_CSU_DIST > 0
          // Prefetch line in advance.
          prefetchAF[E1] = prefetchAF[E1] + (PREFETCH_CSU_DIST * 64);
          create.krnl.prefetchIE(input, prefetchAF, /*isWrite*/ false,
              /*locality*/ 1);
          create.krnl.prefetchIE(alloc, prefetchAF, /*isWrite*/ true,
              /*locality*/ 1);
#endif
#endif

          create.affine.forLoopIE(litZero, simdLoopUB, totVL,
              [&](const AffineBuilder &b, ValueRange loopInd) {
                MDBuilder create(b);
                DimsExpr inputAF;
                IndexExprScope innerScope(create.krnl, &outerScope);
                DimIE l(loopInd[0]);
                getIndexExprList<SymIE>(memAF, inputAF);
                // E1: add the "l" local E1 offset.
                inputAF[E1] = inputAF[E1] + l;
                // Load the f32.
                assert(unrollVL <= maxUnrollVL && "bad max unroll");
                Value vecF32H[maxUnrollVL], vecF32L[maxUnrollVL],
                    vecF16[maxUnrollVL];
                for (int64_t u = 0; u < unrollVL; ++u) {
                  LitIE iH(u * archVL), iL(u * archVL + archVL / 2);
                  vecF32H[u] = create.vec.loadIE(
                      vecF32Type, input, inputAF, {iH.getValue()});
                  vecF32L[u] = create.vec.loadIE(
                      vecF32Type, input, inputAF, {iL.getValue()});
                }
                if (saturation) {
                  // Get rid of too-high values.
                  for (int64_t u = 0; u < unrollVL; ++u) {
                    vecF32H[u] = create.math.min(vecF32H[u], vecDlf16Max);
                    vecF32L[u] = create.math.min(vecF32L[u], vecDlf16Max);
                  }
                  // Get rid of too-low values.
                  for (int64_t u = 0; u < unrollVL; ++u) {
                    vecF32H[u] = create.math.max(vecF32H[u], vecDlf16Min);
                    vecF32L[u] = create.math.max(vecF32L[u], vecDlf16Min);
                  }
                }
                // Convert f32 to dlfloat16.
                for (int64_t u = 0; u < unrollVL; ++u) {
                  vecF16[u] = ZLowConvertF32ToDLF16VectorOp::create(
                      rewriter, loc, vecF32H[u], vecF32L[u]);
                }
                // Store the dlfloat16.
                for (int64_t u = 0; u < unrollVL; ++u) {
                  create.vec.storeIE(vecF16[u], allocAsTx64,
                      {SymIE(allocTileIndex), l + (u * archVL)}, {});
                }
              });
        });

    rewriter.eraseOp(stickOp);
    return success();
  }
};

/*!
 *  Function pass that optimizes ZLowIR.
 */
class ZLowStickOptimizationPass : public PassWrapper<ZLowStickOptimizationPass,
                                      OperationPass<func::FuncOp>> {

public:
  ZLowStickOptimizationPass() = default;
  ZLowStickOptimizationPass(const ZLowStickOptimizationPass &pass)
      : PassWrapper<ZLowStickOptimizationPass, OperationPass<func::FuncOp>>() {}
  ZLowStickOptimizationPass(bool enableStickExpansion,
      bool enableAllocNormalization, bool enableParallel) {
    this->enableStickExpansion = enableStickExpansion;
    this->enableAllocNormalization = enableAllocNormalization;
    this->enableParallel = enableParallel;
  }

  Option<bool> enableStickExpansion{*this, "enable-stick-expansion",
      llvm::cl::desc("Enable stick expansion"), llvm::cl::init(true)};
  Option<bool> enableAllocNormalization{*this, "enable-alloc-normalization",
      llvm::cl::desc("enable allocation alignment normalization"),
      llvm::cl::init(false)};
  Option<bool> enableParallel{*this, "enable-parallel",
      llvm::cl::desc("Enable parallelization"), llvm::cl::init(false)};

  StringRef getArgument() const override { return "zlow-stick-expansion"; }

  StringRef getDescription() const override {
    return "ZLow Stick/Unstick Ops optimization pass.";
  }

  void runOnOperation() override {
    Operation *function = getOperation();

    ConversionTarget target(getContext());
    RewritePatternSet patterns(&getContext());
    if (enableStickExpansion) {
      // Stick expansion also performs normalization to 4k of allocs.
      patterns.insert<StickExpansionPattern>(
          &getContext(), enableAllocNormalization, enableParallel);
      patterns.insert<UnstickExpansionPattern>(
          &getContext(), enableAllocNormalization, enableParallel);
    } else {
      patterns.insert<UnstickOutputAllocPattern>(&getContext());
      patterns.insert<StickInputAllocPattern>(&getContext());
    }
    if (failed(applyPatternsGreedily(function, std::move(patterns))))
      return signalPassFailure();
  }
};

std::unique_ptr<Pass> createZLowStickOptimizationPass(bool enableStickExpansion,
    bool enableAllocNormalization, bool enableParallel) {
  return std::make_unique<ZLowStickOptimizationPass>(
      enableStickExpansion, enableAllocNormalization, enableParallel);
}

} // namespace zlow
} // namespace onnx_mlir
