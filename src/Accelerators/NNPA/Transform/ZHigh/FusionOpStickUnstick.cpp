/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===-------- FusionOpStickUnstick.cpp - Fuse compute op  -----------------===//
//
// Copyright 2025 The IBM Research Authors.
//
// =============================================================================
//
// This pass detects patterns of unstick -> op -> stick (or subset) and when
// successful, remove the stick/unstick to directly feed the ZTensor to the
// compute operation. Lowering will deal with generating the proper code.
//
//===----------------------------------------------------------------------===//

#include <regex>

#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/ADT/SetOperations.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"

#include "src/Accelerators/NNPA/Compiler/NNPACompilerOptions.hpp"
#include "src/Accelerators/NNPA/Conversion/ONNXToZHigh/ONNXToZHigh.hpp"
#include "src/Accelerators/NNPA/Conversion/ONNXToZHigh/ONNXToZHighCommon.hpp"
#include "src/Accelerators/NNPA/Conversion/ONNXToZHigh/RewriteONNXForZHigh.hpp"
#include "src/Accelerators/NNPA/Dialect/ZHigh/ZHighOps.hpp"
#include "src/Accelerators/NNPA/Dialect/ZHigh/ZHighOps/OpHelper.hpp"
#include "src/Accelerators/NNPA/Dialect/ZHigh/ZHighOps/ZHighFusionOpHelper.hpp"
#include "src/Compiler/CompilerOptions.hpp"
#include "src/Dialect/ONNX/ONNXOps.hpp"
#include "src/Dialect/ONNX/ONNXOps/OpHelper.hpp"
#include "src/Dialect/ONNX/Transforms/FusionOpBasePattern.hpp"
#include "src/Dialect/ONNX/Transforms/FusionOpTransform.hpp"
#include "src/Pass/Passes.hpp"

#define DEBUG_TYPE "op-fusion"

// If set to 1, enable multiple distinct layouts to elementwise compute
// operations; 0 otherwise. We can support the "compiler supported" layouts
// because we only care about SIMD gen of the E1 (innermost) dimension.
#define ENABLE_ELEMENTWISE_WITH_MULTIPLE_LAYOUTS 1

// If set to 1, we will perform fusion even when the unstick is fed to a compute
// operation that will broadcast that values, thus resulting in multiple
// unstickification of a given data element.
#define ENABLE_UNSTICK_BROADCAST_TO_ELEMENTWISE 0

using namespace mlir;
using namespace onnx_mlir;
using namespace zhigh;

namespace {

//===----------------------------------------------------------------------===//
// Utilities to report info.

// Specialized explanations.
template <typename OP>
void explanation(OP mainOp, Operation *otherOp, std::string message) {
  llvm_unreachable("expected specialization");
}

template <>
void explanation(ZHighStickOp mainOp, Operation *otherOp, std::string message) {
  llvm::dbgs() << "Compute->stick (" << otherOp->getName() << ") fusion "
               << message << "\n  ";
  otherOp->dump();
  llvm::dbgs() << "  ";
  mainOp.dump();
}

template <>
void explanation(
    ZHighUnstickOp mainOp, Operation *otherOp, std::string message) {
  llvm::dbgs() << "Unstick->compute (" << otherOp->getName() << ") fusion "
               << message << "\n  ";
  mainOp.dump();
  llvm::dbgs() << "  ";
  otherOp->dump();
}

template <>
void explanation(
    ONNXLayerNormalizationOp mainOp, Operation *otherOp, std::string message) {
  llvm::dbgs() << "[Unstick->] " << mainOp.getOperation()->getName()
               << " [->Stick] fusion " << message << "\n  ";
  mainOp.dump();
}

template <>
void explanation(ONNXRMSLayerNormalizationOp mainOp, Operation *otherOp,
    std::string message) {
  // Same as above.
  llvm::dbgs() << "[Unstick->] " << mainOp.getOperation()->getName()
               << " [->Stick] fusion " << message << "\n  ";
  mainOp.dump();
}

// Reporting for stick/unstick fusion.
template <typename OP>
bool notifyFailure(OP mainOp, Operation *otherOp, std::string message) {
  LLVM_DEBUG(explanation(mainOp, otherOp, "FAILURE " + message));
  return false;
}

template <typename OP>
bool notifySuccess(OP mainOp, Operation *otherOp, std::string message) {
  LLVM_DEBUG(explanation(mainOp, otherOp, "SUCCESS " + message));
  return true;
}

//===----------------------------------------------------------------------===//
// Check if operation is compatible

// Specific code for ops of the family of Layer Normalization.
template <typename LAYER_NORM_OP>
bool isLayerNormCompatible(LAYER_NORM_OP layerNorm) {
  Value X = layerNorm.getX();
  int64_t xRank = getRank(X.getType());
  Operation *op = layerNorm.getOperation();
  int64_t axis = layerNorm.getAxis();
  axis = (axis < 0) ? axis + xRank : axis;
  assert(axis >= 0 && axis < xRank && "out of bound layer norm axis");
  if (axis != xRank - 1)
    return notifyFailure(layerNorm, nullptr, "LayerNorm with axis != last dim");
  // At this time, restrict cases with innermost dim that is static and
  // multiple of 64.
  int64_t lastDimShape = getShape(X.getType(), -1);
  if (lastDimShape == ShapedType::kDynamic)
    return notifyFailure(
        layerNorm, nullptr, "LayerNorm last dim not static-shaped");
  if (lastDimShape % 64 != 0)
    // Could handle non-multiple of 64, not needed at this time.
    return notifyFailure(
        layerNorm, nullptr, "LayerNorm last dim not multiple of 64");
  // At this time, restrict cases with only one output (others should be
  // none).
  int64_t resNum = op->getNumResults();
  for (int64_t r = 1; r < resNum; ++r) {
    if (!mlir::isa<NoneType>(op->getResult(r).getType()))
      return notifyFailure(
          layerNorm, nullptr, "LayerNorm additional outputs not supported");
  }
  return true;
}

static bool canOpFuseWithStickUnstick(Operation *op) {
  if (!op)
    return false;
  // Operations not handled:
  // o no cast as they may have different input sizes/output sizes.
  if (mlir::isa<ONNXCastOp>(op)) {
    return false;
  }

  // Elementwise operations are supported (they have a single output).
#define ELEMENTWISE_ALL(_OP_TYPE)                                              \
  if (mlir::isa<_OP_TYPE>(op))                                                 \
    return true;
#include "src/Conversion/ONNXToKrnl/Math/Elementwise.hpp"

  // Layer normalization type of operations are conditionally accepted.
  // Additional outputs should be NoneType.
  if (auto layerNormOp = mlir::dyn_cast<ONNXLayerNormalizationOp>(op))
    return isLayerNormCompatible(layerNormOp);
  if (auto RMSLayerNormOp = mlir::dyn_cast<ONNXRMSLayerNormalizationOp>(op))
    return isLayerNormCompatible(RMSLayerNormOp);

  // Not supported, fail.
  return false;
}

#if !ENABLE_ELEMENTWISE_WITH_MULTIPLE_LAYOUTS
// Make sure that all inputs have either an undefined layout or the same as
// reference layout.
static bool suitableLayout(
    Operation *op, ZTensorEncodingAttr::DataLayout refLayout) {
  // Now iterate over each of the inputs to op.
  for (Value v : op->getOperands()) {
    // Check if we have a layout and if it is compatible.
    ZTensorEncodingAttr::DataLayout vLayout =
        onnx_mlir::zhigh::getZTensorLayout(v.getType());
    if (vLayout == ZTensorEncodingAttr::DataLayout::UNDEFINED ||
        vLayout == refLayout)
      continue;
    // We have a Z layout and its not the same, abort
    return false;
  }
  return true;
}
#endif

// Make sure that all inputs and outputs have the right element type.
// Currently only support f32 or dlf16 in stickified format. None type is also
// tolerated.
static bool suitableComputeType(Type type) {
  Type elementType = getElementTypeOrSelf(type);
  if (elementType.isF32())
    return true;
  if (elementType.isF16() && isZTensor(type))
    return true;
  if (mlir::isa<NoneType>(elementType))
    return true;
  return false;
}

static bool suitableComputeType(Operation *op) {
  for (Value v : op->getOperands()) {
    if (!suitableComputeType(v.getType()))
      return false;
  }
  for (Value v : op->getResults()) {
    if (!suitableComputeType(v.getType()))
      return false;
  }
  return true;
}

// Give an op that consumes referenceInputVal, check if all the other input
// values have either the same shape for their last dim, or if there is a
// broadcast known at compile time.
bool sameLastDimOrStaticBroadcast(
    DimAnalysis *dimAnalysis, Operation *op, Value referenceInputVal) {
  // Get innermost shape of reference input val.
  ShapedType refType = mlir::dyn_cast<ShapedType>(referenceInputVal.getType());
  if (!refType)
    return false; // Expected shaped type, abort.
  if (refType.getRank() <= 1) {
    return true; // Scalar would always have static broadcasts.
  }
  int64_t innermostShapeOfRef = getShape(refType, -1);
  // Now iterate over each of the inputs to op.
  for (Value v : op->getOperands()) {
    // Ignore none types
    if (mlir::isa<NoneType>(v.getType()))
      continue;
    // Same dimension, we are fine.
    if (v == referenceInputVal ||
        dimAnalysis->sameDim(v, -1, referenceInputVal, -1))
      continue;
    // Check if we have a uni-directional broadcast known at compile time.
    ShapedType vType = mlir::dyn_cast<ShapedType>(v.getType());
    if (!vType)
      return false;
    if (vType.getRank() <= 1)
      continue; // scalar, static broadcast known.
    int64_t innermostShapeOfV = getShape(vType, -1);
    if (!ShapedType::isDynamic(innermostShapeOfRef) && innermostShapeOfV == 1)
      continue;
    if (!ShapedType::isDynamic(innermostShapeOfV) && innermostShapeOfRef == 1)
      continue;
    // Not the same size and no uni-broadcasting at compile time, fail.
    return false;
  }
  return true;
}

void getKnownBroadcastSize(DimAnalysis *dimAnalysis, Value val, Value refVal,
    int64_t &staticBroadcastSize, int64_t &dynamicBroadcastDimNum) {
  // Both are assumed to have known shapes.
  ArrayRef<int64_t> shape = getShape(val.getType());
  ArrayRef<int64_t> refShape = getShape(refVal.getType());
  int64_t rank = shape.size();
  int64_t refRank = refShape.size();
  assert(rank <= refRank && "expected rank <= reference rank");
  int64_t offset = refRank - rank;
  // Compute broadcast info.
  staticBroadcastSize = 1;
  dynamicBroadcastDimNum = 0;
  for (int64_t refD = 0; refD < refRank; ++refD) {
    int64_t refDim = refShape[refD];
    int64_t d = refD - offset;
    if (d < 0) {
      // We only have output dimensions... pure broadcast
      if (ShapedType::isDynamic(refDim))
        dynamicBroadcastDimNum++;
      else
        staticBroadcastSize *= refDim;
    } else {
      // We have two dimensions, test if they are different.
      int64_t dim = shape[d];
      if (!dimAnalysis->sameDim(val, d, refVal, refD)) {
        if (!ShapedType::isDynamic(refDim) && !ShapedType::isDynamic(dim)) {
          // Different dims are statics, test if stick broadcast to output
          // dim.
          if (dim == 1 && refDim != 1)
            staticBroadcastSize *= refDim;
        }
      }
    }
  }
}

// When value is consumed by only one op, returns that op. Otherwise return
// null.
Operation *getSingleUseOperationOf(Value val) {
  Operation *singleOp = nullptr;
  int multipleComputeOpNum = 0;
  for (OpOperand &use : val.getUses()) {
    Operation *useOp = use.getOwner();
    if (singleOp == nullptr)
      singleOp = useOp;
    else if (singleOp != useOp) {
      multipleComputeOpNum++;
      LLVM_DEBUG({
        if (multipleComputeOpNum == 1) {
          // TODO, could look into tolerating multiple "supported" ops +
          // some free ops such as "DimOp". Printout here highlights the
          // missing opportunities.
          llvm::dbgs() << "Unstick -> multiple compute ops fusion FAILURE:\n  ";
          val.dump();
          llvm::dbgs() << "  ";
          singleOp->dump();
        }
        llvm::dbgs() << "  ";
        useOp->dump();
      });
    }
  }
  return multipleComputeOpNum ? nullptr : singleOp;
}

//===----------------------------------------------------------------------===//
// Check pattern starting at Unstick Op.

// Return compute operation when fusion of unstick -> compute can be fused,
// Nullptr is returned when not feasible. If unstick -> compute -> stick is
// detected, then stickOp is further defined, otherwise it is  nullptr,
Operation *patternForFusionFromUnstick(
    ZHighUnstickOp unstickOp, DimAnalysis *dimAnalysis) {
  Value unstickInVal = unstickOp.getIn();
  Value unstickOutVal = unstickOp.getOut();
  // For merge, unstick value can only be used only once.
  Operation *computeOp = getSingleUseOperationOf(unstickOutVal);
  // Supported compute op?
  if (!computeOp)
    return nullptr;
  if (!canOpFuseWithStickUnstick(computeOp)) {
    notifyFailure(/* usefull to find new opportunities not supported yet*/
        unstickOp, computeOp, "compute op cannot fuse");
    return nullptr;
  }
  if (!suitableComputeType(computeOp)) {
    notifyFailure(unstickOp, computeOp, "due to non f32/dlf16 element type");
    return nullptr;
  }
  // We must support this layout.
  if (isZTensor(unstickInVal.getType()) &&
      !supportedLayoutForCompilerGeneratedStickUnstick(
          unstickInVal, /*support NHWC*/ false)) {
    notifyFailure(unstickOp, computeOp, "due to unstick layout");
    return nullptr;
  }
  // Suitable shapes?
  if (!sameLastDimOrStaticBroadcast(dimAnalysis, computeOp, unstickOutVal)) {
    notifyFailure(unstickOp, computeOp, "due to input shapes");
    return nullptr;
  }
#if !ENABLE_ELEMENTWISE_WITH_MULTIPLE_LAYOUTS
  // Suitable layout?
  ZTensorEncodingAttr::DataLayout unstickLayout =
      onnx_mlir::zhigh::getZTensorLayout(unstickInVal.getType());
  if (!suitableLayout(computeOp, unstickLayout)) {
    notifyFailure(unstickOp, computeOp, "due to input zTensor layouts");
    return nullptr;
  }
#endif
#if !ENABLE_UNSTICK_BROADCAST_TO_ELEMENTWISE
  int64_t staticBroadcastSize, dynamicBroadcastDimNum;
  getKnownBroadcastSize(dimAnalysis, unstickOutVal, computeOp->getResult(0),
      staticBroadcastSize, dynamicBroadcastDimNum);
  if (staticBroadcastSize > 1 || dynamicBroadcastDimNum > 0) {
    notifyFailure(unstickOp, computeOp,
        "due to unstick output being broadcasted to compute op");
    return nullptr;
  }
#endif
  // Success.
  notifySuccess(unstickOp, computeOp, "");
  return computeOp;
}

//===----------------------------------------------------------------------===//
// Check pattern starting at Stick Op

// Return compute operation when compute -> stick can be fused.
Operation *patternForFusionFromStick(
    ZHighStickOp stickOp, DimAnalysis *dimAnalysis) {
  Value stickInVal = stickOp.getIn();
  Value stickOutVal = stickOp.getOut();
  // Input of stick can only be used once.
  if (!stickInVal.hasOneUse())
    return nullptr;
  // Get use operation and ensure it can be used.
  Operation *computeOp = stickInVal.getDefiningOp();
  if (!computeOp)
    return nullptr;
  if (!canOpFuseWithStickUnstick(computeOp)) {
    if (!mlir::isa<ONNXConstantOp>(computeOp))
      // No explanation for constants...
      notifyFailure(stickOp, computeOp, "compute op cannot fuse");
    return nullptr;
  }
  if (!suitableComputeType(computeOp)) {
    notifyFailure(stickOp, computeOp, "due to non f32/dlf16 element type");
    return nullptr;
  }
  // We must support this layout.
  if (isZTensor(stickOutVal.getType()) &&
      !supportedLayoutForCompilerGeneratedStickUnstick(
          stickOutVal, /*support NHWC*/ false)) {
    notifyFailure(stickOp, computeOp, "due to stick layout");
    return nullptr;
  }
  // Suitable shapes? Has to do it here too as we need to be able to generate
  // code for the computeOp (including the handling of all its inputs).
  if (!sameLastDimOrStaticBroadcast(dimAnalysis, computeOp, stickInVal)) {
    notifyFailure(stickOp, computeOp, "due to input shapes");
    return nullptr;
  }
#if !ENABLE_ELEMENTWISE_WITH_MULTIPLE_LAYOUTS
  ZTensorEncodingAttr::DataLayout stickLayout =
      onnx_mlir::zhigh::getZTensorLayout(stickOp.getOut().getType());
  if (!suitableLayout(computeOp, stickLayout)) {
    notifyFailure(stickOp, computeOp, "due to input zTensor layouts");
    return nullptr;
  }
#endif
  // ZHighUnstickOp unstickOp = computeOp
  notifySuccess(stickOp, computeOp, "");
  return computeOp;
}

//===----------------------------------------------------------------------===//
// Patterns for stick / unstick.
class PatternsStartingFromUnstick : public OpRewritePattern<ZHighUnstickOp> {
public:
  DimAnalysis *dimAnalysis;

  PatternsStartingFromUnstick(MLIRContext *context, DimAnalysis *dimAnalysis)
      : OpRewritePattern<ZHighUnstickOp>(context, 1), dimAnalysis(dimAnalysis) {
  }

  using OpRewritePattern<ZHighUnstickOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(
      ZHighUnstickOp unstickOp, PatternRewriter &rewriter) const override {

    Operation *computeOp = patternForFusionFromUnstick(unstickOp, dimAnalysis);
    if (computeOp) {
      int64_t operandNum = computeOp->getNumOperands();
      rewriter.modifyOpInPlace(computeOp, [&]() {
        for (int64_t i = 0; i < operandNum; ++i)
          if (computeOp->getOperand(i) == unstickOp.getOut())
            // Have to replace this operand by input of unstick.
            computeOp->setOperand(i, unstickOp.getIn());
      });
      return success();
    }
    return failure();
  }
};

class PatternsEndingWithStick : public OpRewritePattern<ZHighStickOp> {
public:
  DimAnalysis *dimAnalysis;

  PatternsEndingWithStick(MLIRContext *context, DimAnalysis *dimAnalysis)
      : OpRewritePattern<ZHighStickOp>(context, 1), dimAnalysis(dimAnalysis) {}

  using OpRewritePattern<ZHighStickOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(
      ZHighStickOp stickOp, PatternRewriter &rewriter) const override {

    Operation *computeOp = patternForFusionFromStick(stickOp, dimAnalysis);
    if (computeOp) {
      // Fuse only first result of an op (ok for LayerNorm and elementwise
      // ops).
      if (computeOp->getResult(0) != stickOp.getIn()) {
        notifyFailure(
            stickOp, computeOp, "fuse only first result of compute op");
        return failure();
      }
      // New compute op: has type of the stick output.
      int64_t resultNum = computeOp->getNumResults();
      mlir::SmallVector<Type> newResultTypes;
      newResultTypes.emplace_back(
          llvm::dyn_cast<RankedTensorType>(stickOp.getOut().getType()));
      for (int64_t r = 1; r < resultNum; ++r) {
        // Additional output should only be NoneType at this time.
        newResultTypes.emplace_back(computeOp->getResult(r).getType());
      }
      // Clone compute state, insert in regions, and create.
      OperationState state(computeOp->getLoc(),
          computeOp->getName().getStringRef(), computeOp->getOperands(),
          newResultTypes, computeOp->getAttrs());
      for (unsigned i = 0, e = computeOp->getNumRegions(); i < e; ++i)
        state.addRegion();
      Operation *newComputeOp = rewriter.create(state);
      // Where ever stick outputs were used, now it should be the new
      // compute's result.
      rewriter.replaceOp(stickOp.getOperation(), newComputeOp->getResult(0));
      return success();
    }
    return failure();
  }
};

//===----------------------------------------------------------------------===//
// FusedOp patterns: match an anchor op, detect a fusible chain starting from
// it, and replace the chain with an ONNXFusedOp of the corresponding kind.
// The body region is IsolatedFromAbove:
// - The source ZTensor is threaded in as block argument 0.
// - Constant-producing ops needed by inner ops (e.g. ONNXReshapeOp's shape
//   tensor) are cloned inside the region rather than threaded as inputs.
// - ONNXYieldOp terminates the body, yielding the final result value.
//
// FusedPatternForOpKind is generic, non-accelerator infrastructure; see
// src/Dialect/ONNX/Transforms/FusionOpBasePattern.hpp.
//===----------------------------------------------------------------------===//

// Anchors on ONNXLayoutTransformOp; ExtLayoutTransformFusionHelper walks
// forward through the optional Reshape/Transpose/Reshape chain, ending in an
// optional LayoutTransform, or in an optional DLF16ToF32 followed by an
// optional scalar Mul.
using FusedPatternsForExtendedLayoutTransform =
    FusedPatternForOpKind<ONNXLayoutTransformOp,
        ExtLayoutTransformFusionHelper>;

// Anchors on ONNXUnsqueezeOp (head of the chain); ExpandMulStickFusionHelper
// walks forward through Mul? -> Expand -> Reshape -> ZHighStickOp.
using FusedPatternsForExpandMulStick =
    FusedPatternForOpKind<ONNXUnsqueezeOp, ExpandMulStickFusionHelper>;

// Anchors on ONNXConcatOp (head of the chain); ConcatExpandStickFusionHelper
// walks forward through Unsqueeze -> F32ToDLF16 -> Expand -> Reshape ->
// LayoutTransform, or Unsqueeze -> Mul? -> Expand -> Reshape -> ZHighStickOp.
using FusedPatternsForConcatExpandStick =
    FusedPatternForOpKind<ONNXConcatOp, ConcatExpandStickFusionHelper>;

// Anchors on ZHighUnstickOp (head of the chain); UnstickSplitHeadsFusionHelper
// walks forward through Reshape -> optional Transpose -> Split.
using FusedPatternsForUnstickSplitHeads =
    FusedPatternForOpKind<ZHighUnstickOp, UnstickSplitHeadsFusionHelper>;

// Anchors on the ONNXAddOp / ONNXSubOp join; MulAddStickFusionHelper walks
// back to the two Muls feeding it, then forward through an optional scalar
// Mul -> Reshape -> ZHighStickOp.
using FusedPatternsForMulAddStick =
    FusedPatternForOpKind<ONNXAddOp, MulAddStickFusionHelper>;
using FusedPatternsForMulSubStick =
    FusedPatternForOpKind<ONNXSubOp, MulAddStickFusionHelper>;

//===----------------------------------------------------------------------===//
// Pass.

struct FusionOpStickUnstick
    : public PassWrapper<FusionOpStickUnstick, OperationPass<ModuleOp>> {
  using OpSetType = DenseSet<Operation *>;

  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FusionOpStickUnstick)

  FusionOpStickUnstick() = default;
  FusionOpStickUnstick(const FusionOpStickUnstick &pass)
      : PassWrapper<FusionOpStickUnstick, OperationPass<ModuleOp>>() {}

  // Pass-level option: disables the creation of all ONNXFusedOp kinds for this
  // pass invocation; only the unstick/stick absorption patterns remain. Used
  // by onnx-mlir-opt via --fusion-op-stick-unstick="disable-fused-op". The
  // compiler-level --disable-fused-op flag has the same effect.
  Option<bool> disableFusedOpOption{*this, "disable-fused-op",
      llvm::cl::desc("Disable the creation of ONNXFusedOp kinds in this pass."),
      llvm::cl::init(false)};

  StringRef getArgument() const override { return "fusion-op-stick-unstick"; }

  StringRef getDescription() const override {
    return "Initiate the fusion of operations (elementwise) with "
           "stick/unstick "
           "ops";
  }

  void runOnOperation() final {
    ModuleOp module = getOperation();

    LLVM_DEBUG({
      llvm::dbgs() << "IR before invoking Fusion of op, stick, and unstick:\n";
      module.print(llvm::dbgs());
    });

    DimAnalysis *dimAnalysis = new DimAnalysis(module);
    dimAnalysis->analyze();

    ConversionTarget target(getContext());

    // Phase ordering. ConcatExpandStickFusionHelper's chain (anchored on
    // ONNXConcatOp) can subsume ExpandMulStickFusionHelper's chain entirely
    // (a Concat heading the same Unsqueeze->Mul?->Expand->Reshape->Stick
    // tail that ExpandMulStickFusionHelper matches on its own). The two
    // anchor on different op types, so mlir::PatternBenefit cannot express
    // this precedence: PatternApplicator only ranks patterns that already
    // compete for the *same* anchor op type (it looks candidates up by
    // op->getName() -- see mlir/lib/Rewrite/PatternApplicator.cpp), and
    // this pass's default (bottom-up) worklist traversal would otherwise
    // let ExpandMulStickFusionHelper fire on the Unsqueeze before the
    // Concat is ever visited, permanently losing the larger fusion
    // opportunity (the chain ops get cloned into the new FusedOp body and
    // the originals erased, so the Concat's Unsqueeze user is gone by the
    // time it would be revisited). Instead, run
    // FusedPatternsForConcatExpandStick to its own fixpoint first, in a
    // separate applyPatternsGreedily call, so it always gets first crack at
    // every ONNXConcatOp in the module before any other pattern can consume ops
    // out from under it. See the kMaxOpCount contract note in
    // FusionOpHelper.hpp and the doc comment on
    // ConcatExpandStickFusionHelper::kMaxOpCount for the general rule this
    // instantiates.
    if (!disableFusedOpOption && !disableFusedOp) {
      RewritePatternSet concatFirstPatterns(&getContext());
      concatFirstPatterns.insert<FusedPatternsForConcatExpandStick>(
          &getContext(), dimAnalysis);
      if (failed(applyPatternsGreedily(module, std::move(concatFirstPatterns))))
        return signalPassFailure();
    }

    RewritePatternSet patterns(&getContext());
    patterns.insert<PatternsStartingFromUnstick>(&getContext(), dimAnalysis);
    patterns.insert<PatternsEndingWithStick>(&getContext(), dimAnalysis);
    if (!disableFusedOpOption && !disableFusedOp) {
      patterns.insert<FusedPatternsForExtendedLayoutTransform>(
          &getContext(), dimAnalysis);
      patterns.insert<FusedPatternsForExpandMulStick>(
          &getContext(), dimAnalysis);
      // Anchored on ZHighUnstickOp, like PatternsStartingFromUnstick, but
      // the two never compete: that one needs an elementwise consumer of the
      // unstick, this one a Reshape. Its benefit (kMaxOpCount) is also higher.
      patterns.insert<FusedPatternsForUnstickSplitHeads>(
          &getContext(), dimAnalysis);
      // No other pattern anchors on Add / Sub. The required Reshape before
      // the Stick also keeps PatternsEndingWithStick from fusing the chain's
      // last compute op with the Stick first.
      patterns.insert<FusedPatternsForMulAddStick>(&getContext(), dimAnalysis);
      patterns.insert<FusedPatternsForMulSubStick>(&getContext(), dimAnalysis);
      // Merge in the general (non-accelerator-specific) fusion kinds here
      // too, so NNPA builds only ever run one fusion pass, at the point
      // this pass already forms fused ops (late, after most optimizations).
      // See FusionOpTransform.hpp for the CPU-only counterpart, which this
      // pass supersedes whenever NNPA is active (targetCPU is false then).
      onnx_mlir::populateONNXFusionOpPatterns(
          patterns, &getContext(), dimAnalysis);
    }

    if (failed(applyPatternsGreedily(module, std::move(patterns))))
      return signalPassFailure();
  }
};

} // namespace

namespace onnx_mlir {
namespace zhigh {

/*!
 * Create a DevicePlacement pass.
 */
std::unique_ptr<mlir::Pass> createFusionOpStickUnstick() {
  return std::make_unique<FusionOpStickUnstick>();
}

} // namespace zhigh
} // namespace onnx_mlir
