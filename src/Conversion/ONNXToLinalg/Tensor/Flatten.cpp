/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===----------- Flatten.cpp - Lowering Flatten Op to Linalg ------------===//
//
// Copyright 2026 HighTec-EDV Systeme Gmbh Authors.
//
// =============================================================================
//
// This file lowers the ONNX Flatten Operator to Linalg dialect.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinTypes.h"
#include "src/Conversion/ONNXToLinalg/ONNXToLinalgCommon.hpp"

using namespace mlir;

namespace onnx_mlir {

struct ONNXFlattenOpLoweringToLinalg : public OpRewritePattern<ONNXFlattenOp> {
  ONNXFlattenOpLoweringToLinalg(
      MLIRContext *ctx, const std::string &linalgOps, bool useLinalgPath)
      : OpRewritePattern<ONNXFlattenOp>(ctx), linalgOps(linalgOps),
        useLinalgPath(useLinalgPath) {}

  LogicalResult matchAndRewrite(
      ONNXFlattenOp flattenOp, PatternRewriter &rewriter) const final {
    if (!shouldConvertToLinalg(
            flattenOp.getOperation(), linalgOps, useLinalgPath)) {
      return rewriter.notifyMatchFailure(
          flattenOp, "operation not selected for Linalg conversion");
    }

    Location loc = flattenOp->getLoc();
    Value input = flattenOp.getInput();

    auto inputType = dyn_cast<RankedTensorType>(input.getType());
    auto outputType =
        dyn_cast<RankedTensorType>(flattenOp.getOutput().getType());

    if (!inputType || !outputType)
      return rewriter.notifyMatchFailure(
          flattenOp, "input and output must be ranked tensor types");
    if (outputType.getRank() != 2)
      return rewriter.notifyMatchFailure(
          flattenOp, "output must be a rank-two tensor");

    int64_t rank = inputType.getRank();
    int64_t axis = flattenOp.getAxis();
    if (axis < 0)
      axis += rank;
    if (axis < 0 || axis > rank)
      return rewriter.notifyMatchFailure(flattenOp, "axis is out of bounds");

    // Partition the input dimensions at the axis, omitting empty groups.
    SmallVector<ReassociationIndices, 2> reassociation;
    for (int64_t dim = 0; dim < rank; ++dim) {
      if (dim == 0 || dim == axis)
        reassociation.emplace_back();
      reassociation.back().push_back(dim);
    }

    auto collapsedType = inputType;
    if (rank > static_cast<int64_t>(reassociation.size())) {
      auto inferredType =
          tensor::CollapseShapeOp::inferCollapsedType(inputType, reassociation);
      collapsedType = RankedTensorType::get(inferredType.getShape(),
          inputType.getElementType(), inputType.getEncoding());
    }

    // Each empty group contributes a dimension of size one.
    SmallVector<int64_t, 2> flattenedShape(collapsedType.getShape());
    if (axis == 0)
      flattenedShape.insert(flattenedShape.begin(), 1);
    if (axis == rank)
      flattenedShape.push_back(1);
    auto flattenedType = RankedTensorType::get(
        flattenedShape, inputType.getElementType(), inputType.getEncoding());
    if (flattenedType.getEncoding() != outputType.getEncoding() ||
        !tensor::CastOp::areCastCompatible(
            TypeRange{flattenedType}, TypeRange{outputType}))
      return rewriter.notifyMatchFailure(
          flattenOp, "result type is incompatible with the flattened shape");

    Value result = input;
    if (collapsedType.getRank() < rank)
      result = tensor::CollapseShapeOp::create(
          rewriter, loc, collapsedType, result, reassociation);
    if (collapsedType.getRank() < 2) {
      SmallVector<ReassociationIndices, 1> expansion;
      if (collapsedType.getRank() == 1)
        expansion.push_back({0, 1});
      result = tensor::ExpandShapeOp::create(
          rewriter, loc, flattenedType, result, expansion);
    }
    if (flattenedType != outputType)
      result = tensor::CastOp::create(rewriter, loc, outputType, result);
    rewriter.replaceOp(flattenOp, result);
    return success();
  }

private:
  std::string linalgOps;
  bool useLinalgPath;
};

void populateLoweringONNXFlattenOpToLinalgPattern(RewritePatternSet &patterns,
    TypeConverter &typeConverter, MLIRContext *ctx,
    const std::string &linalgOps, bool useLinalgPath) {
  patterns.add<ONNXFlattenOpLoweringToLinalg>(ctx, linalgOps, useLinalgPath);
}
} // namespace onnx_mlir
