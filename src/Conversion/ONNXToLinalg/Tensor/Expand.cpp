/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===--------- Expand.cpp - Lowering Expand Op to Linalg ------------------===//
//
// Copyright 2026 HighTec-EDV Systeme Gmbh Authors.
//
// =============================================================================
//
// This file lowers the ONNX Expand Operator to Linalg dialect.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"

#include "src/Conversion/ONNXToLinalg/ONNXToLinalgCommon.hpp"
#include "src/Dialect/ONNX/DialectBuilder.hpp"
#include "src/Dialect/ONNX/ONNXOps/ShapeHelper.hpp"
#include <cstdint>

using namespace mlir;

namespace onnx_mlir {

struct ONNXExpandOpLoweringToLinalg : public OpRewritePattern<ONNXExpandOp> {
  ONNXExpandOpLoweringToLinalg(
      MLIRContext *ctx, const std::string &linalgOps, bool useLinalgPath)
      : OpRewritePattern<ONNXExpandOp>(ctx), linalgOps(linalgOps),
        useLinalgPath(useLinalgPath) {}

  LogicalResult matchAndRewrite(
      ONNXExpandOp expandOp, PatternRewriter &rewriter) const final {
    if (!shouldConvertToLinalg(
            expandOp.getOperation(), linalgOps, useLinalgPath)) {
      return rewriter.notifyMatchFailure(
          expandOp, "operation not selected for Linalg conversion");
    }

    Location loc = expandOp.getLoc();
    Value input = expandOp.getInput();
    Value requestedShape = expandOp.getShape();
    auto inputType = dyn_cast<RankedTensorType>(input.getType());
    auto outputType =
        dyn_cast<RankedTensorType>(expandOp.getOutput().getType());
    auto requestedShapeType =
        dyn_cast<RankedTensorType>(requestedShape.getType());
    if (!inputType || !outputType || !requestedShapeType)
      return rewriter.notifyMatchFailure(
          expandOp, "expected ranked tensor types");
    if (requestedShapeType.getRank() != 1)
      return rewriter.notifyMatchFailure(
          expandOp, "expected a rank-1 shape tensor");
    if (requestedShapeType.isDynamicDim(0))
      return rewriter.notifyMatchFailure(
          expandOp, "dynamic shape length is not supported");

    IndexExprBuilderForAnalysis analysisIE(loc);
    ONNXExpandOpShapeHelper shapeHelper(
        expandOp.getOperation(), {}, &analysisIE);
    // Keep the inferred dimensions independent of the declared result type.
    shapeHelper.setDimAnalysisMode();
    if (failed(shapeHelper.computeShape()))
      return rewriter.notifyMatchFailure(
          expandOp, "failed to compute the broadcasted output shape");

    int64_t inputRank = inputType.getRank();
    int64_t outputRank = outputType.getRank();
    int64_t requestedRank = requestedShapeType.getDimSize(0);
    if (inputRank > outputRank)
      return rewriter.notifyMatchFailure(
          expandOp, "input rank cannot exceed output rank");
    if (shapeHelper.outputRank != static_cast<uint64_t>(outputRank))
      return rewriter.notifyMatchFailure(
          expandOp, "inferred and declared output ranks do not match");

    const DimsExpr &outputDims = shapeHelper.getOutputDims();
    if (inputType.getElementType() != outputType.getElementType())
      return rewriter.notifyMatchFailure(
          expandOp, "input and result element types must match");

    // The shape helper computes the ONNX result shape independently from the
    // declared result type. Reject inconsistent static dimensions before
    // creating replacement IR.
    for (int64_t axis = 0; axis < outputRank; ++axis) {
      int64_t declaredDim = outputType.getDimSize(axis);
      if (!ShapedType::isDynamic(declaredDim) && outputDims[axis].isLiteral() &&
          outputDims[axis].getLiteral() != declaredDim)
        return rewriter.notifyMatchFailure(
            expandOp, "declared result shape conflicts with inferred shape");
    }

    int64_t inputOffset = outputRank - inputRank;
    int64_t requestedOffset = outputRank - requestedRank;
    SmallVector<int64_t> broadcastedDimensions;
    SmallVector<int64_t> retainedInputAxes;
    SmallVector<int64_t> outputToInputAxis(outputRank, -1);

    // Output dimensions before the right-aligned input are added dimensions.
    for (int64_t outputAxis = 0; outputAxis < inputOffset; ++outputAxis)
      broadcastedDimensions.push_back(outputAxis);

    // linalg.broadcast can only add dimensions. Remove a singleton input
    // dimension when it is expanded and add it back as a broadcast dimension.
    for (int64_t inputAxis = 0; inputAxis < inputRank; ++inputAxis) {
      int64_t outputAxis = inputOffset + inputAxis;
      int64_t inputDim = inputType.getDimSize(inputAxis);

      // A dynamic input dimension can be retained only when the requested
      // dimension is statically known to be one. Otherwise deciding whether it
      // is a broadcast dimension would require a runtime conditional.
      if (ShapedType::isDynamic(inputDim) && outputAxis >= requestedOffset &&
          !shapeHelper.inputsDims[1][outputAxis].isLiteralAndIdenticalTo(1))
        return rewriter.notifyMatchFailure(expandOp,
            "runtime-dependent singleton broadcasting is unsupported");

      bool outputIsOne = outputDims[outputAxis].isLiteralAndIdenticalTo(1);
      if (inputDim == 1 && !outputIsOne) {
        broadcastedDimensions.push_back(outputAxis);
        continue;
      }
      retainedInputAxes.push_back(inputAxis);
      outputToInputAxis[outputAxis] = inputAxis;
    }

    // Retained dimensions must have exactly the same type-level sizes in the
    // input and destination of linalg.broadcast.
    SmallVector<int64_t> broadcastShape(outputType.getShape());
    for (int64_t outputAxis = 0; outputAxis < outputRank; ++outputAxis) {
      int64_t inputAxis = outputToInputAxis[outputAxis];
      if (inputAxis >= 0)
        broadcastShape[outputAxis] = inputType.getDimSize(inputAxis);
      else if (outputDims[outputAxis].isLiteral())
        broadcastShape[outputAxis] = outputDims[outputAxis].getLiteral();
      else if (outputType.isDynamicDim(outputAxis) &&
               outputAxis < requestedOffset)
        return rewriter.notifyMatchFailure(
            expandOp, "cannot materialize a dynamic leading output dimension");
    }
    auto broadcastType = RankedTensorType::get(
        broadcastShape, outputType.getElementType(), outputType.getEncoding());

    Value broadcastInput = input;

    if (retainedInputAxes.size() != static_cast<size_t>(inputRank)) {
      SmallVector<ReassociationIndices> reassociation;
      reassociation.reserve(retainedInputAxes.size());

      for (size_t i = 0; i < retainedInputAxes.size(); ++i) {
        int64_t groupStart = i == 0 ? 0 : retainedInputAxes[i];
        int64_t groupEnd = i + 1 < retainedInputAxes.size()
                               ? retainedInputAxes[i + 1] - 1
                               : inputRank - 1;

        ReassociationIndices group;
        for (int64_t axis = groupStart; axis <= groupEnd; ++axis)
          group.push_back(axis);

        reassociation.push_back(std::move(group));
      }

      broadcastInput =
          tensor::CollapseShapeOp::create(rewriter, loc, input, reassociation);
    }
    SmallVector<Value> dynamicOutputDims;
    dynamicOutputDims.reserve(broadcastType.getNumDynamicDims());
    for (int64_t outputAxis = 0; outputAxis < outputRank; ++outputAxis) {
      if (!broadcastType.isDynamicDim(outputAxis))
        continue;

      int64_t inputAxis = outputToInputAxis[outputAxis];
      if (inputAxis >= 0) {
        dynamicOutputDims.push_back(
            tensor::DimOp::create(rewriter, loc, input, inputAxis));
        continue;
      }

      Value axis = arith::ConstantIndexOp::create(
          rewriter, loc, outputAxis - requestedOffset);
      Value extent = tensor::ExtractOp::create(
          rewriter, loc, requestedShape, ValueRange{axis});
      dynamicOutputDims.push_back(arith::IndexCastOp::create(
          rewriter, loc, rewriter.getIndexType(), extent));
    }

    Value empty = tensor::EmptyOp::create(
        rewriter, loc, broadcastType, dynamicOutputDims);
    auto broadcastOp = linalg::BroadcastOp::create(
        rewriter, loc, broadcastInput, empty, broadcastedDimensions);
    Value result = broadcastOp->getResult(0);
    if (broadcastType != outputType)
      result = tensor::CastOp::create(rewriter, loc, outputType, result);
    rewriter.replaceOp(expandOp, result);

    return success();
  }

private:
  std::string linalgOps;
  bool useLinalgPath;
};

void populateLoweringONNXExpandOpToLinalgPattern(RewritePatternSet &patterns,
    TypeConverter &typeConverter, MLIRContext *ctx,
    const std::string &linalgOps, bool useLinalgPath) {
  patterns.add<ONNXExpandOpLoweringToLinalg>(ctx, linalgOps, useLinalgPath);
}

} // namespace onnx_mlir
