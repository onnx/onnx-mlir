//===------ ConstantOfShape.cpp - Lowering ConstantOfShape to Linalg -----===//
//
// Copyright 2026 HighTec-EDV Systeme Gmbh Authors.
//
// =============================================================================
//
// This file lowers the ONNX ConstantOfShape operator to Linalg dialect.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"

#include <optional>

#include "src/Conversion/ONNXToLinalg/ONNXToLinalgCommon.hpp"
#include "src/Dialect/ONNX/ONNXOps.hpp"

using namespace mlir;

namespace onnx_mlir {

struct ONNXConstantOfShapeOpLoweringToLinalg
    : public OpRewritePattern<ONNXConstantOfShapeOp> {
  ONNXConstantOfShapeOpLoweringToLinalg(
      MLIRContext *ctx, const std::string &linalgOps, bool useLinalgPath)
      : OpRewritePattern<ONNXConstantOfShapeOp>(ctx), linalgOps(linalgOps),
        useLinalgPath(useLinalgPath) {}

  LogicalResult matchAndRewrite(ONNXConstantOfShapeOp constantOfShapeOp,
      PatternRewriter &rewriter) const final {
    if (!shouldConvertToLinalg(constantOfShapeOp, linalgOps, useLinalgPath)) {
      return rewriter.notifyMatchFailure(
          constantOfShapeOp, "operation not selected for Linalg conversion");
    }

    Location loc = constantOfShapeOp.getLoc();
    Value input = constantOfShapeOp.getInput();
    auto inputType = dyn_cast<RankedTensorType>(input.getType());
    auto outputType =
        dyn_cast<RankedTensorType>(constantOfShapeOp.getOutput().getType());

    if (!inputType || !outputType)
      return rewriter.notifyMatchFailure(
          constantOfShapeOp, "expected ranked tensor types");

    if (inputType.getRank() != 1)
      return rewriter.notifyMatchFailure(
          constantOfShapeOp, "expected a one-dimensional shape input");

    if (!inputType.isDynamicDim(0) &&
        inputType.getDimSize(0) != outputType.getRank())
      return rewriter.notifyMatchFailure(
          constantOfShapeOp, "expected shape-inferred output rank");

    Type elementType = outputType.getElementType();
    TypedAttr fillAttr;
    if (std::optional<Attribute> valueAttr = constantOfShapeOp.getValue()) {
      auto elementsAttr = dyn_cast<ElementsAttr>(*valueAttr);
      if (!elementsAttr || elementsAttr.getNumElements() != 1)
        return rewriter.notifyMatchFailure(
            constantOfShapeOp, "expected a one-element value attribute");

      if (elementsAttr.getElementType() != elementType)
        return rewriter.notifyMatchFailure(
            constantOfShapeOp, "value type does not match output element type");

      fillAttr = cast<TypedAttr>(*elementsAttr.getValues<Attribute>().begin());
    } else {
      if (!elementType.isF32())
        return rewriter.notifyMatchFailure(constantOfShapeOp,
            "the default value requires an f32 output element type");
      fillAttr = cast<TypedAttr>(rewriter.getZeroAttr(elementType));
    }

    // Arith requires signless integer constants. Preserve the fill's bits.
    if (auto intType = dyn_cast<IntegerType>(elementType);
        intType && !intType.isSignless()) {
      auto signlessType = rewriter.getIntegerType(intType.getWidth());
      fillAttr = IntegerAttr::get(
          signlessType, cast<IntegerAttr>(fillAttr).getValue());
    }

    SmallVector<Value> dynamicDims;
    for (int64_t axis = 0; axis < outputType.getRank(); ++axis) {
      if (!outputType.isDynamicDim(axis))
        continue;

      Value index = arith::ConstantIndexOp::create(rewriter, loc, axis);
      Value dim =
          tensor::ExtractOp::create(rewriter, loc, input, ValueRange{index});
      dynamicDims.push_back(arith::IndexCastOp::create(
          rewriter, loc, rewriter.getIndexType(), dim));
    }

    Value empty =
        tensor::EmptyOp::create(rewriter, loc, outputType, dynamicDims);
    Value fillValue = arith::ConstantOp::create(rewriter, loc, fillAttr);
    if (fillValue.getType() != elementType)
      fillValue = UnrealizedConversionCastOp::create(
          rewriter, loc, elementType, fillValue)
                      .getResult(0);
    Value result = linalg::FillOp::create(
        rewriter, loc, ValueRange{fillValue}, ValueRange{empty})
                       .getResult(0);

    rewriter.replaceOp(constantOfShapeOp, result);
    return success();
  }

private:
  std::string linalgOps;
  bool useLinalgPath;
};

void populateLoweringONNXConstantOfShapeOpToLinalgPattern(
    RewritePatternSet &patterns, TypeConverter &typeConverter, MLIRContext *ctx,
    const std::string &linalgOps, bool useLinalgPath) {
  patterns.add<ONNXConstantOfShapeOpLoweringToLinalg>(
      ctx, linalgOps, useLinalgPath);
}

} // namespace onnx_mlir
