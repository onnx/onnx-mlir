/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===--- RewriteONNXForZHigh.cpp - Rewrite ONNX ops for ZHigh lowering ----===//
//
// Copyright 2019-2026 The IBM Research Authors.
//
// =============================================================================
//
// This file implements pass for rewriting of ONNX operations to generate
// combination of ONNX and ZHigh operations.
//
// - `ONNXBatchNormalizationInferenceModeOp`
// In this pass, `ONNXBatchNormalizationInferenceModeOp` is converted into
// `ZHigh.BatchNorm`, generating `ONNX.Add`, `ONNX.Sub`, `ONNX.Mul`, `ONNX.Div`,
// and `ONNX.Sqrt` to calculate inputs(`a` and `b`) for `ZHigh.BatchNorm`.
// `ONNXToZHighLoweringPass`(`--convert-onnx-to-zhigh`) is also able to generate
// the ONNX ops, but,they are lowered to ZHigh ops. So, constant
// propagation(`--constprop-onnx`) doesn't work. To enable to work it, this
// separate pass is needed. By using this pass, constant propagation works by
// running it just after this pass.
//
//===----------------------------------------------------------------------===//

#include "src/Accelerators/NNPA/Conversion/ONNXToZHigh/RewriteONNXForZHigh.hpp"
#include "src/Accelerators/NNPA/Compiler/NNPACompilerOptions.hpp"
#include "src/Accelerators/NNPA/Conversion/ONNXToZHigh/ONNXLegalityCheck.hpp"
#include "src/Accelerators/NNPA/Conversion/ONNXToZHigh/ONNXToZHighCommon.hpp"
#include "src/Accelerators/NNPA/Dialect/ZHigh/ZHighOps.hpp"
#include "src/Accelerators/NNPA/Dialect/ZHigh/ZHighOps/OpHelper.hpp"
#include "src/Accelerators/NNPA/Pass/NNPAPasses.hpp"
#include "src/Accelerators/NNPA/Support/NNPALimit.hpp"
#include "src/Conversion/ONNXToKrnl/ONNXToKrnlCommon.hpp"
#include "src/Dialect/ONNX/DialectBuilder.hpp"
#include "src/Dialect/ONNX/ElementsAttr/WideNum.hpp"
#include "src/Dialect/ONNX/ONNXDimAnalysis.hpp"
#include "src/Dialect/ONNX/ONNXOps.hpp"
#include "src/Dialect/ONNX/ONNXOps/OpHelper.hpp"
#include "src/Dialect/ONNX/ONNXOps/ShapeHelper.hpp"
#include "src/Dialect/ONNX/OnnxElementsAttrBuilder.hpp"
#include "src/Dialect/ONNX/Transforms/AttentionToONNXOps.hpp"
#include "src/Dialect/ONNX/Transforms/Decompose.hpp"
#include "src/Support/TypeUtilities.hpp"

#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "rewrite-for-zhigh"

using namespace mlir;

namespace onnx_mlir {

/// Calculate sqrt(var + epsilon) for batchnorm op A.
/// A = scale / sqrt(var + epsilon)
Value getSqrtResultBatchNormA(
    Location loc, PatternRewriter &rewriter, Value var, FloatAttr epsilon) {
  Type elementType = mlir::cast<ShapedType>(var.getType()).getElementType();
  MultiDialectBuilder<OnnxBuilder> create(rewriter, loc);

  // epsilon
  RankedTensorType epsilonType = RankedTensorType::get({1}, elementType);
  DenseElementsAttr epsilonConstAttr =
      DenseElementsAttr::get<float>(epsilonType, epsilon.getValueAsDouble());
  Value epsilonConst = create.onnx.constant(epsilonConstAttr);

  // sqrt(var + epsilon)
  Value var_plus_epsilon = ONNXAddOp::create(rewriter, loc, var, epsilonConst);
  Value sqrtResult =
      ONNXSqrtOp::create(rewriter, loc, var.getType(), var_plus_epsilon);

  return sqrtResult;
}

// Reshape: B1xB2x...xBkxMxN to BxMxN
Value reshapeTo3D(PatternRewriter &rewriter, Location loc, Value val) {
  MultiDialectBuilder<OnnxBuilder> create(rewriter, loc);
  return create.onnx.reshapeToNDim(val, 3, /*collapseMostSignificant*/ true);
}

// Get a value that store the shape of the matmul result.
// When lhsTransposed (resp. rhsTransposed) is true, lhs (resp. rhs) is the
// input of a transpose of its last two dimensions, i.e. the matmul operand is
// lhs^T (resp. rhs^T). Reading the shape from the transpose input rather than
// from the transpose itself lets an original transpose op become dead once the
// pattern using this helper has rewritten the matmul.
Value getMatMulResultShape(PatternRewriter &rewriter, Location loc, Value lhs,
    Value rhs, bool lhsTransposed, bool rhsTransposed) {
  MultiDialectBuilder<OnnxBuilder> create(rewriter, loc);
  int64_t lhsRank = getRank(lhs.getType());
  int64_t rhsRank = getRank(rhs.getType());
  assert((lhsRank >= 2 && rhsRank >= 2) && "Input rank must be >= 2");
  // lhs shape: B1xB2x...xBkxMxN or MxN (B1xB2x...xBkxNxM or NxM if transposed)
  // rhs shape: B1xB2x...xBkxNxP or NxP (B1xB2x...xBkxPxN or PxN if transposed)

  int64_t rank = std::max(lhsRank, rhsRank);
  Type rI64Type = RankedTensorType::get({rank}, rewriter.getI64Type());
  Type lhsRType = RankedTensorType::get({lhsRank}, rewriter.getI64Type());
  Type lhsR1Type = RankedTensorType::get({lhsRank - 1}, rewriter.getI64Type());
  Type lhsR2Type = RankedTensorType::get({lhsRank - 2}, rewriter.getI64Type());
  Type rhsRType = RankedTensorType::get({rhsRank}, rewriter.getI64Type());
  Type rhsR2Type = RankedTensorType::get({rhsRank - 2}, rewriter.getI64Type());
  Type oneI64Type = RankedTensorType::get({1}, rewriter.getI64Type());

  Value lhsShape = create.onnx.shape(lhsRType, lhs);
  Value rhsShape = create.onnx.shape(rhsRType, rhs);

  Value zero = create.onnx.constantInt64({0});
  Value one = create.onnx.constantInt64({1});
  Value lhsR1Const = create.onnx.constantInt64({lhsRank - 1});
  Value lhsR2Const = create.onnx.constantInt64({lhsRank - 2});

  // M is at lhsRank-2 (lhsRank-1 if lhs is transposed) in lhs shape, and P is
  // at rhsRank-1 (rhsRank-2 if rhs is transposed) in rhs shape.
  int64_t mIdx = lhsTransposed ? lhsRank - 1 : lhsRank - 2;
  int64_t pIdx = rhsTransposed ? rhsRank - 2 : rhsRank - 1;
  Value pVal =
      create.onnx.slice(oneI64Type, rhsShape, create.onnx.constantInt64({pIdx}),
          create.onnx.constantInt64({pIdx + 1}), zero, one);

  // if lhsRank >= rhsRank:
  //   - get B1xB2x...xBkxM from lhs shape, then append P from rhs shape.
  // else
  //   - get B1xB2x...xBk from rhs shape, then append M from lhs and append P
  //   from rhs shape.
  Value shapeVal;
  if (lhsRank >= rhsRank && !lhsTransposed) {
    Value bmVal =
        create.onnx.slice(lhsR1Type, lhsShape, zero, lhsR1Const, zero, one);
    shapeVal = create.onnx.concat(rI64Type, ValueRange({bmVal, pVal}), 0);
  } else {
    // B1xB2x...xBk is not contiguous with M in a transposed lhs, so it is
    // sliced separately.
    Value bVal = (lhsRank >= rhsRank)
                     ? create.onnx.slice(
                           lhsR2Type, lhsShape, zero, lhsR2Const, zero, one)
                     : create.onnx.slice(rhsR2Type, rhsShape, zero,
                           create.onnx.constantInt64({rhsRank - 2}), zero, one);
    Value mVal = create.onnx.slice(oneI64Type, lhsShape,
        create.onnx.constantInt64({mIdx}),
        create.onnx.constantInt64({mIdx + 1}), zero, one);
    shapeVal = create.onnx.concat(rI64Type, ValueRange({bVal, mVal, pVal}), 0);
  }
  return shapeVal;
}

// Get result type of matmul.
Type getMatMulResultType(
    PatternRewriter &rewriter, Location loc, Value lhs, Value rhs) {
  Type elementType = getElementType(lhs.getType());
  int64_t lhsRank = getRank(lhs.getType());
  int64_t rhsRank = getRank(rhs.getType());
  assert((lhsRank >= 2 && rhsRank >= 2) && "Input rank must be >= 2");
  // lhs shape: B1xB2x...xBkxMxN or MxN
  // rhs shape: B1xB2x...xBkxNxP or NxP

  int64_t rank = std::max(lhsRank, rhsRank);
  ArrayRef<int64_t> lhsShape = getShape(lhs.getType());
  ArrayRef<int64_t> rhsShape = getShape(rhs.getType());

  // if lhsRank >= rhsRank:
  //   - get B1xB2x...xBkxM from lhs shape, then append P from rhs shape.
  // else
  //   - get B1xB2x...xBk from rhs shape, then append M from lhs and append P
  //   from rhs shape.
  if (lhsRank >= rhsRank) {
    SmallVector<int64_t, 4> resultShape(lhsShape.begin(), lhsShape.end());
    resultShape[rank - 1] = rhsShape[rhsRank - 1];
    return RankedTensorType::get(resultShape, elementType);
  }

  SmallVector<int64_t, 4> resultShape(rhsShape.begin(), rhsShape.end());
  resultShape[rank - 2] = lhsShape[lhsRank - 2];
  resultShape[rank - 1] = rhsShape[rhsRank - 1];
  return RankedTensorType::get(resultShape, elementType);
}

// Get result type of transpose.
Type getTransposeResultType(
    PatternRewriter &rewriter, Location loc, Value input, ArrayAttr permAttr) {
  Type elementType = getElementType(input.getType());
  int64_t rank = getRank(input.getType());
  assert((rank >= 2) && "Input rank must be >= 2");
  assert(static_cast<int64_t>(permAttr.size()) == rank &&
         "Permutation attribute size is not equal to the input rank");

  ArrayRef<int64_t> shape = getShape(input.getType());
  SmallVector<int64_t, 4> resultShape;
  for (int64_t i = 0; i < rank; ++i) {
    int64_t ind = dyn_cast<IntegerAttr>(permAttr[i]).getInt();
    resultShape.emplace_back(shape[ind]);
  }
  return RankedTensorType::get(resultShape, elementType);
}

/// Check if A is unidirectionally broadcastable to B, e.g.
/// A: [256], B: [128x256]
/// A: [1], B: [128x256]
/// More info about unidirectional broadcasting:
/// https://github.com/onnx/onnx/blob/main/docs/Broadcasting.md
/// Note: being different from ONNX broadcasting, we return false if A and B
/// have exactly the same static shape.
bool isUniBroadcatableFirstToSecond(Value A, Value B) {
  if (!hasStaticShape(A.getType()) || !hasStaticShape(B.getType()))
    return false;
  ArrayRef<int64_t> aDims = getShape(A.getType());
  ArrayRef<int64_t> bDims = getShape(B.getType());
  // A and B have exactly the same static shape.
  if (aDims == bDims)
    return false;
  // aDims size > bDims size: not unidirectional broadcasting from A to B, but B
  // to A.
  if (aDims.size() > bDims.size())
    return false;
  // Pre-pad A's shape with dims 1 so that two shapes have the same size.
  SmallVector<int64_t> paddedADims(bDims.size(), 1);
  for (unsigned i = 0; i < aDims.size(); ++i)
    paddedADims[i + bDims.size() - aDims.size()] = aDims[i];
  // Check unidirectional broadcasting.
  return llvm::all_of(llvm::zip(paddedADims, bDims), [](auto v) {
    return ((std::get<0>(v) == 1 && std::get<1>(v) != 1) ||
            (std::get<0>(v) == std::get<1>(v)));
  });
}

/// Check a value is defined by ONNXConstantOp or not.
bool isDefinedByONNXConstantOp(Value v) {
  return isa_and_present<ONNXConstantOp>(v.getDefiningOp());
}

//
// Check if pads can be inferenced for ONNXConv op.
//
bool canInferencePadsForNNPAConv(ONNXConvOp op) {
  ONNXConvOpShapeHelper shapeHelper(op.getOperation(), {});
  shapeHelper.computeShapeAndAssertOnFailure();
  RankedTensorType inputType =
      mlir::cast<RankedTensorType>(op.getX().getType());
  ArrayRef<int64_t> inputShape = inputType.getShape();
  // dimension of inferenced pads should be 4D
  if (shapeHelper.pads.size() != 4)
    return false;
  // all dimensions of pad should be literal
  if (llvm::any_of(
          shapeHelper.pads, [](IndexExpr val) { return !val.isLiteral(); }))
    return false;
  // auto_pad should not be "VALID"
  if (op.getAutoPad().equals_insensitive("VALID"))
    return false;
  // image dimensions of input shape should be static
  if ((inputShape[2] == ShapedType::kDynamic) ||
      (inputShape[3] == ShapedType::kDynamic))
    return false;
  return true;
}

// Create an ArrayAttr of IntegerAttr(s) of zero values.
// This function is used for padding attribute in Conv.
ArrayAttr getPadsForNNPAConv(PatternRewriter &rewriter, Value ret) {
  ONNXConvOp op = mlir::dyn_cast<ONNXConvOp>(ret.getDefiningOp());
  ONNXConvOpShapeHelper shapeHelper(op.getOperation(), {});
  shapeHelper.computeShapeAndAssertOnFailure();
  SmallVector<int64_t, 4> vals;
  IndexExpr::getShape(shapeHelper.pads, vals);
  return rewriter.getI64ArrayAttr(vals);
}

// Pad a ArrayAttr with zeros.
//
// pads = [B1, B2, ... Bk, E1, E2, ..., Ek]
//
// becomes:
//
// pads = [0,... 0, B1, B2, ... Bk, 0,... 0, E1, E2, ..., Ek]
//         |_____|                  |_____|
//                 nZeros                    nZeros
//
// This function is used for padding attribute in Conv.
DenseElementsAttr insertZerosForNonPaddedDims(
    PatternRewriter &rewriter, ArrayAttr origAttrs, int extensionLength) {
  int nDims = static_cast<int>(origAttrs.getValue().size()) / 2;
  int nElements = (nDims + extensionLength) * 2;
  SmallVector<int64_t, 4> pads(nElements, 0);
  for (int i = 0; i < nDims; ++i) {
    int64_t beginPad =
        mlir::cast<IntegerAttr>(origAttrs.getValue()[i]).getInt();
    int64_t endPad =
        mlir::cast<IntegerAttr>(origAttrs.getValue()[nDims + i]).getInt();
    pads[i + extensionLength] = beginPad;
    pads[nDims + extensionLength + i + extensionLength] = endPad;
  }
  return rewriter.getI64TensorAttr(llvm::ArrayRef(pads));
}

DenseElementsAttr createDenseFloatAttrOfValue(
    PatternRewriter &rewriter, Value origValue, float constantValue) {
  Type elementType =
      mlir::cast<TensorType>(origValue.getType()).getElementType();
  SmallVector<float, 1> wrapper(1, 0);
  wrapper[0] = constantValue;
  return DenseElementsAttr::get(
      RankedTensorType::get({}, elementType), llvm::ArrayRef(wrapper));
}

// Create an ArrayAttr of IntegerAttr(s) of zero values.
// This function is used for padding attribute in Conv.
ArrayAttr createArrayAttrOfZeros(
    PatternRewriter &rewriter, ArrayAttr origAttrs) {
  int nElements = origAttrs.getValue().size();
  SmallVector<int64_t, 4> vals(nElements, 0);
  return rewriter.getI64ArrayAttr(vals);
}

// Create Type for Padded input
Type CreatePaddedXType(Value x, ArrayAttr pads) {
  RankedTensorType inputType = mlir::cast<RankedTensorType>(x.getType());
  ArrayRef<int64_t> inputShape = inputType.getShape();
  Type elementType = inputType.getElementType();
  SmallVector<int64_t, 4> paddingShape(4, 0);
  if (pads) {
    for (int i = 0; i < 4; i++) {
      paddingShape[i] = mlir::cast<IntegerAttr>(pads.getValue()[i]).getInt();
    }
  }
  SmallVector<int64_t, 4> paddedShape = {inputShape[0], inputShape[1],
      inputShape[2] + paddingShape[0] + paddingShape[2],
      inputShape[3] + paddingShape[1] + paddingShape[3]};
  Type paddedType = RankedTensorType::get(paddedShape, elementType);
  return paddedType;
}

// Check that the permutation array is to permute the last two dimensions only.
bool isLastTwoDimsPerm(ArrayAttr permAttr) {
  int64_t size = permAttr.size();
  assert(size >= 2 && "Permutation array must have at least two values");
  // First dimensions are unchanged, so the indices are 0, 1, 2, etc.
  if (size > 2) {
    for (int64_t i = 0; i < size - 2; ++i) {
      auto v = dyn_cast<IntegerAttr>(permAttr[i]);
      if (!v)
        return false;
      if (v.getInt() != i)
        return false;
    }
  }
  // Last two dimensions are permuted.
  auto last_dim = dyn_cast<IntegerAttr>(permAttr[size - 1]);
  auto last_second_dim = dyn_cast<IntegerAttr>(permAttr[size - 2]);
  if (!last_dim || !last_second_dim)
    return false;
  return ((last_dim.getInt() == size - 2) &&
          (last_second_dim.getInt() == size - 1));
}

// Check that the permutation array can be split into a permutation that keeps
// the last dimension in place followed by a permutation of the last two
// dimensions only, i.e. that the input's last dimension becomes the
// second-to-last one. A permutation of the last two dimensions only is
// excluded, as there is nothing to split.
//
// For example, perm = [0, 2, 3, 1] is [0, 2, 1, 3] followed by [0, 1, 3, 2].
bool isSplittableIntoLastTwoDimsPerm(ArrayAttr permAttr) {
  int64_t size = permAttr.size();
  if (size < 3)
    return false;
  auto last_second_dim = dyn_cast<IntegerAttr>(permAttr[size - 2]);
  if (!last_second_dim || last_second_dim.getInt() != size - 1)
    return false;
  return !isLastTwoDimsPerm(permAttr);
}

// Given a permutation array satisfying isSplittableIntoLastTwoDimsPerm, return
// the permutation that keeps the last dimension in place, namely the original
// one with its last two values swapped.
ArrayAttr getKeepLastDimPerm(PatternRewriter &rewriter, ArrayAttr permAttr) {
  int64_t size = permAttr.size();
  SmallVector<int64_t, 4> perm;
  for (int64_t i = 0; i < size; ++i)
    perm.emplace_back(mlir::cast<IntegerAttr>(permAttr[i]).getInt());
  std::swap(perm[size - 2], perm[size - 1]);
  return rewriter.getI64ArrayAttr(perm);
}

// Check that neither N nor M of the N-D matmul (...xNxK) * (...xKxM) is a
// static dimension exceeding the NNPA limitation for the 3-D matmul it is
// rewritten into. A 3-D matmul exceeding it would be split by
// SplitLargeMatMulPattern into sub-matmuls whose inputs are no longer a
// transpose, which defeats a transpose-matmul rewrite.
bool hasNoMatMulDimExceedingNNPALimit(Value A, Value B) {
  ArrayRef<int64_t> aShape = getShape(A.getType());
  ArrayRef<int64_t> bShape = getShape(B.getType());
  int64_t N = aShape[aShape.size() - 2];
  int64_t M = bShape[bShape.size() - 1];
  return !(N != ShapedType::kDynamic && N > NNPAGetMaxForDim(1, 3)) &&
         !(M != ShapedType::kDynamic && M > NNPAGetMaxForDim(2, 3));
}

/// This pattern is to split a large MatMul into smaller ones that fit into
/// NNPA. Given (NxK) * (K*M), the pattern considers dimensions N and/or M to
/// split, if N and/or M is greater than NNPAGetMaxForDim (MDIS).
/// For example, given A(NxK) * B(KxM), we will split A and B as follows.
// clang-format off
///
///                   K                            MDIS        MDIS    M-2*MDIS
///           <----------------------->        <----------><----------><----->
///           +------------------------+       +-----------+-----------+-----+
///         ^ |                        |     ^ |           |           |     |
///    MDIS | |                        |     | |           |           |     |
///         | |       A1               |     | |           |           |     |
///         v |                        |   K | |  B1       |  B2       |  B3 |
///           +------------------------+     | |           |           |     |
///         ^ |       A2               |     | |           |           |     |
///  N-MDIS | |                        |     v |           |           |     |
///         v +------------------------+       +-----------+-----------+-----+
///
/// Then,
/// - for A1, do (A1 * B1), (A1 * B2), (A1 * B3), and concat the results to get (A1*B)
/// - for A2, do (A2 * B1), (A2 * B2), (A2 * B3), and concat the results to get (A2*B)
/// - finally, concat (A1*B) and (A2*B) to get (A*B)
///
///
// clang-format on
//
/// Tensors are splitted into chunks of the equal size of MDIS, except the last
/// chunk.
class SplitLargeMatMulPattern : public OpRewritePattern<ONNXMatMulOp> {
public:
  using OpRewritePattern<ONNXMatMulOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(
      ONNXMatMulOp matmulOp, PatternRewriter &rewriter) const override {
    // Expect N or M exceeds NNPA limitation.
    bool nExceeded = false;
    bool mExceeded = false;
    if (!canBeRewritten(matmulOp, nExceeded, mExceeded))
      return failure();

    // Rewrite
    Location loc = matmulOp.getLoc();
    Operation *op = matmulOp.getOperation();
    Value A = matmulOp.getA(); // NxK
    Value B = matmulOp.getB(); // KxM

    Type aType = A.getType();
    Type bType = B.getType();
    Type outputType = matmulOp.getY().getType();
    int64_t aRank = getRank(aType);
    int64_t bRank = getRank(bType);
    int64_t outputRank = getRank(outputType);
    ArrayRef<int64_t> outputShape = getShape(outputType);
    Type elementType = getElementType(bType);
    auto unrankedType = UnrankedTensorType::get(elementType);

    MultiDialectBuilder<OnnxBuilder> create(rewriter, loc);
    ValueRange subAs(A), subBs(B);
    if (nExceeded) {
      // Split A along the dimension N.
      subAs = splitAlongAxis(create, A, aRank - 2);
    }
    if (mExceeded) {
      // Split B along the dimension M.
      subBs = splitAlongAxis(create, B, bRank - 1);
    }
    // Emit sub matrix multiplication.
    SmallVector<Value> resSubAs;
    for (Value a : subAs) {
      ArrayRef<int64_t> subAShape = getShape(a.getType());
      // For each matrix along dimension N, do MatMul for sub matrices along
      // dimension M.
      SmallVector<Value> subMatrices;
      for (Value b : subBs) {
        Value sm = create.onnx.matmul(unrankedType, a, b, false);
        subMatrices.emplace_back(sm);
      }
      Value res = subMatrices[0];
      if (subMatrices.size() > 1) {
        // Concat sub results along dimension M of B.
        SmallVector<int64_t> concatShape(outputShape);
        concatShape[outputRank - 2] = subAShape[aRank - 2];
        Type concatTy = RankedTensorType::get(concatShape, elementType);
        res = create.onnx.concat(concatTy, subMatrices, outputRank - 1);
      }
      resSubAs.emplace_back(res);
    }
    Value res = resSubAs[0];
    if (resSubAs.size() > 1)
      // Concat sub results along dimension N of A.
      res = create.onnx.concat(outputType, resSubAs, outputRank - 2);

    rewriter.replaceOp(op, res);
    return success();
  }

  static bool canBeRewritten(
      ONNXMatMulOp matmulOp, bool &nExceeded, bool &mExceeded) {
    Value A = matmulOp.getA(); // NxK
    Value B = matmulOp.getB(); // KxM

    Type aType = A.getType();
    Type bType = B.getType();
    int64_t aRank = getRank(aType);
    int64_t bRank = getRank(bType);
    ArrayRef<int64_t> aShape = getShape(aType);
    ArrayRef<int64_t> bShape = getShape(bType);

    // Expect 2D or 3D input.
    if (!((aRank == 2 || aRank == 3) && (bRank == 2 || bRank == 3)))
      return false;

    // Expect N or M exceeds NNPA limitation.
    int64_t N = aShape[aRank - 2];
    int64_t M = bShape[bRank - 1];
    nExceeded = N > NNPAGetMaxForDim(aRank - 2, aRank);
    mExceeded = M > NNPAGetMaxForDim(bRank - 1, bRank);
    if (!(nExceeded || mExceeded))
      return false;

    return true;
  }
};

class ExpandAddConstantPattern : public OpRewritePattern<ONNXAddOp> {
public:
  using OpRewritePattern<ONNXAddOp>::OpRewritePattern;

  /*
    If add does not have a matmul input, check constant to be uni-broadcastable
    to the non-constant term.

    If add has a matmul input, check for these patterns.

    Arch 14
    type: input_a	input_b	input_c -> result
    unstacked: ZDNN_2D(m,n)  ZDNN_2D(n,p) ZDNN_1D(p) -> ZDNN_2D(m,p)
    bcast23: ZDNN_3DS(s,m,n) ZDNN_2D(n,p) ZDNN_1D(p) -> ZDNN_3DS(s,m,p)
    stacked: ZDNN_3DS(s,m,n) ZDNN_3DS(s,n,p) ZDNN_2DS(p) -> ZDNN_3DS(s,m,p)
      => ZDNN_3DS(s,m,n) ZDNN_3DS(s,n,p) ZDNN_2DS(s, 1, p) -> ZDNN_3DS(s,m,p)


    Arch 15: Arch 14 plus patterns below,
    bcast1: ZDNN_2D(m,n) ZDNN_3DS(s,n,p) ZDNN_2DS(p) -> ZDNN_3DS(s,m,p)
      => ZDNN_2D(m,n) ZDNN_3DS(s,n,p) ZDNN_2DS(s,1,p) -> ZDNN_3DS(s,m,p)

    staked and bcast1: Hardware need 2DS(s, p). To make broadcast legal, have to
    add a "1" in between the s and the p. If we have only a (p), it works too
    when we expand the added constant to s replicas of (p) to become (s, 1 p).
    Hardware op will eventually get (s, p).
  */
  LogicalResult matchAndRewrite(
      ONNXAddOp addOp, PatternRewriter &rewriter) const override {
    // For the moment, requires constant shapes for B.
    if (!hasStaticShape(addOp.getB().getType())) {
      return failure();
    }

    // Try first matmul case, then add only.
    if (processMatMulAddCase(addOp, rewriter) ||
        processAddOnlyCase(addOp, rewriter))
      return success();
    return failure();
  }

  bool processMatMulAddCase(ONNXAddOp addOp, PatternRewriter &rewriter) const {
    Value matMulVal, constVal;
    bool mayFuseMatMulAdd = areDefinedBy<ONNXMatMulOp, ONNXConstantOp>(
        addOp.getA(), addOp.getB(), matMulVal, constVal);
    if (!mayFuseMatMulAdd)
      return false;

    ONNXConstantOp constOp = constVal.getDefiningOp<ONNXConstantOp>();
    ONNXMatMulOp matMulOp = matMulVal.getDefiningOp<ONNXMatMulOp>();
    assert(constOp && matMulOp && "expected defined ops here");
    // Because we have static shape, ranked tensor must be present.
    auto m1Type = mlir::cast<RankedTensorType>(matMulOp.getA().getType());
    auto m2Type = mlir::cast<RankedTensorType>(matMulOp.getB().getType());
    auto cType = mlir::cast<RankedTensorType>(constOp.getResult().getType());
    int64_t m1Rank = m1Type.getRank();
    int64_t m2Rank = m2Type.getRank();
    int64_t cRank = cType.getRank();
    ArrayRef<int64_t> cShape =
        cType.getShape(); // Used to check 1 in [s, 1, p].

    int64_t cDesiredRank = -1; // Signal undefined.
    bool includeArch15 = isCompatibleWithNNPALevel(NNPALevel::M15);
    if (m1Rank == 2 && m2Rank == 2) {
      // Unstacked.
      if (cRank == 1)
        return true; // Constant has already the right rank, all good.
      // Otherwise, failure for unstack.
      return false;
    } else if (m1Rank == 3 && m2Rank == 3) {
      // Stacked.
      if (cRank == 3 && cShape[1] == 1)
        // Constant has already the right (expanded) c rank, all good.
        return true;
      if (cRank == 2 || cRank > 3)
        // cRank is not an expanded 2D rank, or too big: not the right pattern.
        return false;
      // cRank is 1, needs to grow to 3.
      cDesiredRank = 3;
    } else if (includeArch15 && m1Rank == 2 && m2Rank == 3) {
      // Bcast1, arch 15 only.
      if (cRank == 3 && cShape[1] == 1)
        // Constant has already the right (expanded) c rank, all good.
        return true;
      if (cRank == 2 || cRank > 3)
        // cRank is not an expanded 2D rank, or too big: not the right pattern.
        return false;
      // cRank is 1, needs to grow to 3.
      cDesiredRank = 3;
    } else if (m1Rank == 3 && m2Rank == 2) {
      // Bcast23.
      if (cRank == 1)
        return true; // Constant has already the right rank, all good.
      // Otherwise bcast23 failure.
      return false;
    } else {
      // Not one of the 4 acceptable pattern for fused multiply add
      return false;
    }
    // Check assumption: should come here only if c rank is 1 to be expanded
    // to 3, from Stacked or BCast1.
    assert(cRank == 1 && cDesiredRank == 3 &&
           "only rank combination that should reach here");
    // The output of the matMul and add operations have the same shape here
    // (since const rank < matmul rank). We avoid taking shape from the
    // original add op as that op will be replaced.
    assert(m2Rank == 3 && "only from stacked or BCast1");
    ArrayRef<int64_t> m2Dims = getShape(m2Type);
    // Generate computations with resized constants.
    MultiDialectBuilder<OnnxBuilder> create(rewriter, addOp.getLoc());
    Value shape = create.onnx.shape(matMulOp.getB(), {0, 2}, {1});
    Type elementType = m2Type.getElementType();
    Type constType =
        RankedTensorType::get({m2Dims[0], 1, m2Dims[2]}, elementType);
    Value expandedConst = create.onnx.expand(constType, constVal, shape);
    Value newAdd = create.onnx.add(matMulVal, expandedConst);
    rewriter.replaceOp(addOp.getOperation(), newAdd);
    return true;
  }

  bool processAddOnlyCase(ONNXAddOp addOp, PatternRewriter &rewriter) const {
    /* Mimic the former rule. Can assume constant in the B position due to
       canonicalization rules for this optimization.

       def expandConstantOperandForAddOp2: Pat<
       (ONNXAddOp $x, (ONNXConstantOp:$c $_, $_, $_, $_, $_, $_, $_, $_)),
       (ONNXAddOp $x, (ONNXExpandOp $c,
                                    (CreateShapeOp $x),
                                    (returnType $x))),
       [(IsUniBroadcastingFromFirstToSecond $c, $x)]
     >;
    */
    Operation *constOp;
    Value constVal, inputVal;
    bool isAddConst = operandOfOpDefinedBy<ONNXConstantOp>(
        constOp, addOp.getOperation(), inputVal, constVal, 1);
    if (!isAddConst)
      return false;
    if (!isUniBroadcatableFirstToSecond(constVal, addOp.getResult()))
      return false;
    // Emit the new add with expanded value.
    MultiDialectBuilder<OnnxBuilder> create(rewriter, addOp.getLoc());
    ArrayRef<int64_t> resDims = getShape(inputVal.getType());
    Value shape = create.onnx.shape(inputVal);
    Type elementType =
        mlir::cast<RankedTensorType>(constVal.getType()).getElementType();
    Type constType = RankedTensorType::get(resDims, elementType);
    Value expandedConst = create.onnx.expand(constType, constVal, shape);
    Value newAdd = create.onnx.add(inputVal, expandedConst);
    rewriter.replaceOp(addOp.getOperation(), newAdd);
    return true;
  }
};

// Lower the AttentionOp into MatMul, Softmax and etc.
// This lowering is needed when AttentionOp is not supported by zdnnx.
// The decomposition itself is shared with the ONNXToKrnl lowering (see
// src/Dialect/ONNX/ONNXOps/AttentionToONNXOps.cpp); this pattern just
// supplies a plain PatternRewriter (tensor is kept, not rewritten to
// memref, unlike the ONNXToKrnl OpConversionPattern).
struct AttentionForZHighPattern : public OpRewritePattern<ONNXAttentionOp> {
  using OpRewritePattern<ONNXAttentionOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(
      ONNXAttentionOp attentionOp, PatternRewriter &rewriter) const override {
    return lowerONNXAttentionOp(attentionOp, attentionOp.getQ(),
        attentionOp.getK(), attentionOp.getV(), attentionOp.getAttnMask(),
        attentionOp.getPastKey(), attentionOp.getPastValue(),
        attentionOp.getNonpadKvSeqlen(), rewriter);
  }
};

/// This pattern is to replace `C = add/sub(A, B)` by `A` when B is a zero
/// defined by Expand of scalar constant and C's shape is the same as A's
/// shape. In other words, the output does not depend on the second operand.
/// This pattern is similar to Add/SubZerosOnRhs in ConstProp.td but allows
/// dynamic shape.
template <typename OP_TYPE>
class AddSubWithRHSZeroExpandPattern : public OpRewritePattern<OP_TYPE> {
public:
  DimAnalysis *dimAnalysis;

  AddSubWithRHSZeroExpandPattern(MLIRContext *context, DimAnalysis *dimAnalysis)
      : OpRewritePattern<OP_TYPE>(context, 1001), dimAnalysis(dimAnalysis) {}

  LogicalResult matchAndRewrite(
      OP_TYPE binaryOp, PatternRewriter &rewriter) const override {
    // Match
    if (!canBeRewritten(binaryOp, dimAnalysis))
      return failure();
    // Rewrite
    rewriter.replaceOp(binaryOp.getOperation(), {binaryOp.getA()});
    return success();
  }

  static bool canBeRewritten(OP_TYPE binaryOp, const DimAnalysis *dimAnalysis) {
    Value A = binaryOp.getA();
    Value B = binaryOp.getB();
    Value C = binaryOp.getC();

    // Match
    // C's shape is the same as A'shape.
    if (!dimAnalysis->sameShape(A, C))
      return false;
    // B is a zero defined by Expand.
    if (isa<BlockArgument>(B))
      return false;
    bool BIsZero = false;
    if (auto expandOp = mlir::dyn_cast<ONNXExpandOp>(B.getDefiningOp())) {
      Value input = expandOp.getInput();
      if (isDenseONNXConstant(input)) {
        // Expand's input is 0?
        ElementsAttr constElements = getElementAttributeFromONNXValue(input);
        Type elemType = constElements.getElementType();
        if (!elemType.isInteger(1)) { // Booleans are not supported.
          WideNum zeroWN = wideZeroDispatch(elemType, [](auto wideZero) {
            using cpptype = decltype(wideZero);
            constexpr BType TAG = toBType<cpptype>;
            return WideNum::widen<TAG>(static_cast<cpptype>(0.0));
          });
          BIsZero = ElementsAttrBuilder::allEqual(constElements, zeroWN);
        }
      }
    }
    return BIsZero;
  }
};

/// Pattern to rewrite 4D Add to 3D by eliminating unnecessary reshapes.
/// Matches: Reshape(3D->4D) -> [Mul] -> Add -> Reshape(4D->3D)
/// Rewrites to: [Mul] -> Add on 3D tensors directly. Mul is optional.
class Rewrite4DAddTo3DPattern : public OpRewritePattern<ONNXReshapeOp> {
public:
  DimAnalysis *dimAnalysis;

  Rewrite4DAddTo3DPattern(MLIRContext *context, DimAnalysis *dimAnalysis)
      : OpRewritePattern<ONNXReshapeOp>(context, 1001),
        dimAnalysis(dimAnalysis) {}

  LogicalResult matchAndRewrite(
      ONNXReshapeOp reshape3Op, PatternRewriter &rewriter) const override {
    if (!canBeRewritten(reshape3Op, dimAnalysis))
      return failure();
    return applyTransformation(reshape3Op, rewriter);
  }

  // Static helper for pattern matching.
  // NOTE: Must be public to be called from addDynamicallyLegalOpFor lambda.
  static bool canBeRewritten(
      ONNXReshapeOp reshape3Op, const DimAnalysis *dimAnalysis) {
    // Check if this is a 4D -> 3D reshape.
    Value input4D = reshape3Op.getData();
    if (getRank(input4D.getType()) != 4 ||
        getRank(reshape3Op.getReshaped().getType()) != 3)
      return false;

    // Input must be from an Add operation (not a function argument).
    if (isa<BlockArgument>(input4D))
      return false;
    auto addOp = dyn_cast<ONNXAddOp>(input4D.getDefiningOp());
    if (!addOp)
      return false;

    // Add operation is NOT broadcasting.
    Value addOperand1 = addOp.getA();
    Value addOperand2 = addOp.getB();
    if (!dimAnalysis->sameShape(addOperand1, addOperand2))
      return false;

    // Helper lambda to look through optional Mul to find Reshape or 4D tensor.
    auto lookThroughMul = [&dimAnalysis, &addOp](Value operand) -> Value {
      if (isa<BlockArgument>(operand) || !operand.getDefiningOp())
        return operand;

      // Check if operand is from Mul.
      if (auto mulOp = dyn_cast<ONNXMulOp>(operand.getDefiningOp())) {
        // Mul operation should not be broadcasting.
        if (!dimAnalysis->sameShape(mulOp.getA(), mulOp.getB()))
          return operand; // Don't look through broadcasting Mul.

        // Validate Mul result usage: only by the Add operation and Dim
        // operations.
        Value mulResult = mulOp.getResult();
        for (Operation *user : mulResult.getUsers()) {
          if (user == addOp.getOperation())
            continue;
          if (!isa<ONNXDimOp>(user))
            return operand; // Mul has other users, don't look through.
        }

        // Look through Mul to find Reshape - prefer Reshape operand.
        // If neither operand is a Reshape, fall through and return the
        // original operand (the Mul result). The caller's validation will
        // then treat it as a plain 4D tensor and reject if no Reshape exists
        // on the other Add operand.
        Value mulA = mulOp.getA();
        Value mulB = mulOp.getB();

        if (!isa<BlockArgument>(mulA) && mulA.getDefiningOp() &&
            isa<ONNXReshapeOp>(mulA.getDefiningOp())) {
          return mulA;
        } else if (!isa<BlockArgument>(mulB) && mulB.getDefiningOp() &&
                   isa<ONNXReshapeOp>(mulB.getDefiningOp())) {
          return mulB;
        }
      }
      return operand;
    };

    // Look through optional Mul operations to find Reshape.
    Value reshapeOrTensor1 = lookThroughMul(addOperand1);
    Value reshapeOrTensor2 = lookThroughMul(addOperand2);

    // Validate Add result usage: only by this reshape and Dim operations.
    bool hasReshapeUse = false;
    for (Operation *user : input4D.getUsers()) {
      if (auto reshapeUser = dyn_cast<ONNXReshapeOp>(user)) {
        if (reshapeUser == reshape3Op.getOperation()) {
          hasReshapeUse = true;
          continue;
        }
      }
      if (!isa<ONNXDimOp>(user))
        return false;
    }
    if (!hasReshapeUse)
      return false;

    // Validate Add's inputs: from reshape 3D->4D (possibly through Mul).
    // Identify reshape operations for Add operands (after looking through Mul).
    ONNXReshapeOp reshape1Op =
        !isa<BlockArgument>(reshapeOrTensor1) &&
                reshapeOrTensor1.getDefiningOp()
            ? dyn_cast<ONNXReshapeOp>(reshapeOrTensor1.getDefiningOp())
            : nullptr;
    ONNXReshapeOp reshape2Op =
        !isa<BlockArgument>(reshapeOrTensor2) &&
                reshapeOrTensor2.getDefiningOp()
            ? dyn_cast<ONNXReshapeOp>(reshapeOrTensor2.getDefiningOp())
            : nullptr;

    // At least one operand must be a 3D->4D reshape.
    if (!reshape1Op && !reshape2Op)
      return false;

    // Validate operand ranks: either both 3D or one 3D and one 4D.
    int64_t rank1 = reshape1Op ? getRank(reshape1Op.getData().getType())
                               : getRank(reshapeOrTensor1.getType());
    int64_t rank2 = reshape2Op ? getRank(reshape2Op.getData().getType())
                               : getRank(reshapeOrTensor2.getType());
    if (!((rank1 == 3 && rank2 == 3) || (rank1 == 3 && rank2 == 4) ||
            (rank1 == 4 && rank2 == 3)))
      return false;

    // For Case A (both 3D): validate output shape matches using DimAnalysis.
    if (rank1 == 3 && rank2 == 3 && dimAnalysis) {
      Value input3D_1 = reshape1Op.getData();
      Value input3D_2 = reshape2Op.getData();
      if (!dimAnalysis->sameShape(input3D_1, reshape3Op.getReshaped()) ||
          !dimAnalysis->sameShape(input3D_2, reshape3Op.getReshaped()))
        return false;
    }

    return true;
  }

private:
  // Apply the transformation.
  LogicalResult applyTransformation(
      ONNXReshapeOp reshape3Op, PatternRewriter &rewriter) const {
    Location loc = reshape3Op.getLoc();
    MultiDialectBuilder<OnnxBuilder> create(rewriter, loc);

    // Get operations.
    Value input4D = reshape3Op.getData();
    auto addOp = cast<ONNXAddOp>(input4D.getDefiningOp());
    Value addOperand1 = addOp.getA();
    Value addOperand2 = addOp.getB();

    // Helper lambda to process operand: extract 3D values and create 3D Mul if
    // needed.
    auto processOperand = [&](Value operand) -> Value {
      auto mulOp = dyn_cast_or_null<ONNXMulOp>(operand.getDefiningOp());
      if (!mulOp) {
        // No Mul: extract 3D from Reshape or reshape 4D to 3D.
        if (auto reshapeOp =
                dyn_cast_or_null<ONNXReshapeOp>(operand.getDefiningOp()))
          return reshapeOp.getData();
        return reshapeTo3D(rewriter, loc, operand);
      }

      // Has Mul: extract both operands to 3D and create 3D Mul.
      Value mulA = mulOp.getA();
      Value mulB = mulOp.getB();
      auto reshA = dyn_cast_or_null<ONNXReshapeOp>(mulA.getDefiningOp());
      auto reshB = dyn_cast_or_null<ONNXReshapeOp>(mulB.getDefiningOp());
      Value mul3D_A =
          reshA ? reshA.getData() : reshapeTo3D(rewriter, loc, mulA);
      Value mul3D_B =
          reshB ? reshB.getData() : reshapeTo3D(rewriter, loc, mulB);
      return create.onnx.mul(mul3D_A, mul3D_B);
    };

    // Process both operands and create 3D Add.
    Value finalInput3D_1 = processOperand(addOperand1);
    Value finalInput3D_2 = processOperand(addOperand2);
    Value newAdd = create.onnx.add(finalInput3D_1, finalInput3D_2);

    // Replace the final reshape with the new Add result.
    rewriter.replaceOp(reshape3Op, newAdd);

    return success();
  }
};

class RemoveReshapeWithIdentityPattern
    : public OpRewritePattern<ONNXReshapeOp> {
public:
  using OpRewritePattern<ONNXReshapeOp>::OpRewritePattern;

  DimAnalysis *dimAnalysis;

  RemoveReshapeWithIdentityPattern(
      MLIRContext *context, DimAnalysis *dimAnalysis)
      : OpRewritePattern<ONNXReshapeOp>(context, 1001),
        dimAnalysis(dimAnalysis) {}

  LogicalResult matchAndRewrite(
      ONNXReshapeOp reshapeOp, PatternRewriter &rewriter) const override {
    if (!isIdentityReshape(reshapeOp, dimAnalysis))
      return failure();

    // Rewrite
    Operation *op = reshapeOp.getOperation();
    Value data = reshapeOp.getData();
    rewriter.replaceOp(op, data);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Clamp large negative constants that only feed a Softmax (attention masks).
//===----------------------------------------------------------------------===//
//
// Models often mask attention by adding a large negative value, built from a
// constant such as -FLT_MAX (torch.finfo(float32).min) or -inf, to the input
// of a Softmax. On NNPA, such a value is saturated to -DLF16_MAX (~-8.6e9)
// when stickified; adding the scores then overflows dlfloat16, and a row whose
// entries are all masked (e.g. a padded query in a sliding-window mask)
// becomes NaN, which then spreads to every position of its batch row.
//
// Softmax is unchanged when every input below a large negative value L is
// raised to L, since exp(L - rowMax) is exactly 0. Only fully masked rows
// change, from NaN to uniform weights, which is what fp32 gives for -FLT_MAX.
// L is getAttentionMaskFillValue(): -1e9 for f32, -1e4 for f16.
//
// Starting from every sink (the input of a Softmax, or the float attn_mask
// of an onnx.Attention), the walk goes up through ops that cannot make a
// value more negative than their inputs. Each use of a constant reached this
// way that has values below L (e.g. -FLT_MAX in a Where) is given a copy of
// the constant with those values raised to L, provided the values computed
// from that use reach nothing but sinks (so a mask that is also a model
// output stays unchanged). The original constant stays for its other users
// (e.g. -FLT_MAX used as a sentinel) and is erased if none is left. No other
// operation is added.
// On with --nnpa-saturation=mask (the default); traced with
// -debug-only=rewrite-for-zhigh (lines start with "clamp-softmax-mask:").

namespace {

// Largest constant whose values are inspected. Mask constants are scalars or
// small tensors; this only bounds the cost for a large constant.
constexpr int64_t clampMaxConstantSize = 1 << 22;

// True if operand `operandIndex` of `op` is forwarded to its results by an op
// that cannot make an output more negative than that input, so that raising
// a very negative input to the fill value only changes outputs that are
// themselves below it.
bool isMaskForwardingUse(Operation *op, unsigned operandIndex) {
  // Ops that only move or broadcast their data operand.
  if (isa<ONNXExpandOp, ONNXReshapeOp, ONNXUnsqueezeOp, ONNXSqueezeOp,
          ONNXTransposeOp, ONNXSliceOp, ONNXGatherOp, ONNXIdentityOp>(op))
    return operandIndex == 0;
  // A Cast that keeps the element type keeps the values.
  if (auto castOp = dyn_cast<ONNXCastOp>(op))
    return operandIndex == 0 &&
           getElementType(castOp.getInput().getType()) ==
               getElementType(castOp.getOutput().getType());
  // Where selects between its two value inputs (not the condition).
  if (isa<ONNXWhereOp>(op))
    return operandIndex == 1 || operandIndex == 2;
  // Sub is monotone in its first operand only.
  if (isa<ONNXSubOp>(op))
    return operandIndex == 0;
  // Ops monotone in every operand: combinations of masks and scores.
  return isa<ONNXAddOp, ONNXMinOp, ONNXMaxOp, ONNXConcatOp>(op);
}

// True if operand `operandIndex` of `op` is added to attention scores right
// before a softmax.
bool isSoftmaxMaskSink(Operation *op, unsigned operandIndex) {
  if (isa<ONNXSoftmaxOp, ONNXSoftmaxV11Op>(op))
    return operandIndex == 0;
  if (auto attentionOp = dyn_cast<ONNXAttentionOp>(op)) {
    OpOperand &mask = attentionOp.getAttnMaskMutable();
    return operandIndex == mask.getOperandNumber() &&
           isa<FloatType>(getElementType(mask.get().getType()));
  }
  return false;
}

// True if every use of `v`, followed forward through mask-forwarding ops,
// ends at a softmax mask sink. Sets `reachesSink` when at least one does.
// `visited` holds the values already checked (and found to qualify).
bool onlyFeedsSoftmaxMasks(
    Value v, DenseSet<Value> &visited, bool &reachesSink) {
  for (OpOperand &use : v.getUses()) {
    Operation *user = use.getOwner();
    unsigned index = use.getOperandNumber();
    if (isSoftmaxMaskSink(user, index)) {
      reachesSink = true;
      continue;
    }
    if (!isMaskForwardingUse(user, index)) {
      LLVM_DEBUG(llvm::dbgs()
                 << "clamp-softmax-mask:   also used by " << user->getName()
                 << " (operand " << index << "), not a softmax mask\n");
      return false;
    }
    for (Value result : user->getResults())
      if (visited.insert(result).second &&
          !onlyFeedsSoftmaxMasks(result, visited, reachesSink))
        return false;
  }
  return true;
}

// Convert `f` to double (exact for f16, bf16, f32 and f64).
double toDouble(APFloat f) {
  bool losesInfo;
  f.convert(APFloat::IEEEdouble(), APFloat::rmNearestTiesToEven, &losesInfo);
  return f.convertToDouble();
}

// Return the values of `constOp` with those below `fill` raised to it, or
// nullopt if it is not a small enough float constant with such a value.
// Also return the number of raised values and the smallest original value.
std::optional<DenseElementsAttr> getClampedMaskValues(ONNXConstantOp constOp,
    double fill, int64_t &numClamped, double &minValue) {
  auto elementsAttr = dyn_cast_or_null<ElementsAttr>(constOp.getValueAttr());
  if (!elementsAttr)
    return std::nullopt;
  auto type = cast<ShapedType>(elementsAttr.getType());
  auto floatType = dyn_cast<FloatType>(type.getElementType());
  if (!floatType || !type.hasStaticShape() ||
      type.getNumElements() > clampMaxConstantSize)
    return std::nullopt;
  APFloat fillF(fill);
  bool losesInfo;
  fillF.convert(
      floatType.getFloatSemantics(), APFloat::rmNearestTiesToEven, &losesInfo);
  SmallVector<APFloat> values;
  values.reserve(type.getNumElements());
  numClamped = 0;
  minValue = 0;
  for (APFloat f : elementsAttr.getValues<APFloat>()) {
    double d = toDouble(f);
    if (d < fill) { // False for NaN, which is left unchanged.
      minValue = std::min(minValue, d);
      ++numClamped;
      values.push_back(fillF);
    } else {
      values.push_back(f);
    }
  }
  if (numClamped == 0)
    return std::nullopt;
  return DenseElementsAttr::get(type, values);
}

// Walk up from every softmax mask sink through mask-forwarding ops, and give
// each use of a mask fill constant found on the way (e.g. -FLT_MAX in a
// Where) its own clamped copy of the constant. The original constant is left
// for its other users, if any, and erased otherwise.
void clampSoftmaxMaskConstants(ModuleOp module) {
  // Collect the sink operands.
  SmallVector<OpOperand *> worklist;
  module.walk([&](Operation *op) {
    for (OpOperand &use : op->getOpOperands())
      if (isSoftmaxMaskSink(op, use.getOperandNumber()))
        worklist.push_back(&use);
  });

  // Walk up, collecting the uses of constants on mask paths.
  SetVector<OpOperand *> fillUses;
  DenseSet<Value> visited;
  while (!worklist.empty()) {
    OpOperand *use = worklist.pop_back_val();
    Value v = use->get();
    if (isa_and_nonnull<ONNXConstantOp>(v.getDefiningOp())) {
      fillUses.insert(use);
      continue;
    }
    Operation *def = v.getDefiningOp();
    if (!def || !visited.insert(v).second)
      continue;
    for (OpOperand &operand : def->getOpOperands())
      if (isMaskForwardingUse(def, operand.getOperandNumber()))
        worklist.push_back(&operand);
  }

  // Replace each fill use whose results reach only softmax masks. One clamped
  // copy is shared by all the replaced uses of the same constant.
  DenseMap<Operation *, Value> clampedCopies;
  for (OpOperand *use : fillUses) {
    auto constOp = cast<ONNXConstantOp>(use->get().getDefiningOp());
    auto floatType = dyn_cast<FloatType>(getElementType(constOp.getType()));
    if (!floatType)
      continue;
    double fill = getAttentionMaskFillValue(floatType);
    Operation *user = use->getOwner();
    unsigned index = use->getOperandNumber();

    Value clamped = clampedCopies.lookup(constOp);
    int64_t numClamped = 0;
    double minValue = 0;
    std::optional<DenseElementsAttr> values;
    if (!clamped) {
      values = getClampedMaskValues(constOp, fill, numClamped, minValue);
      if (!values)
        continue; // No value below the fill: nothing to do.
    }

    // The values computed from this use must only reach softmax masks, or a
    // model output (e.g. the mask itself) would change.
    if (!isSoftmaxMaskSink(user, index)) {
      DenseSet<Value> checked;
      bool reachesSink = false;
      bool onlyMasks = llvm::all_of(user->getResults(), [&](Value result) {
        return !checked.insert(result).second ||
               onlyFeedsSoftmaxMasks(result, checked, reachesSink);
      });
      if (!onlyMasks || !reachesSink) {
        LLVM_DEBUG(llvm::dbgs()
                   << "clamp-softmax-mask: keep " << constOp.getLoc() << " in "
                   << user->getName() << " (operand " << index
                   << "): its result does not only feed softmax masks\n");
        continue;
      }
    }

    if (!clamped) {
      OpBuilder builder(constOp);
      builder.setInsertionPointAfter(constOp);
      MultiDialectBuilder<OnnxBuilder> create(builder, constOp.getLoc());
      clamped = create.onnx.constant(*values);
      clampedCopies[constOp] = clamped;
      recordNNPAMaskClamp(numClamped);
      LLVM_DEBUG(llvm::dbgs()
                 << "clamp-softmax-mask: clamped copy of " << constOp.getLoc()
                 << " (" << constOp.getType() << "): " << numClamped
                 << " value(s), min " << minValue << " -> " << fill << "\n");
    }
    LLVM_DEBUG(llvm::dbgs()
               << "clamp-softmax-mask: use it in " << user->getName()
               << " (operand " << index << ") at " << user->getLoc() << "\n");
    use->set(clamped);
  }

  // Erase the original constants that no longer have users.
  for (auto &entry : clampedCopies)
    if (entry.first->use_empty())
      entry.first->erase();
}

} // namespace

//===----------------------------------------------------------------------===//
// Rewrite ONNX ops to ZHigh ops and ONNX ops for ZHigh.
//===----------------------------------------------------------------------===//

/// Include the patterns defined in the Declarative Rewrite framework.
#include "src/Accelerators/NNPA/Conversion/ONNXToZHigh/ONNXRewriteONNXForZHigh.inc"

void getRewriteONNXForZHighPatterns(RewritePatternSet &patterns,
    DimAnalysis *dimAnalysis, bool enableConvToMatmul) {
  populateWithGenerated(patterns);
  patterns.insert<SplitLargeMatMulPattern>(patterns.getContext());
  patterns.insert<ExpandAddConstantPattern>(patterns.getContext());
  patterns.insert<AddSubWithRHSZeroExpandPattern<ONNXAddOp>>(
      patterns.getContext(), dimAnalysis);
  patterns.insert<AddSubWithRHSZeroExpandPattern<ONNXSubOp>>(
      patterns.getContext(), dimAnalysis);
  patterns.insert<RemoveReshapeWithIdentityPattern>(
      patterns.getContext(), dimAnalysis);
  patterns.insert<Rewrite4DAddTo3DPattern>(patterns.getContext(), dimAnalysis);
  patterns.insert<AttentionForZHighPattern>(patterns.getContext());

  // Add Conv to Matmul decomposition pattern for Conv ops that cannot use NNPA.
  // This reuses the existing ConvToIm2ColPattern from Decompose.cpp.
  if (enableConvToMatmul) {
    addConvToMatmulPattern(patterns, isCompatibleWithNNPALevel(NNPALevel::M15));
  }
}

void getRewriteONNXForZHighDynamicallyLegal(mlir::ConversionTarget *target,
    const DimAnalysis *dimAnalysis, bool enableConvToMatmul) {
  // `ONNXBatchNormalizationInferenceModeOp` to `ZHigh.BatchNorm`,
  // generating `ONNX.Add`, `ONNX.Sub`, `ONNX.Mul`, `ONNX.Div`,
  // and `ONNX.Sqrt` to calculate inputs(`a` and `b`)
  addDynamicallyLegalOpFor<ONNXBatchNormalizationInferenceModeOp>(
      target, dimAnalysis);

  // Illegalize BinaryOp if one of the two inputs is a constant and
  // unidirectional broadcastable to the other input. Rewrite patterns will be
  // added to turn a broadcasting op into a non-broadcasting op.
  //
  // This is preferred for NNPA because NNPA BinaryOp does not support
  // broadcasting.
  addDynamicallyLegalOpFor<ONNXAddOp>(
      target, dimAnalysis, [](ONNXAddOp op, const DimAnalysis *dimAnalysis) {
        // Check NNPA level.
        if (!isCompatibleWithNNPALevel(NNPALevel::M14))
          return !onnxToZHighInCompatibilityReport(
              op.getOperation(), NNPALevel::M14);
        // Check element type.
        if (!isValidElementTypeAndRank(op.getOperation(), op.getA(), true))
          return true;
        return !((isDefinedByONNXConstantOp(op.getA()) &&
                     isUniBroadcatableFirstToSecond(op.getA(), op.getB())) ||
                 (isDefinedByONNXConstantOp(op.getB()) &&
                     isUniBroadcatableFirstToSecond(op.getB(), op.getA())) ||
                 AddSubWithRHSZeroExpandPattern<ONNXAddOp>::canBeRewritten(
                     op, dimAnalysis));
      });
  addDynamicallyLegalOpFor<ONNXDivOp>(
      target, dimAnalysis, [](ONNXDivOp op, const DimAnalysis *dimAnalysis) {
        // Check NNPA level.
        if (!isCompatibleWithNNPALevel(NNPALevel::M14))
          return !onnxToZHighInCompatibilityReport(
              op.getOperation(), NNPALevel::M14);
        // Check element type.
        if (!isValidElementTypeAndRank(op.getOperation(), op.getA(), true))
          return true;
        return !((isDefinedByONNXConstantOp(op.getA()) &&
                     isUniBroadcatableFirstToSecond(op.getA(), op.getB())) ||
                 (isDefinedByONNXConstantOp(op.getB()) &&
                     isUniBroadcatableFirstToSecond(op.getB(), op.getA())));
      });
  addDynamicallyLegalOpFor<ONNXMulOp>(
      target, dimAnalysis, [](ONNXMulOp op, const DimAnalysis *dimAnalysis) {
        // Check NNPA level.
        if (!isCompatibleWithNNPALevel(NNPALevel::M14))
          return !onnxToZHighInCompatibilityReport(
              op.getOperation(), NNPALevel::M14);
        // Check element type.
        if (!isValidElementTypeAndRank(op.getOperation(), op.getA(), true))
          return true;
        return !((isDefinedByONNXConstantOp(op.getA()) &&
                     isUniBroadcatableFirstToSecond(op.getA(), op.getB())) ||
                 (isDefinedByONNXConstantOp(op.getB()) &&
                     isUniBroadcatableFirstToSecond(op.getB(), op.getA())));
      });
  addDynamicallyLegalOpFor<ONNXSubOp>(
      target, dimAnalysis, [](ONNXSubOp op, const DimAnalysis *dimAnalysis) {
        // Check NNPA level.
        if (!isCompatibleWithNNPALevel(NNPALevel::M14))
          return !onnxToZHighInCompatibilityReport(
              op.getOperation(), NNPALevel::M14);
        // Check element type.
        if (!isValidElementTypeAndRank(op.getOperation(), op.getA(), true))
          return true;
        return !((isDefinedByONNXConstantOp(op.getA()) &&
                     isUniBroadcatableFirstToSecond(op.getA(), op.getB())) ||
                 (isDefinedByONNXConstantOp(op.getB()) &&
                     isUniBroadcatableFirstToSecond(op.getB(), op.getA())) ||
                 AddSubWithRHSZeroExpandPattern<ONNXSubOp>::canBeRewritten(
                     op, dimAnalysis));
      });

  // Determine if MatMulOp is already legal (no need to rewrite) or need to
  // rewrite. The following cases must be rewritten:
  // - both inputs are *the same* N-D (N > 3) and there is no broadcasting, or
  // - one input is N-D (N > 3) and the other is 2-D, or
  // - no input is N-D (N > 3) but dimension size exceeds NNPA limitation.
  //
  // For such cases, rewrite patterns will be added to turn MatMulOp into the
  // one where N-D will become 3-D or to split MatMul into smaller MatMuls.
  addDynamicallyLegalOpFor<ONNXMatMulOp>(
      target, dimAnalysis, [](ONNXMatMulOp op, const DimAnalysis *dimAnalysis) {
        // Check NNPA level.
        if (!isCompatibleWithNNPALevel(NNPALevel::M14))
          return !onnxToZHighInCompatibilityReport(
              op.getOperation(), NNPALevel::M14);

        Value A = op.getA();
        Value B = op.getB();
        Type aType = A.getType();
        Type bType = B.getType();
        if (!isRankedShapedType(aType) || !isRankedShapedType(bType)) {
          std::string message = "A or B is not shaped type with rank";
          return !onnxToZHighUnsupportedReport(op.getOperation(), message);
        }
        // Check element type.
        if (!isValidElementTypeAndRank(op.getOperation(), A, true))
          return true;
        if (!isValidElementTypeAndRank(op.getOperation(), B, true))
          return true;

        int64_t aRank = getRank(aType);
        int64_t bRank = getRank(bType);
        ArrayRef<int64_t> aShape = getShape(aType);
        ArrayRef<int64_t> bShape = getShape(bType);

        // No input is N-D (N > 3) but dimension N or M (NxK * KxM) is dynamic
        // or exceeds NNPA limitation.
        bool nExceeded, mExceeded;
        if (SplitLargeMatMulPattern::canBeRewritten(op, nExceeded, mExceeded))
          return false;

        // - one input is N-D (N > 3) and the other is 2-D.
        if (aRank == 2 && bRank > 3)
          return false;

        if (bRank == 2 && aRank > 3)
          return false;

        // - both inputs are *the same* N-D, N > 3 and there is no
        // broadcasting
        if (aRank > 3 && (aRank == bRank)) {
          bool sameBatchDims = true;
          std::string message = "";
          for (int64_t i = 0; i < aRank - 2; ++i) {
            sameBatchDims &= (aShape[i] == bShape[i]);
            if (aShape[i] != bShape[i])
              message += "The dim " + std::to_string(i) + " of A and dim " +
                         std::to_string(i) + " of B are not the same.";

            if (sameBatchDims && ShapedType::isDynamic(aShape[i])) {
              sameBatchDims &=
                  dimAnalysis->sameDynDim(op.getA(), i, op.getB(), i);
              if (!sameBatchDims)
                message += "The dynamic dimension analysis couldn't identify "
                           "that dim " +
                           std::to_string(i) + " of A and dim " +
                           std::to_string(i) + " of B are the same.";
            }
          }
          return (!sameBatchDims) ||
                 onnxToZHighUnsupportedReport(op.getOperation(), message);
        }

        // Make other cases legal.
        return true;
      });

  // Determine if the pattern `DequantizeLinear (QLinearMatMul inputs)` is
  // already legal (no need to rewrite) or need to rewrite. Considering the
  // inputs of QLinearMatMul, the following cases must be rewritten:
  // - both inputs are *the same* N-D (N > 3) and there is no broadcasting, or
  // - one input is N-D (N > 3) and the other is 2-D, or
  //
  // For such cases, rewrite patterns will be added to turn QLinearMatMulOp
  // into the one where N-D will become 3-D.
  //
  // Starting from ONNXDequantizeLinearOp in order to move Reshape after
  // DequantizeLinear, so that QLinearMatMul is still followed by
  // DequantizeLinear, which makes optimization for the pattern
  // QLinearMatMul-DequantizeLinear easier. In other words, the result pattern
  // would look like:
  //
  // ```
  // A_3D   = ReshapeTo3D A_ND
  // B_3D   = ReshapeTo3D B_ND
  // QA_3D  = Quantize (A_3D)
  // QB_3D  = Quantize (B_3D)
  // QY_3D  = QLinearMatMul QA_3D, QB_3D
  // Y_3D   = Dequantize QY_3D
  // Y_ND   = ReshapeToND Y_3D
  // ```
  //
  // instead of
  //
  // ```
  // QA_ND  = Quantize (A_ND)
  // QB_ND  = Quantize (B_ND)
  // QA_3D  = ReshapeTo3D QA_ND
  // QB_3D  = ReshapeTo3D QB_ND
  // QY_3D  = QLinearMatMul QA_3D, QB_3D
  // QY_ND  = ReshapeToND QY_3D
  // Y_3D   = Dequantize QY_ND
  // ```
  //
  addDynamicallyLegalOpFor<ONNXDequantizeLinearOp>(target, dimAnalysis,
      [](ONNXDequantizeLinearOp dlOp, const DimAnalysis *dimAnalysis) {
        // Check NNPA level.
        if (!isCompatibleWithNNPALevel(NNPALevel::M15))
          return !onnxToZHighInCompatibilityReport(
              dlOp.getOperation(), NNPALevel::M15);

        ONNXQLinearMatMulOp op =
            dlOp.getX().getDefiningOp<ONNXQLinearMatMulOp>();
        if (!op)
          return !onnxToZHighUnsupportedReport(dlOp.getOperation(),
              "Input is not defined by ONNXQLinearMatMulOp");

        Value A = op.getA();
        Value AScale = op.getAScale();
        Value AZeroPoint = op.getAZeroPoint();
        Value B = op.getB();
        Value BScale = op.getBScale();
        Value BZeroPoint = op.getBZeroPoint();
        Value Y = op.getY();
        Value YScale = op.getYScale();
        Type aType = A.getType();
        Type bType = B.getType();
        Type yType = Y.getType();

        if (!isRankedShapedType(aType) || !isRankedShapedType(bType)) {
          std::string message = "A or B is not shaped type with rank";
          return !onnxToZHighUnsupportedReport(op.getOperation(), message);
        }

        int64_t aRank = getRank(aType);
        int64_t bRank = getRank(bType);
        ArrayRef<int64_t> aShape = getShape(aType);
        ArrayRef<int64_t> bShape = getShape(bType);

        // Only support float32 <-> int8/uint8.
        Type elemTyA = getElementType(aType);
        Type elemTyAScale = getElementType(AScale.getType());
        Type elemTyB = getElementType(bType);
        Type elemTyBScale = getElementType(BScale.getType());
        Type elemTyY = getElementType(yType);
        Type elemTyYScale = getElementType(YScale.getType());
        if (!elemTyAScale.isF32() || !elemTyBScale.isF32() ||
            !elemTyYScale.isF32())
          return !onnxToZHighUnsupportedReport(
              op.getOperation(), "A or B or Y's scale is not f32");
        if (!(elemTyA.isInteger(8) || elemTyA.isUnsignedInteger(8)))
          return !onnxToZHighUnsupportedReport(
              op.getOperation(), "A is not i8 or ui8");
        if (!(elemTyB.isInteger(8) || elemTyB.isUnsignedInteger(8)))
          return !onnxToZHighUnsupportedReport(
              op.getOperation(), "B is not i8 or ui8");
        if (!(elemTyY.isInteger(8) || elemTyY.isUnsignedInteger(8)))
          return !onnxToZHighUnsupportedReport(
              op.getOperation(), "Y is not i8 or ui8");

        // Only support per-tensor quantization.
        if (!isScalarTensor(AScale) || !isScalarTensor(BScale) ||
            !isScalarTensor(AZeroPoint) || !isScalarTensor(BZeroPoint))
          return !onnxToZHighUnsupportedReport(
              op.getOperation(), "Not per-tensor quantization");

        // - one input is N-D (N > 3) and the other is 2-D.
        if (aRank == 2 && bRank > 3)
          return false;

        if (bRank == 2 && aRank > 3)
          return false;

        // - both inputs are *the same* N-D, N > 3 and there is no
        // broadcasting
        if (aRank > 3 && (aRank == bRank)) {
          bool sameBatchDims = true;
          std::string message = "";
          for (int64_t i = 0; i < aRank - 2; ++i) {
            sameBatchDims &= (aShape[i] == bShape[i]);
            if (aShape[i] != bShape[i])
              message += "The dim " + std::to_string(i) + " of A and dim " +
                         std::to_string(i) + " of B are not the same.";

            if (sameBatchDims && ShapedType::isDynamic(aShape[i])) {
              sameBatchDims &=
                  dimAnalysis->sameDynDim(op.getA(), i, op.getB(), i);
              if (!sameBatchDims)
                message += "The dynamic dimension analysis couldn't identify "
                           "that dim " +
                           std::to_string(i) + " of A and dim " +
                           std::to_string(i) + " of B are the same.";
            }
          }
          return (!sameBatchDims) ||
                 onnxToZHighUnsupportedReport(op.getOperation(), message);
        }

        // Make other cases legal.
        return true;
      });

  // Illegalize SoftmaxOp if
  // - the NNPA level is not compatible, or
  // - axis is the last dimension.
  // This SoftmaxOp will be rewritten in which its input is reshaped to 3D.
  addDynamicallyLegalOpFor<ONNXSoftmaxOp>(target, dimAnalysis,
      [](ONNXSoftmaxOp op, const DimAnalysis *dimAnalysis) {
        // Check NNPA level.
        if (!isCompatibleWithNNPALevel(NNPALevel::M14))
          return !onnxToZHighInCompatibilityReport(
              op.getOperation(), NNPALevel::M14);

        Value input = op.getInput();
        // std::string message = "The `input` is not reshaped to 3D because it
        // is not ranked tensor type.";
        if (auto shapedType =
                mlir::dyn_cast<RankedTensorType>(input.getType())) {
          // Check element type.
          if (!isValidElementTypeAndRank(op.getOperation(), input, true))
            return true;
          // Check rank.
          bool isAxisLastDim = (op.getAxis() == shapedType.getRank() - 1) ||
                               (op.getAxis() == -1);
          if ((shapedType.getRank() > 3) && isAxisLastDim)
            return false;
          else {
            if ((shapedType.getRank() > 3) && !isAxisLastDim) {
              std::string message = "the `axis`(" +
                                    std::to_string(op.getAxis()) +
                                    ") is not the last dimension.";
              return !onnxToZHighUnsupportedReport(op.getOperation(), message);
            }
          }
        }
        return true;
      });

  // Conv: Decompose to Im2Col+MatMul when NNPA cannot be used.
  if (enableConvToMatmul) {
    addDynamicallyLegalOpFor<ONNXConvOp>(
        target, dimAnalysis, [](ONNXConvOp op, const DimAnalysis *dimAnalysis) {
          // Rule to change Conv with padding  => Pad -> Conv
          bool suitableForZDNN = isSuitableForZDNN<ONNXConvOp>(op);
          bool canDecomposeToPadAndConv = canInferencePadsForNNPAConv(op);
          bool canDecompose1x1ToAMatmul = shouldDecomposeConv1x1ToMatmul(op);
          // Rule to change to conv -> im2Col -> matmul.
          // NNPA has fast 1xN broadcast, for M15+.
          bool canDecomposeToIm2ColAndMatmul = shouldDecomposeConvToIm2Col(
              op, /*hasFastBroadcast1xN=*/isCompatibleWithNNPALevel(M15));
          bool canApplyRule = canDecomposeToPadAndConv ||
                              canDecompose1x1ToAMatmul ||
                              canDecomposeToIm2ColAndMatmul;
          bool legal = suitableForZDNN || !canApplyRule;
          LLVM_DEBUG({
            llvm::dbgs() << "Decompose to im2col "
                         << canDecomposeToIm2ColAndMatmul << ", pad "
                         << canDecomposeToPadAndConv << ", can apply rule "
                         << canApplyRule << ", suitable " << suitableForZDNN
                         << ", legal " << legal << "\n  ";
            op.dump();
          });
          return legal;
        });
  }
  addDynamicallyLegalOpFor<ONNXReshapeOp>(target, dimAnalysis,
      [](ONNXReshapeOp op, const DimAnalysis *dimAnalysis) {
        // Get rid of identity reshape here, as it impacts stick/unstick.
        // So all reshape are legal, unless it is an identity reshape, in
        // which case there is a rule here to remove it.
        if (isIdentityReshape(op, dimAnalysis))
          return false;
        // Also check for 4D->3D Add pattern that can be rewritten.
        if (Rewrite4DAddTo3DPattern::canBeRewritten(op, dimAnalysis))
          return false;
        return true;
      });
  addDynamicallyLegalOpFor<ONNXAttentionOp>(target, dimAnalysis,
      [](ONNXAttentionOp op, const DimAnalysis *dimAnalysis) {
        // AttentionOp can be simply lowered to onnx ops, to different
        // optimized implementation. Keep it as is if it is suitable for
        // zhigh.SDPA3D, which is created in ONNXToZHigh. Otherwise, lower it
        // to onnx ops. Reasons are reported by ONNXToZHigh, not here, to
        // avoid duplicates.
        return isAttentionSuitableForSDPA3D(op, dimAnalysis, /*report=*/false);
      });
}

struct RewriteONNXForZHighPass
    : public PassWrapper<RewriteONNXForZHighPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(RewriteONNXForZHighPass)

  StringRef getArgument() const override { return "rewrite-onnx-for-zhigh"; }

  StringRef getDescription() const override {
    return "Rewrite ONNX ops for ZHigh.";
  }

  RewriteONNXForZHighPass() = default;
  RewriteONNXForZHighPass(bool enableConvToMatmul) {
    this->enableConvToMatmul = enableConvToMatmul;
  }
  RewriteONNXForZHighPass(const RewriteONNXForZHighPass &pass)
      : mlir::PassWrapper<RewriteONNXForZHighPass, OperationPass<ModuleOp>>() {
    this->enableConvToMatmul = pass.enableConvToMatmul.getValue();
  }

  Option<bool> enableConvToMatmul{*this, "nnpa-enable-conv-to-matmul",
      llvm::cl::desc("Enable Conv to Im2Col+MatMul decomposition for NNPA"),
      ::llvm::cl::init(true)};

  void runOnOperation() final;
};

void RewriteONNXForZHighPass::runOnOperation() {
  ModuleOp module = getOperation();

  // Make attention mask constants safe for dlfloat16 before any rewrite, so
  // that onnx.Attention masks are seen before Attention is decomposed.
  if (isNNPASoftmaxMaskClampEnabled())
    clampSoftmaxMaskConstants(module);

  // Run the unknown dimension analysis to help check equality of unknown
  // dimensions at compile time.
  DimAnalysis dimAnalysis(module);
  dimAnalysis.analyze();

  // The first thing to define is the conversion target. This will define the
  // final target for this lowering.
  ConversionTarget target(getContext());

  // We define the specific operations, or dialects, that are legal targets
  // for this lowering.
  target.addLegalDialect<ONNXDialect, zhigh::ZHighDialect, func::FuncDialect>();
  onnx_mlir::getRewriteONNXForZHighDynamicallyLegal(
      &target, &dimAnalysis, this->enableConvToMatmul);

  // Single ONNX to ZHigh operation lowering.
  RewritePatternSet patterns(&getContext());

  onnx_mlir::getRewriteONNXForZHighPatterns(
      patterns, &dimAnalysis, this->enableConvToMatmul);

  // With the target and rewrite patterns defined, we can now attempt the
  // conversion. The conversion will signal failure if any of our `illegal`
  // operations were not converted successfully.
  if (failed(applyPartialConversion(module, target, std::move(patterns))))
    signalPassFailure();
}

std::unique_ptr<Pass> createRewriteONNXForZHighPass() {
  return std::make_unique<RewriteONNXForZHighPass>();
}

std::unique_ptr<Pass> createRewriteONNXForZHighPass(bool enableConvToMatmul) {
  return std::make_unique<RewriteONNXForZHighPass>(enableConvToMatmul);
}

} // namespace onnx_mlir
