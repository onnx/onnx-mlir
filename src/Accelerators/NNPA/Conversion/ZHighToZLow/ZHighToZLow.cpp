/*
 * SPDX-License-Identifier: Apache-2.0
 */

//====------ ZHighToZLow.cpp - ZHigh dialect to ZLow lowering -------------===//
//
// Copyright 2019-2026 The IBM Research Authors.
//
// =============================================================================
//
// This file implements the lowering of ZHigh operations to ZLow operations.
//
//===----------------------------------------------------------------------===//

#include "llvm/Support/Debug.h"

#include "mlir/Dialect/Affine/Analysis/Utils.h"
#include "mlir/Dialect/Affine/Utils.h"
#include "mlir/IR/AsmState.h"
#include "mlir/IR/DialectResourceBlobManager.h"

#include "src/Accelerators/NNPA/Conversion/ZHighToZLow/ProcessStickData.hpp"
#include "src/Accelerators/NNPA/Conversion/ZHighToZLow/ProcessStickDataHelper.hpp"
#include "src/Accelerators/NNPA/Conversion/ZHighToZLow/ZHighToZLow.hpp"
#include "src/Accelerators/NNPA/Dialect/ZHigh/ZHighOps.hpp"
#include "src/Accelerators/NNPA/Dialect/ZHigh/ZHighOps/OpHelper.hpp"
#include "src/Accelerators/NNPA/Dialect/ZHigh/ZHighOps/ShapeHelper.hpp"
#include "src/Accelerators/NNPA/Dialect/ZHigh/ZHighOps/ZHighFusionOpHelper.hpp"
#include "src/Accelerators/NNPA/Dialect/ZLow/DialectBuilder.hpp"
#include "src/Accelerators/NNPA/Dialect/ZLow/ZLowOps.hpp"
#include "src/Accelerators/NNPA/Pass/NNPAPasses.hpp"
#include "src/Accelerators/NNPA/Support/LayoutHelper.hpp"
#include "src/Accelerators/NNPA/Support/Stickify/Convert.hpp"
#include "src/Conversion/KrnlToLLVM/KrnlToLLVMHelper.hpp"
#include "src/Conversion/ONNXToKrnl/ONNXToKrnlCommon.hpp"
#include "src/Conversion/ONNXToKrnl/Quantization/QuantizeHelper.hpp"
#include "src/Dialect/Krnl/KrnlHelper.hpp"
#include "src/Support/TypeUtilities.hpp"

#define DEBUG_TYPE "zhigh-to-zlow"

using namespace mlir;
using namespace onnx_mlir::zlow;

namespace onnx_mlir {
namespace zhigh {

using MDBuilder = MultiDialectBuilder<IndexExprBuilderForKrnl, KrnlBuilder,
    MathBuilder, MemRefBuilder, VectorBuilder, AffineBuilder, SCFBuilder>;

//===----------------------------------------------------------------------===//
// Helper function of Zhigh to Zlow lowering
// Insert an allocation for the given dimensions and layout.
// By default, set alignment to 4K.
//===----------------------------------------------------------------------===//

Value insertAllocForZMemRefByDim(ArrayRef<IndexExpr> dims,
    ZTensorEncodingAttr::DataLayout layout,
    ZTensorEncodingAttr::QuantizedType qtype, Operation *op,
    PatternRewriter &rewriter, int64_t alignment) {
  // Construct a MemRefType for the given dimensions and element type.
  SmallVector<int64_t, 4> shape;
  for (IndexExpr d : dims)
    shape.emplace_back((d.isLiteral() ? d.getLiteral() : ShapedType::kDynamic));
  RankedTensorType tensorType =
      RankedTensorType::get(shape, rewriter.getF32Type(),
          ZTensorEncodingAttr::get(op->getContext(), layout, qtype));
  ZMemRefType zMemRefType = convertZTensorToMemRefType(tensorType);

  // Insert alloc.
  Value alloc =
      insertAllocForZMemRef(zMemRefType, dims, op, rewriter, alignment);

  return alloc;
}

//===----------------------------------------------------------------------===//
// Helper function of Zhigh to Zlow lowering
// Insert an allocation for the given ZMemRefType.
// By default, set alignment to 4K.
//===----------------------------------------------------------------------===//

Value insertAllocForZMemRef(ZMemRefType zType, ArrayRef<IndexExpr> dims,
    Operation *op, PatternRewriter &rewriter, int64_t alignment) {

  Location loc = op->getLoc();
  MemRefType resType = zType.value;

  // Insert alloc.
  SmallVector<IndexExpr> dimList(dims.begin(), dims.end());
  MultiDialectBuilder<MemRefBuilder> create(rewriter, loc);
  return create.mem.alignedAlloc(resType, dimList, alignment);
}

/// Insert allocation for a 4K-aligned buffer of type
/// <sizexi8> to be used as work_area in LSTM/GRU, where size is computed as
/// follows.
//
/// Enough contiguous storage for the following stickified ztensors
/// dimensions:
///     Fused ztensor
///         dim1 = hidden_state_size
///         dim2 = batch
///         dim3 = 1
///         dim4 = numOfGates * timestep
///
///     Bias Add ztensor
///         dim1 = hidden_state_size
///         dim2 = batch
///         dim3 = 1
///         dim4 = numOfGates
///
///     C output ztensor
///         dim1 = hidden_state_size
///         dim2 = batch
///         dim3 = 1
///         dim4 = 2
///
/// For bidirectional, twice the amount of contiguous storage is required.
///
/// The start of the buffer must be 4k aligned. The work area size is
/// computed as follows.
///   zdnn_tensor_desc desc;
///   desc.dim4 = (numOfGates * timestep) + numOfGates + 2;
///   desc.dim3 = 1;
///   desc.dim2 = batch;
///   desc.dim1 = hidden_state_size;
///   uint64_t work_area_size = zdnn_getsize_ztensor(&desc);
///
/// It is unfolded to:
/// work_area_size in bytes = dim4 * dim3 *
///                           CEIL(dim2, AIU_STICKS_PER_PAGE) *
///                           CEIL(dim1, AIU_2BYTE_CELLS_PER_STICK) *
///                           AIU_PAGESIZE_IN_BYTES;
/// where CEIL(a, b) = (a + b - 1) / b,
///       AIU_STICKS_PER_PAGE = 32,
///       AIU_2BYTE_CELLS_PER_STICK = 64,
///       AIU_PAGESIZE_IN_BYTES = 4K.
///
/// timestep and batchsize are obtained from the LSTM/GRU input tensor.
/// hidden_size is obtained from the LSTM/GRU initial hidden tensor.
static Value insertAllocForWorkAreaForRNNOps(IndexExprBuilderForKrnl &createIE,
    PatternRewriter &rewriter, Location loc, Value rnnInput,
    Value rnnHiddenWeight, unsigned numOfGates, bool isDouble) {
  SmallVector<IndexExpr, 4> inputDims, hiddenWeightDims;
  createIE.getShapeAsDims(rnnInput, inputDims);
  createIE.getShapeAsDims(rnnHiddenWeight, hiddenWeightDims);

  IndexExpr timestepExp = inputDims[0];
  IndexExpr Lit2 = LitIE(2);
  IndexExpr NumOfGatesLit = LitIE(numOfGates);
  IndexExpr dim1 = hiddenWeightDims[1];
  IndexExpr dim2 = inputDims[1];
  IndexExpr dim3 = LitIE(1);
  IndexExpr dim4 = NumOfGatesLit * timestepExp + NumOfGatesLit + Lit2;

  IndexExpr Lit1 = LitIE(1);
  IndexExpr Lit32 = LitIE(32);
  IndexExpr Lit64 = LitIE(64);
  IndexExpr Lit4K = LitIE(4096);
  IndexExpr ceilDim2 = (dim2 + Lit32 - Lit1).floorDiv(Lit32);
  IndexExpr ceilDim1 = (dim1 + Lit64 - Lit1).floorDiv(Lit64);
  IndexExpr sizeExpr = dim4 * dim3 * ceilDim2 * ceilDim1 * Lit4K;

  // Double the work area if required.
  if (isDouble)
    sizeExpr = sizeExpr * Lit2;

  // Emit alloc ops.
  int64_t size =
      sizeExpr.isLiteral() ? sizeExpr.getLiteral() : ShapedType::kDynamic;
  MemRefType resultType = MemRefType::get({size}, rewriter.getIntegerType(8));
  SmallVector<IndexExpr> dims(1, sizeExpr);
  MultiDialectBuilder<MemRefBuilder> create(rewriter, loc);
  return create.mem.alignedAlloc(resultType, dims, gAlignment);
}

/// Get a dense resource attribute to store stickified data of a given i8 value.
/// Attribute type: tensor<sizeInBytes x i8>
DenseResourceElementsAttr getDenseResourceElementsAttrOfValue(
    PatternRewriter &rewriter, ZHighStickifiedConstantOp stickifiedConstant,
    int8_t val, int64_t sizeInBytes) {
  char *rawData = static_cast<char *>(malloc(sizeInBytes));
  assert(rawData && "failed to allocate memory for stickified data");
  memset(rawData, val, sizeInBytes);
  DenseResourceElementsAttr valueAttr = DenseUI8ResourceElementsAttr::get(
      RankedTensorType::get({sizeInBytes}, rewriter.getI8Type()),
      stickifiedConstant.getOperation()
          ->getDialect()
          ->getNamespace(), // use the dialect as the blob "hint"
      HeapAsmResourceBlob::allocateAndCopyWithAlign(
          llvm::ArrayRef(rawData, sizeInBytes), alignof(char)));
  free(rawData);
  return valueAttr;
}

/// This function emits a buffer of zero elements for the given dimensions and
/// layout. If the given dimensions are static, then a stickified constant is
/// returned.
Value insertAllocOrEmitZeroConstant(ArrayRef<IndexExpr> dims,
    ZTensorEncodingAttr::DataLayout layout, Operation *op,
    PatternRewriter &rewriter, Location loc,
    ZTensorEncodingAttr::QuantizedType qtype =
        ZTensorEncodingAttr::QuantizedType::UNDEFINED) {
  Value res;
  bool allStaticDims =
      llvm::all_of(dims, [](IndexExpr ie) { return ie.isLiteral(); });
  if (allStaticDims) {
    // Construct a MemRefType for the given dimensions and element type.
    SmallVector<int64_t, 4> shape;
    for (IndexExpr d : dims)
      shape.emplace_back(d.getLiteral());
    Type elemType = rewriter.getF32Type();
    if (qtype == ZTensorEncodingAttr::QuantizedType::WEIGHTS ||
        qtype == ZTensorEncodingAttr::QuantizedType::INT8)
      elemType = rewriter.getI8Type();
    RankedTensorType tensorType = RankedTensorType::get(shape, elemType,
        ZTensorEncodingAttr::get(op->getContext(), layout, qtype));
    ZMemRefType zMemRefType = convertZTensorToMemRefType(tensorType);
    MemRefType resType =
        affine::normalizeMemRefType(mlir::cast<MemRefType>(zMemRefType.value));

    // Create a ZHighStickifiedConstantOp.
    ZHighStickifiedConstantOp stickifiedConstant =
        ZHighStickifiedConstantOp::create(rewriter, loc, resType,
            /*value=*/nullptr,
            /*alignment=*/rewriter.getI64IntegerAttr(4096));

    // Use an dense resource attribute to store stickified data.
    // Attribute type: tensor<sizeInBytes x i8>
    int64_t sizeInBytes =
        affine::getIntOrFloatMemRefSizeInBytes(resType).value();
    DenseResourceElementsAttr valueAttr = getDenseResourceElementsAttrOfValue(
        rewriter, stickifiedConstant, 0, sizeInBytes);
    stickifiedConstant.setValueAttr(valueAttr);
    res = stickifiedConstant.getResult();
  } else {
    MultiDialectBuilder<KrnlBuilder, MathBuilder> create(rewriter, loc);
    res = insertAllocForZMemRefByDim(dims, layout, qtype, op, rewriter);
    Value initValue = create.math.constant(getElementType(res.getType()), 0);
    create.krnl.memset(res, initValue, /*delayed=*/true);
  }
  return res;
}

/// Emit instructions to allocate a buffer to store original dimensions.
Value insertShapeMemRefI64(
    PatternRewriter &rewriter, Location loc, ArrayRef<IndexExpr> originalDims) {
  MultiDialectBuilder<KrnlBuilder, MathBuilder, MemRefBuilder> create(
      rewriter, loc);
  MemRefType shapeMemRefType = MemRefType::get(
      {static_cast<int64_t>(originalDims.size())}, rewriter.getIntegerType(64));
  Value shapeMemRef = create.mem.alignedAlloc(shapeMemRefType);
  for (uint64_t i = 0; i < originalDims.size(); ++i) {
    Value dim =
        create.math.cast(rewriter.getI64Type(), originalDims[i].getValue());
    create.krnl.storeIE(dim, shapeMemRef, {LitIE(i)});
  }
  return shapeMemRef;
}

/// Get the corresponding MemRefType and layout of a given ZTensorType.
ZMemRefType convertZTensorToMemRefType(Type type) {
  ZMemRefType resZMemRefType;
  if (mlir::isa<TensorType>(type)) {
    OpBuilder b(type.getContext());
    RankedTensorType tensorType = mlir::dyn_cast<RankedTensorType>(type);
    assert(tensorType && "expected only ranked shapes");
    ArrayRef<int64_t> shape = tensorType.getShape();
    Type elementType = tensorType.getElementType();
    int64_t rank = shape.size();
    if (tensorType.getEncoding()) {
      // Obtain element type.
      ZTensorEncodingAttr::QuantizedType qtype = getZTensorQuantizedType(type);
      if (qtype == ZTensorEncodingAttr::QuantizedType::DLFLOAT16)
        elementType = b.getF16Type();
      else if (qtype == ZTensorEncodingAttr::QuantizedType::INT8)
        elementType = b.getI8Type();
      else if (qtype == ZTensorEncodingAttr::QuantizedType::WEIGHTS)
        elementType = b.getI8Type();
      else
        elementType = b.getF16Type();
      // Obtain affine map.
      AffineExpr constExpr0 = getAffineConstantExpr(0, b.getContext());
      AffineExpr constExpr31 = getAffineConstantExpr(31, b.getContext());
      AffineExpr constE2Block = getAffineConstantExpr(32, b.getContext());
      AffineExpr constE1Block = getAffineConstantExpr(64, b.getContext());
      if (qtype == ZTensorEncodingAttr::QuantizedType::INT8) {
        // For quantized i8, 128 cells per stick.
        constE1Block = getAffineConstantExpr(128, b.getContext());
      } else if (qtype == ZTensorEncodingAttr::QuantizedType::WEIGHTS) {
        // WEIGHTS has two vectors interleaved, therefore only 64 cells vs 128
        // Due to this interleaving, number_of_sticks is halved, but must be
        // rounded up to stay even for proper interleaving.
        constE2Block = getAffineConstantExpr(64, b.getContext());
      }

      unsigned e4, e3, e2, e1;
      AffineExpr n, c, h, w, res32, res64;
      SmallVector<AffineExpr, 6> dimExpr;

      ZTensorEncodingAttr::DataLayout layout = getZTensorLayout(tensorType);
      if (layout == ZTensorEncodingAttr::DataLayout::_1D) {
        // (e1) -> (1, 1, 1, e1) -> (1, ceil(e1/64), 1, 1, 32, 64)
        e1 = 0;
        n = constExpr0;
        h = b.getAffineDimExpr(e1).floorDiv(constE1Block);
        w = constExpr0;
        c = constExpr0;
        res32 = constExpr31;
        res64 = b.getAffineDimExpr(e1) % constE1Block;
      } else if (layout == ZTensorEncodingAttr::DataLayout::_2D) {
        // (e2, e1) -> (1, 1, e2, e1) -> (1, ceil(e1/64), 1, ceil(e2/32), 32
        // 64)
        e2 = 0;
        e1 = 1;
        n = constExpr0;
        h = b.getAffineDimExpr(e1).floorDiv(constE1Block);
        w = constExpr0;
        c = b.getAffineDimExpr(e2).floorDiv(constE2Block);
        res32 = b.getAffineDimExpr(e2) % constE2Block;
        res64 = b.getAffineDimExpr(e1) % constE1Block;
      } else if (layout == ZTensorEncodingAttr::DataLayout::_3D) {
        // (e3, e2, e1) -> (1, e3, e2, e1)
        // -> (1, ceil(e1/64), e3, ceil(e2/32), 32, 64)
        e3 = 0;
        e2 = 1;
        e1 = 2;
        n = constExpr0;
        h = b.getAffineDimExpr(e1).floorDiv(constE1Block);
        w = b.getAffineDimExpr(e3);
        c = b.getAffineDimExpr(e2).floorDiv(constE2Block);
        res32 = b.getAffineDimExpr(e2) % constE2Block;
        res64 = b.getAffineDimExpr(e1) % constE1Block;
      } else if (layout == ZTensorEncodingAttr::DataLayout::_4D) {
        // (e4, e3, e2, e1) -> (e4, ceil(e1/64), e3, ceil(e2/32), 32, 64)
        e4 = 0;
        e3 = 1;
        e2 = 2;
        e1 = 3;
        n = b.getAffineDimExpr(e4);
        h = b.getAffineDimExpr(e1).floorDiv(constE1Block);
        w = b.getAffineDimExpr(e3);
        c = b.getAffineDimExpr(e2).floorDiv(constE2Block);
        res32 = b.getAffineDimExpr(e2) % constE2Block;
        res64 = b.getAffineDimExpr(e1) % constE1Block;
      } else if (layout == ZTensorEncodingAttr::DataLayout::_2DS) {
        // (e4, e1) -> (e4, 1, 1, e1) -> (e4, ceil(e1/64), 1, 1, 32, 64)
        e4 = 0;
        e1 = 1;
        n = b.getAffineDimExpr(e4);
        h = b.getAffineDimExpr(e1).floorDiv(constE1Block);
        w = constExpr0;
        c = constExpr0;
        res32 = constExpr31;
        res64 = b.getAffineDimExpr(e1) % constE1Block;
      } else if (layout == ZTensorEncodingAttr::DataLayout::_3DS) {
        // (e4, e2, e1) -> (e4, 1, e2, e1)
        // -> (e4, ceil(e1/64), 1, ceil(e2/32), 32, 64)
        e4 = 0;
        e2 = 1;
        e1 = 2;
        n = b.getAffineDimExpr(e4);
        h = b.getAffineDimExpr(e1).floorDiv(constE1Block);
        w = constExpr0;
        c = b.getAffineDimExpr(e2).floorDiv(constE2Block);
        res32 = b.getAffineDimExpr(e2) % constE2Block;
        res64 = b.getAffineDimExpr(e1) % constE1Block;
      } else if (layout == ZTensorEncodingAttr::DataLayout::_4DS) {
        // for normal
        // (e4, e3, e2, e1)
        // -> (e4, ceil(e1/64), e3, ceil(e2/32), 32, 64)
        // for bidirectional rnn
        // (e4, e3, e2, e1)
        // -> (e4, ceil((2 * PADDED(e1))/64), e3, ceil(e2/32), 32, 64)
        assert((shape[1] == 1 || shape[1] == 2) &&
               "wrong direction dimension size");
        e4 = 0;
        e3 = 1;
        e2 = 2;
        e1 = 3;
        n = b.getAffineDimExpr(e4);
        if (shape[1] == 1) {
          h = b.getAffineDimExpr(e1).floorDiv(constE1Block);
        } else {
          AffineExpr padded_e1 =
              b.getAffineDimExpr(e1).ceilDiv(constE1Block) * constE1Block;
          h = (2 * padded_e1).floorDiv(constE1Block);
        }
        w = b.getAffineDimExpr(e3);
        c = b.getAffineDimExpr(e2).floorDiv(constE2Block);
        res32 = b.getAffineDimExpr(e2) % constE2Block;
        res64 = b.getAffineDimExpr(e1) % constE1Block;
      } else if (layout == ZTensorEncodingAttr::DataLayout::NHWC) {
        // (e4, e3, e2, e1) -> (e4, ceil(e1/64), e3, ceil(e2/32), 32, 64)
        e4 = 0;
        e3 = 1;
        e2 = 2;
        e1 = 3;
        n = b.getAffineDimExpr(e4);
        h = b.getAffineDimExpr(e1).floorDiv(constE1Block);
        w = b.getAffineDimExpr(e3);
        c = b.getAffineDimExpr(e2).floorDiv(constE2Block);
        res32 = b.getAffineDimExpr(e2) % constE2Block;
        res64 = b.getAffineDimExpr(e1) % constE1Block;
      } else if (layout == ZTensorEncodingAttr::DataLayout::NCHW) {
        // (e4, e3, e2, e1) -> (e4, ceil(e2/64), e1, ceil(e3/32), 32, 64)
        llvm_unreachable("Not tested yet");
        e4 = 0;
        e3 = 1;
        e2 = 2;
        e1 = 3;
        n = b.getAffineDimExpr(e4);
        h = b.getAffineDimExpr(e2).floorDiv(constE1Block);
        w = b.getAffineDimExpr(e1);
        c = b.getAffineDimExpr(e3).floorDiv(constE2Block);
        res32 = b.getAffineDimExpr(e3) % constE2Block;
        res64 = b.getAffineDimExpr(e2) % constE1Block;
      } else if (layout == ZTensorEncodingAttr::DataLayout::HWCK) {
        // HWCK (e4, e3, e2, e1) -> KHWC (ceil(e1/64), e4,, e3, ceil(e2/32),
        // 32, 64)
        e4 = 0;
        e3 = 1;
        e2 = 2;
        e1 = 3;
        n = b.getAffineDimExpr(e1).floorDiv(constE1Block);
        h = b.getAffineDimExpr(e4);
        w = b.getAffineDimExpr(e3);
        c = b.getAffineDimExpr(e2).floorDiv(constE2Block);
        res32 = b.getAffineDimExpr(e2) % constE2Block;
        res64 = b.getAffineDimExpr(e1) % constE1Block;
      } else if (layout == ZTensorEncodingAttr::DataLayout::FICO) {
        // (e4, e3, e2, e1) -> (e4, 4*ceil(e1/4/64), e3, ceil(e2/32), 32, 64)
        assert(!ShapedType::isDynamic(shape[rank - 1]) &&
               (shape[rank - 1] % 4) == 0 &&
               "wrong concatenated dimension size");
        int64_t s = shape[rank - 1] / 4;
        // ((s + 64 - 1) / 64) * 64;
        int64_t s_pad = ceil(static_cast<double>(s) / 64) * 64;
        int64_t pad_size = s_pad - s;
        AffineExpr constExprS = getAffineConstantExpr(s, b.getContext());
        if (rank == 2) {
          e2 = 0;
          e1 = 1;
          w = constExpr0;
        } else if (rank == 3) {
          e3 = 0;
          e2 = 1;
          e1 = 2;
          w = b.getAffineDimExpr(e3);
        } else {
          llvm_unreachable("Unsupported rank in ZDNN_FICO layout");
        }
        n = constExpr0;
        // shape[0] is the direction dimension for LSTM, and should be 1 or 2
        assert((shape[0] == 1 || shape[0] == 2) &&
               "wrong direction dimension size");
        h = (((rank == 2) ? shape[0] : 1) *
             (b.getAffineDimExpr(e1) +
                 pad_size * (b.getAffineDimExpr(e1).floorDiv(constExprS))))
                .floorDiv(constE1Block);
        c = b.getAffineDimExpr(e2).floorDiv(constE2Block);
        res32 = b.getAffineDimExpr(e2) % constE2Block;
        res64 = (b.getAffineDimExpr(e1) +
                    pad_size * (b.getAffineDimExpr(e1).floorDiv(constExprS))) %
                constE1Block;
      } else if (layout == ZTensorEncodingAttr::DataLayout::ZRH) {
        // (e4, e3, e2, e1) -> (e4, 3*ceil(e1/4/64), e3, ceil(e2/32), 32, 64)
        int64_t hidden_size = shape[rank - 1];
        assert(hidden_size > 0 &&
               "Dynamic dimension in hidden_size not supported "
               "in affine_map generation.");
        assert((hidden_size % 3) == 0 && "wrong concatenated dimension size.");
        int64_t s = hidden_size / 3;
        int64_t s_pad =
            ceil(static_cast<float>(s) / 64) * 64; // ((s + 64 - 1) / 64) * 64;
        int64_t pad_size = s_pad - s;
        AffineExpr constExprS = getAffineConstantExpr(s, b.getContext());
        if (rank == 2) {
          e2 = 0;
          e1 = 1;
          w = constExpr0;
        } else if (rank == 3) {
          e3 = 0;
          e2 = 1;
          e1 = 2;
          w = b.getAffineDimExpr(e3);
        } else {
          llvm_unreachable("Unsupported rank in ZDNN_ZRH layout");
        }
        n = constExpr0;
        // shape[0] is the direction dimension for GRU, and should be 1 or 2
        assert((shape[0] == 1 || shape[0] == 2) &&
               "wrong direction dimension size");
        h = (((rank == 2) ? shape[0] : 1) *
             (b.getAffineDimExpr(e1) +
                 pad_size * (b.getAffineDimExpr(e1).floorDiv(constExprS))))
                .floorDiv(constE1Block);
        c = b.getAffineDimExpr(e2).floorDiv(constE2Block);
        res32 = b.getAffineDimExpr(e2) % constE2Block;
        res64 = (b.getAffineDimExpr(e1) +
                    pad_size * (b.getAffineDimExpr(e1).floorDiv(constExprS))) %
                constE1Block;
      } else if (layout == ZTensorEncodingAttr::DataLayout::BFICO) {
        llvm_unreachable("Unsupported layout yet");
      } else if (layout == ZTensorEncodingAttr::DataLayout::BZRH) {
        llvm_unreachable("Unsupported layout yet");
      } else
        llvm_unreachable("Unsupported layout");

      dimExpr.emplace_back(n);
      dimExpr.emplace_back(h);
      dimExpr.emplace_back(w);
      dimExpr.emplace_back(c);
      dimExpr.emplace_back(res32);
      dimExpr.emplace_back(res64);
      AffineMap smap = AffineMap::get(rank, 0, dimExpr, b.getContext());
      // Output type is F16 for zAIU.
      MemRefType outType = MemRefType::get(shape, elementType);
      resZMemRefType.value =
          MemRefType::Builder(outType).setLayout(AffineMapAttr::get(smap));
      resZMemRefType.layout = convertZTensorDataLayoutToStringAttr(b, layout);
    } else { // Does not have tensorType.getEncoding().
      resZMemRefType.value = MemRefType::get(shape, elementType);
    }
  } else { // Not mlir::isa<TensorType>(type).
    resZMemRefType.value = mlir::dyn_cast<MemRefType>(type);
  }
  return resZMemRefType;
}

//===----------------------------------------------------------------------===//
// Lower ZHigh Stick to ZLow Stick
//===----------------------------------------------------------------------===//

// Support for flatten ztensor

struct ZHighToZLowStickOpLowering : public ConversionPattern {
  ZHighToZLowStickOpLowering(TypeConverter &typeConverter, MLIRContext *ctx)
      : ConversionPattern(
            typeConverter, ZHighStickOp::getOperationName(), 1, ctx) {}

  LogicalResult matchAndRewrite(Operation *op, ArrayRef<Value> operands,
      ConversionPatternRewriter &rewriter) const final {
    Location loc = op->getLoc();
    ZHighStickOp stickOp = mlir::cast<ZHighStickOp>(op);

    ZHighStickOpAdaptor operandAdaptor(operands);
    Value input = operandAdaptor.getIn();
    StringAttr layout = stickOp.getLayoutAttr();
    IntegerAttr noSaturation = stickOp.getNoSaturationAttr();

    MultiDialectBuilder<OnnxBuilder, IndexExprBuilderForKrnl> create(
        rewriter, loc);
    ZHighStickOpShapeHelper shapeHelper(op, operands, &create.krnlIE);
    shapeHelper.computeShapeAndAssertOnFailure();

    // Convert ZTensor type to MemRefType.
    ZMemRefType zMemRefType =
        convertZTensorToMemRefType(*op->result_type_begin());

    // Allocate a buffer for the result MemRef.
    Value alloc = insertAllocForZMemRef(
        zMemRefType, shapeHelper.getOutputDims(), op, rewriter);
    if (isNHWCLayout(layout)) {
      if (!nnpaDisableCompilerStickUnstick) {
        // Compiler-generated stick hasn't supported NCHW yet.
        // Explicitly transpose NCHW to NHWC.
        input = create.onnx.toMemref(
            create.onnx.transposeInt64(input, ArrayRef<int64_t>({0, 2, 3, 1})));
      } else
        // Otherwise, we can directly stickify from NCHW.
        // Set pre-transformed layout to NCHW.
        layout = getNCHWLayoutAttr(rewriter);
    }

    // Else, emit a ZLow operation.
    ZLowStickOp::create(rewriter, loc, input, alloc, layout, noSaturation);
    rewriter.replaceOp(op, alloc);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Lower ZHigh StickForLSTM to ZLow StickForLSTM
//===----------------------------------------------------------------------===//

struct ZHighToZLowStickForLSTMOpLowering : public ConversionPattern {
  ZHighToZLowStickForLSTMOpLowering(
      TypeConverter &typeConverter, MLIRContext *ctx)
      : ConversionPattern(
            typeConverter, ZHighStickForLSTMOp::getOperationName(), 1, ctx) {}

  LogicalResult matchAndRewrite(Operation *op, ArrayRef<Value> operands,
      ConversionPatternRewriter &rewriter) const final {
    Location loc = op->getLoc();
    ZHighStickForLSTMOpAdaptor operandAdaptor(operands);

    IndexExprBuilderForKrnl createKrnlIE(rewriter, loc);
    ZHighStickForLSTMOpShapeHelper shapeHelper(op, operands, &createKrnlIE);
    shapeHelper.computeShapeAndAssertOnFailure();

    // Convert ZTensor type to MemRefType.
    ZMemRefType zMemRefType =
        convertZTensorToMemRefType(*op->result_type_begin());

    // Allocate a buffer for the result MemRef.
    Value alloc = insertAllocForZMemRef(
        zMemRefType, shapeHelper.getOutputDims(), op, rewriter);

    // Emit a ZLow operation.
    ZLowStickForLSTMOp::create(rewriter, loc, operandAdaptor.getFGate(),
        operandAdaptor.getIGate(), operandAdaptor.getCGate(),
        operandAdaptor.getOGate(), alloc);

    rewriter.replaceOp(op, alloc);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Lower ZHigh StickForGRU to ZLow StickForGRU
//===----------------------------------------------------------------------===//

struct ZHighToZLowStickForGRUOpLowering : public ConversionPattern {
  ZHighToZLowStickForGRUOpLowering(
      TypeConverter &typeConverter, MLIRContext *ctx)
      : ConversionPattern(
            typeConverter, ZHighStickForGRUOp::getOperationName(), 1, ctx) {}

  LogicalResult matchAndRewrite(Operation *op, ArrayRef<Value> operands,
      ConversionPatternRewriter &rewriter) const final {
    Location loc = op->getLoc();
    ZHighStickForGRUOpAdaptor operandAdaptor(operands);

    IndexExprBuilderForKrnl createKrnlIE(rewriter, loc);
    ZHighStickForGRUOpShapeHelper shapeHelper(op, operands, &createKrnlIE);
    shapeHelper.computeShapeAndAssertOnFailure();

    // Convert ZTensor type to MemRefType.
    ZMemRefType zMemRefType =
        convertZTensorToMemRefType(*op->result_type_begin());

    // Allocate a buffer for the result MemRef.
    Value alloc = insertAllocForZMemRef(
        zMemRefType, shapeHelper.getOutputDims(), op, rewriter);

    // Emit a ZLow operation.
    ZLowStickForGRUOp::create(rewriter, loc, operandAdaptor.getZGate(),
        operandAdaptor.getRGate(), operandAdaptor.getHGate(), alloc);

    rewriter.replaceOp(op, alloc);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Lower ZHigh QuantizedStick to ZLow QuantizedStick
//===----------------------------------------------------------------------===//

struct ZHighToZLowQuantizedStickOpLowering : public ConversionPattern {
  ZHighToZLowQuantizedStickOpLowering(TypeConverter &typeConverter,
      MLIRContext *ctx, bool enableSIMD, bool enableParallel)
      : ConversionPattern(
            typeConverter, ZHighQuantizedStickOp::getOperationName(), 1, ctx) {
    this->enableSIMD = enableSIMD;
    this->enableParallel = enableParallel;
  }

  LogicalResult matchAndRewrite(Operation *op, ArrayRef<Value> operands,
      ConversionPatternRewriter &rewriter) const final {
    Location loc = op->getLoc();
    auto qstickOp = cast<ZHighQuantizedStickOp>(op);

    ZHighQuantizedStickOpAdaptor operandAdaptor(operands);
    Value X = operandAdaptor.getIn();
    Value XRecScale = operandAdaptor.getInRecScale();
    Value XOffset = operandAdaptor.getInOffset();
    StringAttr layout = qstickOp.getLayoutAttr();
    StringAttr quantizedType = qstickOp.getQuantizedTypeAttr();
    bool symmetricMode = qstickOp.getSymMode() != 0;

    MultiDialectBuilder<IndexExprBuilderForKrnl, KrnlBuilder, MathBuilder,
        MemRefBuilder, OnnxBuilder, ZLowBuilder>
        create(rewriter, loc);
    ZHighQuantizedStickOpShapeHelper shapeHelper(op, operands, &create.krnlIE);
    shapeHelper.computeShapeAndAssertOnFailure();

    // Convert ZTensor type to MemRefType.
    ZMemRefType zMemRefType =
        convertZTensorToMemRefType(*op->result_type_begin());

    Type i8Ty = rewriter.getIntegerType(8);
    Type f32Ty = rewriter.getF32Type();
    MemRefType scalarF32MemRefTy = MemRefType::get({}, f32Ty);
    MemRefType scalarI8MemRefTy = MemRefType::get({}, i8Ty);

    // Compute rec_scale and offset.
    Value recScale = nullptr;
    Value offset = nullptr;
    if (!isNoneValue(XRecScale))
      recScale = create.krnl.load(XRecScale);
    if (!isNoneValue(XOffset))
      offset = create.krnl.load(XOffset);

    // Find out more about the original input tensor.
    Type inputOriginalType = op->getOperand(0).getType();
    StringAttr xLayout = getZTensorLayoutAttr(rewriter, inputOriginalType);
    bool xIsZTensorOfDLF16 = (xLayout != nullptr);

    if (!recScale && !offset) {
      if (symmetricMode) {
        if (xIsZTensorOfDLF16) {
          llvm_unreachable("Does not support symmetric quantization for a "
                           "ztensor at this moment");
        }
        offset = create.math.constant(f32Ty, 0.0);
        emitSymmetricQuantRecscaleToScalar(
            rewriter, loc, op, X, 8, recScale, enableSIMD, enableParallel);
      } else {
        // Get layout of the defining operation of X. Do not checking that we
        // have a supported z tensor, as this checking will be performed in
        // emitDynamicQuantizationLinearMinMaxFromStickifiedInput, when called.
        // Compute min/max.
        Value inputMin, inputMax;
        if (xIsZTensorOfDLF16) {
          // Call will test that we can handle the specific xLayout.
          emitDynamicQuantizationLinearMinMaxFromStickifiedInput(rewriter, loc,
              op, X, xLayout, inputMin, inputMax, enableSIMD, enableParallel);
        } else {
          // Proceed with computing min/max using normal tensor of normal types.
          assert(xLayout == nullptr && "expected no layout");
          emitDynamicQuantizationLinearMinMax(rewriter, loc, op, X, inputMin,
              inputMax, enableSIMD, enableParallel);
        }
        // Compute scale & zero point. NNPA uses signed i8 so QMax is 127 and
        // QMin is -128.
        Value scale, quantizedOffset;
        Value qMax = create.math.constant(f32Ty, 127.0);
        Value qMin = create.math.constant(f32Ty, -128.0);
        emitDynamicQuantizationLinearScalarParametersFromMinMax(rewriter, loc,
            op, scalarF32MemRefTy, scalarI8MemRefTy, inputMin, inputMax, qMin,
            qMax, scale, offset, quantizedOffset, /*want zero point*/ true,
            enableParallel);
        // Compute recScale.
        Value one = create.math.constant(f32Ty, 1.0);
        recScale = create.math.div(one, scale);
      }
    }

    // MemRefs for recScale and offset.
    Value memrefRecScale = create.mem.alignedAlloc(scalarF32MemRefTy);
    create.krnl.store(recScale, memrefRecScale);
    Value memrefOffset = create.mem.alignedAlloc(scalarF32MemRefTy);
    create.krnl.store(offset, memrefOffset);

    if (xIsZTensorOfDLF16) {
      // Already stickified.
      rewriter.replaceOp(op, {X, memrefRecScale, memrefOffset});
      return success();
    }

    // Allocate a buffer for the result MemRef.
    Value alloc = insertAllocForZMemRef(
        zMemRefType, shapeHelper.getOutputDims(), op, rewriter);
    // Emit a ZLow operation.
    if (quantizedType.getValue().equals_insensitive(QTYPE_DLFLOAT16)) {
      // Use normal stickification for dlfloat16 type so that we can flexibly
      // switch between compiler-generated and zdnn stick.
      create.zlow.stick(X, alloc, layout, IntegerAttr());
    } else {
      create.zlow.quantizedStick(
          X, memrefRecScale, memrefOffset, alloc, layout, quantizedType);
    }
    rewriter.replaceOp(op, {alloc, memrefRecScale, memrefOffset});
    return success();
  }

private:
  bool enableSIMD = false;
  bool enableParallel = false;
};

//===----------------------------------------------------------------------===//
// Lower ZHigh Unstick to ZLow Unstick
//===----------------------------------------------------------------------===//

struct ZHighToZLowUnstickOpLowering : public ConversionPattern {
  ZHighToZLowUnstickOpLowering(TypeConverter &typeConverter, MLIRContext *ctx)
      : ConversionPattern(
            typeConverter, ZHighUnstickOp::getOperationName(), 1, ctx) {}

  LogicalResult matchAndRewrite(Operation *op, ArrayRef<Value> operands,
      ConversionPatternRewriter &rewriter) const final {
    Location loc = op->getLoc();

    ZHighUnstickOpAdaptor operandAdaptor(operands);
    Value input = operandAdaptor.getIn();

    // Get layout attribute. Do not get it from the input in OpAdaptor since
    // that input is the converted type, i.e. MemRefType. Get directly from
    // Operation instead where the type is TensorType that has the layout
    // encoding attribute.
    StringAttr layout =
        getZTensorLayoutAttr(rewriter, op->getOperand(0).getType());

    MultiDialectBuilder<OnnxBuilder, IndexExprBuilderForKrnl> create(
        rewriter, loc);
    ZHighUnstickOpShapeHelper shapeHelper(op, operands, &create.krnlIE);
    shapeHelper.computeShapeAndAssertOnFailure();

    // Convert ZTensor type to MemRefType.
    ZMemRefType zMemRefType =
        convertZTensorToMemRefType(*op->result_type_begin());

    // Allocate a buffer for the result MemRef.
    // Since march=arch15, HW Stick/Unstick may be more efficient with 4k
    // allocated pages for CPU data as well, or ensure that allocated data here
    // is 4K aligned.
    Value alloc = nullptr;
    if (isNHWCLayout(layout)) {
      if (!nnpaDisableCompilerStickUnstick) {
        // Compiler-generated unstick hasn't supported NCHW yet.
        // This code allocates a NHWC buffer. It gets dims from the NCHW input.
        SmallVector<IndexExpr> dimList;
        dimList.emplace_back(shapeHelper.getOutputDims()[0]);
        dimList.emplace_back(shapeHelper.getOutputDims()[2]);
        dimList.emplace_back(shapeHelper.getOutputDims()[3]);
        dimList.emplace_back(shapeHelper.getOutputDims()[1]);
        MultiDialectBuilder<MemRefBuilder> create(rewriter, loc);
        MemRefType resType = zMemRefType.value;
        ArrayRef<int64_t> shape = resType.getShape();
        alloc = create.mem.alignedAlloc(
            MemRefType::get({shape[0], shape[2], shape[3], shape[1]},
                resType.getElementType()),
            dimList);
      } else {
        // Otherwise, we can directly stickify from NCHW.
        // Set pre-transformed layout to NCHW.
        layout = getNCHWLayoutAttr(rewriter);
      }
    }
    if (alloc == nullptr)
      // Memory for output (which is not in stick format) so use normal
      // alignment.
      alloc = insertAllocForZMemRef(zMemRefType, shapeHelper.getOutputDims(),
          op, rewriter, MemRefBuilder::defaultAlign);

    // Emit a ZLow operation.
    ZLowUnstickOp::create(rewriter, loc, input, alloc, layout);
    if (isNHWCLayout(layout) && !nnpaDisableCompilerStickUnstick)
      // Compiler-generated unstick hasn't supported NCHW yet.
      // Explicitly transpose NHWC to NCHW.
      alloc =
          create.onnx.transposeInt64(alloc, ArrayRef<int64_t>({0, 3, 1, 2}));
    rewriter.replaceOp(op, alloc);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Lower ZHigh Stickified Constant to KrnlGlobal
//===----------------------------------------------------------------------===//

struct ZHighToZLowStickifiedConstantOpLowering : public ConversionPattern {
  static int constantID;
  ZHighToZLowStickifiedConstantOpLowering(
      TypeConverter &typeConverter, MLIRContext *ctx)
      : ConversionPattern(typeConverter,
            ZHighStickifiedConstantOp::getOperationName(), 1, ctx) {}

  LogicalResult matchAndRewrite(Operation *op, ArrayRef<Value> operands,
      ConversionPatternRewriter &rewriter) const final {
    Location loc = op->getLoc();
    ZHighStickifiedConstantOp stickifiedConstOp =
        llvm::dyn_cast<ZHighStickifiedConstantOp>(op);

    // Convert ZTensor type to MemRefType.
    ZMemRefType zMemRefType =
        convertZTensorToMemRefType(*op->result_type_begin());

    // Normalize MemRefType to get a static shape.
    assert(mlir::cast<MemRefType>(zMemRefType.value).getNumDynamicDims() == 0 &&
           "MemRefType has dynamic dimensions");
    MemRefType normalizedType =
        affine::normalizeMemRefType(mlir::cast<MemRefType>(zMemRefType.value));
    ArrayRef<int64_t> normalizedShape = normalizedType.getShape();

    // Validate the stickified tensor.
    Attribute valueAttr = stickifiedConstOp.getValueAttr();
    int64_t sizeInBytes = getMemRefEltSizeInBytes(normalizedType);
    sizeInBytes *= normalizedType.getNumElements();
    if (auto denseAttr = mlir::dyn_cast_or_null<DenseElementsAttr>(valueAttr)) {
      ArrayRef<char> data = denseAttr.getRawData();
      if (denseAttr.isSplat()) {
        // Constant ztensor's buffer is tensor<sizeInBytes x i8>.
        int8_t v = denseAttr.getSplatValue<int8_t>();
        // NNPA does not work with a splat buffer.
        // Expand the memory buffer for NNPA by using DenseResourceElementsAttr.
        valueAttr = getDenseResourceElementsAttrOfValue(
            rewriter, stickifiedConstOp, v, sizeInBytes);
      } else {
        assert(
            (data.size() == static_cast<uint64_t>(sizeInBytes)) &&
            "The stickified tensor's buffer size and MemRef's size mismatched");
      }
    } else if (auto resourceAttr =
                   mlir::dyn_cast_or_null<DenseResourceElementsAttr>(
                       valueAttr)) {
      auto blob = resourceAttr.getRawHandle().getBlob();
      assert(blob && "Expecting dense resource with a valid blob");
      ArrayRef<char> data = blob->getData();
      assert(
          (data.size() == static_cast<uint64_t>(sizeInBytes)) &&
          "The stickified tensor's buffer size and MemRef's size mismatched");
    } else {
      llvm_unreachable("Unsupported ElementsAttr");
    }

    // Create a KrnlGlobalOp.
    KrnlGlobalOp constantGlobal =
        KrnlGlobalOp::create(rewriter, loc, zMemRefType.value,
            /*shape=*/
            rewriter.getI64ArrayAttr(normalizedShape),
            /*name=*/
            rewriter.getStringAttr(
                "constant_stickify_" + std::to_string(constantID)),
            /*value=*/valueAttr,
            /*offset=*/nullptr,
            /*alignment=*/stickifiedConstOp.getAlignmentAttr());

    // Increment constant ID:
    constantID++;

    rewriter.replaceOp(op, constantGlobal.getResult());
    return success();
  }
};

int ZHighToZLowStickifiedConstantOpLowering::constantID = 0;

template <typename OP_TYPE>
struct ZLowOpFor {
  using Op = void;
};

//===----------------------------------------------------------------------===//
// Lower ZHigh binary ops to ZLow.
//===----------------------------------------------------------------------===//

template <>
struct ZLowOpFor<ZHighAddOp> {
  using Op = ZLowAddOp;
};

template <>
struct ZLowOpFor<ZHighSubOp> {
  using Op = ZLowSubOp;
};

template <>
struct ZLowOpFor<ZHighMulOp> {
  using Op = ZLowMulOp;
};

template <>
struct ZLowOpFor<ZHighDivOp> {
  using Op = ZLowDivOp;
};

template <>
struct ZLowOpFor<ZHighMinOp> {
  using Op = ZLowMinOp;
};

template <>
struct ZLowOpFor<ZHighMaxOp> {
  using Op = ZLowMaxOp;
};

template <typename OP_TYPE>
struct ZHighToZLowBinaryOpLowering : public ConversionPattern {
  ZHighToZLowBinaryOpLowering(TypeConverter &typeConverter, MLIRContext *ctx)
      : ConversionPattern(typeConverter, OP_TYPE::getOperationName(), 1, ctx) {}

  LogicalResult matchAndRewrite(Operation *op, ArrayRef<Value> operands,
      ConversionPatternRewriter &rewriter) const final {
    Location loc = op->getLoc();
    Value inputA = operands[0];
    Value inputB = operands[1];

    // Helper builders.
    MultiDialectBuilder<IndexExprBuilderForKrnl> create(rewriter, loc);

    // Convert ZTensor type to MemRefType.
    ZMemRefType zMemRefType =
        convertZTensorToMemRefType(*op->result_type_begin());

    // Shape helper.
    ZHighBinaryOpShapeHelper shapeHelper(op, operands, &create.krnlIE);
    shapeHelper.computeShapeAndAssertOnFailure();

    // Allocate a buffer for the result MemRef.
    Value alloc = insertAllocForZMemRef(
        zMemRefType, shapeHelper.getOutputDims(), op, rewriter);

    // Get the original shape before it is vanished by lower passes.
    SmallVector<IndexExpr, 4> dims;
    create.krnlIE.getShapeAsDims(inputA, dims);
    Value shape = insertShapeMemRefI64(rewriter, loc, dims);

    ZLowOpFor<OP_TYPE>::Op::create(
        rewriter, loc, inputA, inputB, shape, alloc, zMemRefType.layout);
    rewriter.replaceOp(op, alloc);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Lower ZHigh unary ops to ZLow.
//===----------------------------------------------------------------------===//

template <>
struct ZLowOpFor<ZHighLogOp> {
  using Op = ZLowLogOp;
};

template <>
struct ZLowOpFor<ZHighExpOp> {
  using Op = ZLowExpOp;
};

template <>
struct ZLowOpFor<ZHighSqrtOp> {
  using Op = ZLowSqrtOp;
};

template <>
struct ZLowOpFor<ZHighInvSqrtOp> {
  using Op = ZLowInvSqrtOp;
};

template <>
struct ZLowOpFor<ZHighReluOp> {
  using Op = ZLowReluOp;
};

template <>
struct ZLowOpFor<ZHighGeluOp> {
  using Op = ZLowGeluOp;
};

template <>
struct ZLowOpFor<ZHighTanhOp> {
  using Op = ZLowTanhOp;
};

template <>
struct ZLowOpFor<ZHighSigmoidOp> {
  using Op = ZLowSigmoidOp;
};

template <typename OP_TYPE>
struct ZHighToZLowUnaryOpLowering : public ConversionPattern {
  ZHighToZLowUnaryOpLowering(TypeConverter &typeConverter, MLIRContext *ctx)
      : ConversionPattern(OP_TYPE::getOperationName(), 1, ctx) {}

  LogicalResult matchAndRewrite(Operation *op, ArrayRef<Value> operands,
      ConversionPatternRewriter &rewriter) const final {
    Location loc = op->getLoc();
    Value input = operands[0];

    // Helper builders.
    MultiDialectBuilder<IndexExprBuilderForKrnl> create(rewriter, loc);

    // Convert ZTensor type to MemRefType.
    ZMemRefType zMemRefType =
        convertZTensorToMemRefType(*op->result_type_begin());

    // Shape helper.
    ZHighUnaryOpShapeHelper shapeHelper(op, operands, &create.krnlIE);
    shapeHelper.computeShapeAndAssertOnFailure();
    SmallVector<IndexExpr, 4> &dims = shapeHelper.getOutputDims();

    // Allocate a buffer for the result MemRef.
    Value alloc = insertAllocForZMemRef(zMemRefType, dims, op, rewriter);

    // Get the original shape before it is vanished by lower passes.
    Value shape = insertShapeMemRefI64(rewriter, loc, dims);

    // Emit a ZLow operation.
    ZLowOpFor<OP_TYPE>::Op::create(
        rewriter, loc, input, shape, alloc, zMemRefType.layout);
    rewriter.replaceOp(op, alloc);
    return success();
  }
};

// Reshape operation. Code similar to unary lowering, except that we use the
// operation's specialized shape here.
struct ZHighToZLowReshapeOpLowering : public ConversionPattern {
  ZHighToZLowReshapeOpLowering(TypeConverter &typeConverter, MLIRContext *ctx)
      : ConversionPattern(ZHighReshapeOp::getOperationName(), 1, ctx) {}

  LogicalResult matchAndRewrite(Operation *op, ArrayRef<Value> operands,
      ConversionPatternRewriter &rewriter) const final {
    Location loc = op->getLoc();
    Value input = operands[0];

    // Helper builders.
    MultiDialectBuilder<IndexExprBuilderForKrnl> create(rewriter, loc);

    // Convert ZTensor type to MemRefType.
    ZMemRefType zMemRefType =
        convertZTensorToMemRefType(*op->result_type_begin());

    // Shape helper.
    ZHighReshapeOpShapeHelper shapeHelper(op, operands, &create.krnlIE);
    shapeHelper.computeShapeAndAssertOnFailure();
    SmallVector<IndexExpr, 4> &dims = shapeHelper.getOutputDims();

    // Allocate a buffer for the result MemRef. Follow this pattern to be
    // similar to all the other zlow patterns. Will remove the alloc when
    // lowering zlow.reshape to memref.reinterpret_cast once memrefs are
    // normalized. See code in ReshapeToReinterpretCastPattern.
    Value alloc = insertAllocForZMemRef(zMemRefType, dims, op, rewriter);

    // Note, we do not need to save the shape of the original operation, as this
    // reshape is "no-op" that logically reorganize the shape of the operation
    // into 2 equivalent shapes under their given layout.

    // Emit a ZLow operation.
    ZLowReshapeOp::create(rewriter, loc, input, /* shape,*/ alloc,
        zMemRefType.layout, zMemRefType.layout);
    rewriter.replaceOp(op, alloc);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Lower ZHigh ReduceMax/ReduceMin to ZLow ReduceMax/ReduceMin
//===----------------------------------------------------------------------===//
template <typename OP_TYPE>
struct ZLowReduceOpFor {
  using Op = void;
};

template <>
struct ZLowReduceOpFor<ZHighReduceMaxOp> {
  using Op = ZLowReduceMaxOp;
};

template <>
struct ZLowReduceOpFor<ZHighReduceMinOp> {
  using Op = ZLowReduceMinOp;
};

template <typename OP_TYPE>
struct ZHighToZLowReduceOpLowering : public ConversionPattern {
  ZHighToZLowReduceOpLowering(TypeConverter &typeConverter, MLIRContext *ctx)
      : ConversionPattern(OP_TYPE::getOperationName(), 1, ctx) {}
  LogicalResult matchAndRewrite(Operation *op, ArrayRef<Value> operands,
      ConversionPatternRewriter &rewriter) const final {
    Location loc = op->getLoc();
    Value data = operands[0];

    // Helper builders.
    MultiDialectBuilder<IndexExprBuilderForKrnl, KrnlBuilder, MemRefBuilder>
        create(rewriter, loc);

    // Convert ZTensor type to MemRefType.
    ZMemRefType zMemRefType =
        convertZTensorToMemRefType(*op->result_type_begin());

    // Shape helper.
    ZHighReductionOpShapeHelper<OP_TYPE> shapeHelper(
        op, operands, &create.krnlIE);
    shapeHelper.computeShapeAndAssertOnFailure();

    // Allocate a buffer for the result MemRef.
    Value alloc = insertAllocForZMemRef(
        zMemRefType, shapeHelper.getOutputDims(), op, rewriter);

    // Get the original shape before it is vanished by lower passes.
    DimsExpr dataDims;
    create.krnlIE.getShapeAsDims(data, dataDims);
    Value shape = insertShapeMemRefI64(rewriter, loc, dataDims);

    // Emit 'alloc' for work_area that is of 4K-aligned 8K bytes.
    Value workArea = create.mem.alignedAlloc(
        MemRefType::get({8 * 1024}, rewriter.getIntegerType(8)), gAlignment);

    // Emit a ZLow operation.
    ZLowReduceOpFor<OP_TYPE>::Op::create(
        rewriter, loc, data, workArea, shape, alloc, zMemRefType.layout);
    rewriter.replaceOp(op, alloc);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Lower ZHigh Softmax to ZLow Softmax
//===----------------------------------------------------------------------===//
struct ZHighToZLowSoftmaxOpLowering : public ConversionPattern {
  ZHighToZLowSoftmaxOpLowering(TypeConverter &typeConverter, MLIRContext *ctx)
      : ConversionPattern(
            typeConverter, ZHighSoftmaxOp::getOperationName(), 1, ctx) {}
  LogicalResult matchAndRewrite(Operation *op, ArrayRef<Value> operands,
      ConversionPatternRewriter &rewriter) const final {
    Location loc = op->getLoc();
    ZHighSoftmaxOp softmaxOp = llvm::dyn_cast<ZHighSoftmaxOp>(op);
    ZHighSoftmaxOpAdaptor operandAdaptor(operands);
    Value input = operands[0];

    // Helper builders.
    MultiDialectBuilder<IndexExprBuilderForKrnl, MemRefBuilder> create(
        rewriter, loc);

    // Convert ZTensor type to MemRefType.
    ZMemRefType zMemRefType =
        convertZTensorToMemRefType(*op->result_type_begin());

    // Shape helper.
    ONNXUnaryOpShapeHelper shapeHelper(op, operands, &create.krnlIE);
    shapeHelper.computeShapeAndAssertOnFailure();
    SmallVector<IndexExpr, 4> &dims = shapeHelper.getOutputDims();

    // Allocate a buffer for the result MemRef.
    Value alloc = insertAllocForZMemRef(zMemRefType, dims, op, rewriter);

    // Get the original shape before it is vanished by lower passes.
    Value shape = insertShapeMemRefI64(rewriter, loc, dims);

    // Emit 'alloc' for work_area that is of 4K-aligned 8K bytes.
    Value workArea = create.mem.alignedAlloc(
        MemRefType::get({8 * 1024}, rewriter.getIntegerType(8)), gAlignment);

    // Emit ZLow.softmax.
    ZLowSoftmaxOp::create(rewriter, loc, input, workArea, shape, alloc,
        softmaxOp.getActFuncAttr());
    rewriter.replaceOp(op, alloc);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Lower ZHigh SDPA3D to ZLow SDPA3D
//===----------------------------------------------------------------------===//
struct ZHighToZLowSDPA3DOpLowering : public ConversionPattern {
  ZHighToZLowSDPA3DOpLowering(TypeConverter &typeConverter, MLIRContext *ctx)
      : ConversionPattern(
            typeConverter, ZHighSDPA3DOp::getOperationName(), 1, ctx) {}

  LogicalResult matchAndRewrite(Operation *op, ArrayRef<Value> operands,
      ConversionPatternRewriter &rewriter) const final {
    Location loc = op->getLoc();
    ZHighSDPA3DOpAdaptor operandAdaptor(operands);

    // Helper builders.
    MultiDialectBuilder<IndexExprBuilderForKrnl> create(rewriter, loc);

    // Compute shape.
    ZHighSDPA3DOpShapeHelper shapeHelper(op, operands, &create.krnlIE);
    shapeHelper.computeShapeAndAssertOnFailure();

    // Convert ZTensor type to MemRefType.
    ZMemRefType zMemRefType =
        convertZTensorToMemRefType(*op->result_type_begin());

    // Allocate a buffer for the result MemRef: [s, m, q].
    Value alloc = insertAllocForZMemRef(
        zMemRefType, shapeHelper.getOutputDims(), op, rewriter);

    // Get the original shape: {s, m, n, p, q}.
    Value shapeMemRef =
        insertShapeMemRefI64(rewriter, loc, shapeHelper.allOriginalDims);

    // Get transposeKT attribute from ZHigh op.
    ZHighSDPA3DOp sdpa3dOp = mlir::cast<ZHighSDPA3DOp>(op);
    IntegerAttr transposeKTAttr =
        rewriter.getIntegerAttr(rewriter.getIntegerType(64, /*isSigned=*/true),
            sdpa3dOp.getTransposeKT());

    // Emit zlow.sdpa3d.
    ZLowSDPA3DOp::create(rewriter, loc, operandAdaptor.getQ(),
        operandAdaptor.getKT(), operandAdaptor.getMask(), operandAdaptor.getV(),
        shapeMemRef, transposeKTAttr, alloc);
    rewriter.replaceOp(op, alloc);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Lower ZHigh MeanReduce2D to ZLow MeanReduce2D
//===----------------------------------------------------------------------===//
struct ZHighToZLowMeanReduce2DOpLowering : public ConversionPattern {
  ZHighToZLowMeanReduce2DOpLowering(
      TypeConverter &typeConverter, MLIRContext *ctx)
      : ConversionPattern(
            typeConverter, ZHighMeanReduce2DOp::getOperationName(), 1, ctx) {}
  LogicalResult matchAndRewrite(Operation *op, ArrayRef<Value> operands,
      ConversionPatternRewriter &rewriter) const final {
    Location loc = op->getLoc();
    ZHighMeanReduce2DOpAdaptor operandAdaptor(operands);
    Value input = operandAdaptor.getInput();

    // Helper builders.
    MultiDialectBuilder<IndexExprBuilderForKrnl> create(rewriter, loc);

    // Convert ZTensor type to MemRefType.
    ZMemRefType zMemRefType =
        convertZTensorToMemRefType(*op->result_type_begin());

    // Compute shape.
    ZHighMeanReduce2DOpShapeHelper shapeHelper(op, operands, &create.krnlIE);
    shapeHelper.computeShapeAndAssertOnFailure();

    // Get the original shape before it is vanished by lower passes.
    SmallVector<IndexExpr, 4> dims;
    create.krnlIE.getShapeAsDims(input, dims);
    Value shape = insertShapeMemRefI64(rewriter, loc, dims);

    // Allocate a buffer for the result MemRef.
    Value alloc = insertAllocForZMemRef(
        zMemRefType, shapeHelper.getOutputDims(), op, rewriter);

    ZLowMeanReduce2DOp::create(rewriter, loc, input, shape, alloc);
    rewriter.replaceOp(op, alloc);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Lower ZHigh Pool2D to ZLow Pool2D
//===----------------------------------------------------------------------===//
template <typename ZHIGH_POOLOP, typename ZLOW_POOLOP>
struct ZHighToZLowPool2DOpLowering : public ConversionPattern {
  ZHighToZLowPool2DOpLowering(TypeConverter &typeConverter, MLIRContext *ctx)
      : ConversionPattern(
            typeConverter, ZHIGH_POOLOP::getOperationName(), 1, ctx) {}
  LogicalResult matchAndRewrite(Operation *op, ArrayRef<Value> operands,
      ConversionPatternRewriter &rewriter) const final {
    Location loc = op->getLoc();
    auto pool2dOp = llvm::dyn_cast<ZHIGH_POOLOP>(op);
    typename ZHIGH_POOLOP::Adaptor operandAdaptor(operands);

    // Helper builders.
    MultiDialectBuilder<IndexExprBuilderForKrnl> create(rewriter, loc);

    // Compute shape.
    ZHighPoolingOpShapeHelper<ZHIGH_POOLOP> shapeHelper(
        op, operands, &create.krnlIE);
    shapeHelper.computeShapeAndAssertOnFailure();

    // Convert type.
    ZMemRefType zMemRefType =
        convertZTensorToMemRefType(pool2dOp.getResult().getType());

    // Allocate result buffers.
    Value alloc = insertAllocForZMemRef(
        zMemRefType, shapeHelper.getOutputDims(), op, rewriter);

    // Create a buffer to store the original shape information.
    Value shapeMemRef =
        insertShapeMemRefI64(rewriter, loc, shapeHelper.allOriginalDims);

    // Create a zLow op.
    ZLOW_POOLOP::create(rewriter, loc, operandAdaptor.getInput(), shapeMemRef,
        alloc, pool2dOp.getKernelShapeAttr(), pool2dOp.getStridesAttr(),
        pool2dOp.getPaddingTypeAttr());
    rewriter.replaceOp(op, alloc);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Lower ZHigh LeakyRelu to ZLow LeakyRelu
//===----------------------------------------------------------------------===//

struct ZHighToZLowLeakyReluOpLowering : public ConversionPattern {
  ZHighToZLowLeakyReluOpLowering(TypeConverter &typeConverter, MLIRContext *ctx)
      : ConversionPattern(
            typeConverter, ZHighLeakyReluOp::getOperationName(), 1, ctx) {}

  LogicalResult matchAndRewrite(Operation *op, ArrayRef<Value> operands,
      ConversionPatternRewriter &rewriter) const final {
    Location loc = op->getLoc();
    ZHighLeakyReluOp leakyreluOp = llvm::dyn_cast<ZHighLeakyReluOp>(op);
    ZHighLeakyReluOpAdaptor operandAdaptor(operands);

    // Helper builders.
    MultiDialectBuilder<IndexExprBuilderForKrnl> create(rewriter, loc);

    // Convert ZTensor type to MemRefType.
    ZMemRefType zMemRefType =
        convertZTensorToMemRefType(*op->result_type_begin());

    // Shape helper.
    ZHighUnaryOpShapeHelper shapeHelper(op, operands, &create.krnlIE);
    shapeHelper.computeShapeAndAssertOnFailure();
    SmallVector<IndexExpr, 4> &dims = shapeHelper.getOutputDims();

    // Allocate a buffer for the result MemRef.
    Value alloc = insertAllocForZMemRef(zMemRefType, dims, op, rewriter);

    // Get the original shape before it is vanished by lower passes.
    Value shape = insertShapeMemRefI64(rewriter, loc, dims);

    // Attributes.
    FloatAttr alphaVal = leakyreluOp.getAlphaAttr();

    // Emit zlow.leakyrelu.
    ZLowLeakyReluOp::create(rewriter, loc, operandAdaptor.getX(), shape, alloc,
        alphaVal, zMemRefType.layout);
    rewriter.replaceOp(op, alloc);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Lower ZHigh MatMul to ZLow MatMul
//===----------------------------------------------------------------------===//

struct ZHighToZLowMatMulOpLowering : public ConversionPattern {
  ZHighToZLowMatMulOpLowering(TypeConverter &typeConverter, MLIRContext *ctx)
      : ConversionPattern(
            typeConverter, ZHighMatMulOp::getOperationName(), 1, ctx) {}

  LogicalResult matchAndRewrite(Operation *op, ArrayRef<Value> operands,
      ConversionPatternRewriter &rewriter) const final {
    Location loc = op->getLoc();
    ZHighMatMulOp matmulOp = llvm::dyn_cast<ZHighMatMulOp>(op);
    ZHighMatMulOpAdaptor operandAdaptor(operands);

    // Helper builders.
    MultiDialectBuilder<IndexExprBuilderForKrnl> create(rewriter, loc);

    // Compute shape.
    ZHighMatMulOpShapeHelper shapeHelper(op, operands, &create.krnlIE);
    shapeHelper.computeShapeAndAssertOnFailure();

    // Convert ZTensor type to MemRefType.
    ZMemRefType zMemRefType =
        convertZTensorToMemRefType(*op->result_type_begin());

    Value alloc = insertAllocForZMemRef(
        zMemRefType, shapeHelper.getOutputDims(), op, rewriter);

    // Get the original shape before it is vanished by lower passes.
    // Create a 1D MemRef containing necessary dimensions for constructing
    // original shapes.
    // - In case of unstacked: X(m, n) * Y(n, p) + Bias(p)
    // shape is a 1D MemRef (memref<3xindex>) whose items are:
    //   - 1st item: m
    //   - 2nd item: n
    //   - 3rd item: p
    // - In case of stacked: X(s, m, n) * Y(s, n, p) + Bias(s, p)
    //      or broadcasting1: X(m, n) * Y(s, n, p) + Bias(s, p)
    //      or broadcasting23: X(s, m, n) * Y(n, p) + Bias(p)
    // shape is a 1D MemRef (memref<4xindex>) whose items are:
    //   - 1st item: s
    //   - 2nd item: m
    //   - 3rd item: n
    //   - 4th item: p

    Value shapeMemRef =
        insertShapeMemRefI64(rewriter, loc, shapeHelper.allOriginalDims);

    // Prepare optional bias.
    Value bias = operandAdaptor.getB();
    if (mlir::isa<NoneType>(bias.getType())) {
      SmallVector<IndexExpr, 4> resDims, biasDims;
      create.krnlIE.getShapeAsDims(alloc, resDims);
      ZTensorEncodingAttr::DataLayout biasLayout;
      if (shapeHelper.isStacked || shapeHelper.isBroadcasted1) {
        // Bias type is 2DS.
        biasDims.emplace_back(resDims[0]);
        biasDims.emplace_back(resDims[2]);
        biasLayout = ZTensorEncodingAttr::DataLayout::_2DS;
      } else {
        // Bias type is 1D. Get the last dim size.
        biasDims.emplace_back(resDims[resDims.size() - 1]);
        biasLayout = ZTensorEncodingAttr::DataLayout::_1D;
      }
      // Allocate bias.
      bias = insertAllocOrEmitZeroConstant(
          biasDims, biasLayout, op, rewriter, loc);
    }

    // Attributes.
    int64_t bcast1 = (shapeHelper.isBroadcasted1) ? -1 : 0;
    int64_t bcast23 = (shapeHelper.isBroadcasted23) ? -1 : 0;
    int64_t stacked = (shapeHelper.isStacked) ? -1 : 0;
    int64_t transposeA = (matmulOp.getTransposeA() != 0) ? 1 : 0;
    int64_t transposeB = (matmulOp.getTransposeB() != 0) ? 1 : 0;
    IntegerAttr is_bcast1Attr =
        rewriter.getIntegerAttr(rewriter.getIntegerType(64, true), bcast1);
    IntegerAttr is_bcast23Attr =
        rewriter.getIntegerAttr(rewriter.getIntegerType(64, true), bcast23);
    IntegerAttr is_stackedAttr =
        rewriter.getIntegerAttr(rewriter.getIntegerType(64, true), stacked);
    IntegerAttr transposeAAttr =
        rewriter.getIntegerAttr(rewriter.getIntegerType(64, true), transposeA);
    IntegerAttr transposeBAttr =
        rewriter.getIntegerAttr(rewriter.getIntegerType(64, true), transposeB);

    // Emit zlow.matmul.
    ZLowMatMulOp::create(rewriter, loc, operandAdaptor.getX(),
        operandAdaptor.getY(), bias, shapeMemRef, alloc, is_bcast1Attr,
        is_bcast23Attr, is_stackedAttr, transposeAAttr, transposeBAttr);
    rewriter.replaceOp(op, alloc);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Lower ZHigh QuantizedMatMul to ZLow QuantizedMatMul
//===----------------------------------------------------------------------===//

struct ZHighToZLowQuantizedMatMulOpLowering : public ConversionPattern {
  ZHighToZLowQuantizedMatMulOpLowering(
      TypeConverter &typeConverter, MLIRContext *ctx)
      : ConversionPattern(typeConverter,
            ZHighQuantizedMatMulOp::getOperationName(), 1, ctx) {}

  LogicalResult matchAndRewrite(Operation *op, ArrayRef<Value> operands,
      ConversionPatternRewriter &rewriter) const final {
    Location loc = op->getLoc();
    ZHighQuantizedMatMulOp matmulOp =
        llvm::dyn_cast<ZHighQuantizedMatMulOp>(op);
    ZHighQuantizedMatMulOpAdaptor operandAdaptor(operands);

    // Helper builders.
    MultiDialectBuilder<IndexExprBuilderForKrnl, KrnlBuilder, MathBuilder,
        MemRefBuilder, ZLowBuilder>
        create(rewriter, loc);

    // Compute shape.
    ZHighQuantizedMatMulOpShapeHelper shapeHelper(op, operands, &create.krnlIE);
    shapeHelper.computeShapeAndAssertOnFailure();

    // Convert ZTensor type to MemRefType.
    ZMemRefType zMemRefType =
        convertZTensorToMemRefType(*op->result_type_begin());
    Type f32Ty = rewriter.getF32Type();
    MemRefType scalarF32MemRefTy = MemRefType::get({}, f32Ty);

    Value zero = create.math.constant(f32Ty, 0.0);
    Value one = create.math.constant(f32Ty, 1.0);

    Value alloc = insertAllocForZMemRef(
        zMemRefType, shapeHelper.getOutputDims(), op, rewriter);
    Value outRecScale = operandAdaptor.getOutRecScaleIn();
    if (mlir::isa<NoneType>(outRecScale.getType())) {
      outRecScale = create.mem.alignedAlloc(
          MemRefType::get({}, rewriter.getF32Type()), {});
      create.krnl.store(one, outRecScale);
    }
    Value outOffset = operandAdaptor.getOutOffsetIn();
    if (mlir::isa<NoneType>(outOffset.getType())) {
      outOffset = create.mem.alignedAlloc(
          MemRefType::get({}, rewriter.getF32Type()), {});
      create.krnl.store(zero, outOffset);
    }

    // Get the original shape before it is vanished by lower passes.
    // Create a 1D MemRef containing necessary dimensions for constructing
    // original shapes.
    // - In case of unstacked: X(m, n) * Y(n, p) + Bias(p)
    // shape is a 1D MemRef (memref<3xindex>) whose items are:
    //   - 1st item: m
    //   - 2nd item: n
    //   - 3rd item: p
    // - In case of stacked: X(s, m, n) * Y(s, n, p) + Bias(s, p)
    //      or broadcasting: X(s, m, n) * Y(n, p) + Bias(p)
    // shape is a 1D MemRef (memref<4xindex>) whose items are:
    //   - 1st item: s
    //   - 2nd item: m
    //   - 3rd item: n
    //   - 4th item: p
    Value shapeMemRef =
        insertShapeMemRefI64(rewriter, loc, shapeHelper.allOriginalDims);

    // Attributes.
    int64_t bcast = (shapeHelper.isBroadcasted) ? -1 : 0;
    int64_t stacked = (shapeHelper.isStacked) ? -1 : 0;
    IntegerAttr is_bcastAttr =
        rewriter.getIntegerAttr(rewriter.getIntegerType(64, true), bcast);
    IntegerAttr is_stackedAttr =
        rewriter.getIntegerAttr(rewriter.getIntegerType(64, true), stacked);
    // QuantizedType attributes.
    StringAttr xQTypeAttr = convertZTensorQuantizedTypeToStringAttr(
        rewriter, getZTensorQuantizedType(matmulOp.getX().getType()));
    StringAttr yQTypeAttr = convertZTensorQuantizedTypeToStringAttr(
        rewriter, getZTensorQuantizedType(matmulOp.getY().getType()));
    StringAttr outQTypeAttr =
        StringAttr::get(rewriter.getContext(), QTYPE_DLFLOAT16);
    StringAttr bQTypeAttr;

    // Prepare optional bias.
    SmallVector<IndexExpr, 4> resDims;
    create.krnlIE.getShapeAsDims(alloc, resDims);
    Value bias = operandAdaptor.getB();
    Value biasRecScale = operandAdaptor.getBRecScale();
    Value biasOffset = operandAdaptor.getBOffset();
    SmallVector<IndexExpr, 4> bDims;
    if (shapeHelper.isStacked) {
      // Bias type is 2DS.
      bDims.emplace_back(resDims[0]);
      bDims.emplace_back(resDims[2]);
    } else {
      // Bias type is 1D. Get the last dim size.
      bDims.emplace_back(resDims[resDims.size() - 1]);
    }
    ZTensorEncodingAttr::DataLayout bLayout;
    ZTensorEncodingAttr::QuantizedType bQType;
    if (mlir::isa<NoneType>(bias.getType())) {
      if (shapeHelper.isStacked) {
        // Bias type is 2DS.
        bLayout = ZTensorEncodingAttr::DataLayout::_2DS;
      } else {
        // Bias type is 1D. Get the last dim size.
        bLayout = ZTensorEncodingAttr::DataLayout::_1D;
      }
      bool preCompute = matmulOp.getPreComputedBias() != 0;
      // Allocate bias.
      if (preCompute)
        bQType = ZTensorEncodingAttr::QuantizedType::DLFLOAT16;
      else
        bQType = ZTensorEncodingAttr::QuantizedType::INT8;
      bQTypeAttr = convertZTensorQuantizedTypeToStringAttr(rewriter, bQType);
      bias = insertAllocOrEmitZeroConstant(
          bDims, bLayout, op, rewriter, loc, bQType);
    } else {
      Type bTensorType = matmulOp.getB().getType();
      bLayout = getZTensorLayout(bTensorType);
      ZTensorEncodingAttr::QuantizedType qtype =
          getZTensorQuantizedType(bTensorType);
      if (qtype == ZTensorEncodingAttr::QuantizedType::UNDEFINED) {
        // Bias is a non-quantized or normal ztensor. Use DLFLOAT16 type.
        qtype = ZTensorEncodingAttr::QuantizedType::DLFLOAT16;
      }
      bQTypeAttr = convertZTensorQuantizedTypeToStringAttr(rewriter, qtype);
      bQType = convertStringAttrToZTensorQuantizedType(bQTypeAttr);
    }
    if (mlir::isa<NoneType>(biasRecScale.getType())) {
      biasRecScale = create.mem.alignedAlloc(scalarF32MemRefTy);
      create.krnl.store(one, biasRecScale);
    }
    if (mlir::isa<NoneType>(biasOffset.getType())) {
      biasOffset = create.mem.alignedAlloc(scalarF32MemRefTy);
      create.krnl.store(zero, biasOffset);
    }

    // Prepare a buffer for work_area.
    // Work area has the same layout as bias but dlfloat16 type.
    if (bDims.empty())
      create.krnlIE.getShapeAsDims(bias, bDims);
    Value workArea = insertAllocForZMemRefByDim(bDims, bLayout,
        ZTensorEncodingAttr::QuantizedType::DLFLOAT16, op, rewriter);

    // Emit zlow.quantizedMatmul.
    // clang-format off
    create.zlow.quantizedMatMul(
        operandAdaptor.getX(), operandAdaptor.getXRecScale(), operandAdaptor.getXOffset(),
        operandAdaptor.getY(), operandAdaptor.getYRecScale(), operandAdaptor.getYOffset(),
        bias, biasRecScale, biasOffset,
        workArea, shapeMemRef,
        alloc, outRecScale, outOffset,
        xQTypeAttr, yQTypeAttr, bQTypeAttr, outQTypeAttr,
        is_bcastAttr, is_stackedAttr,
        matmulOp.getPreComputedBiasAttr(),
        matmulOp.getDisableClippingAttr(),
        matmulOp.getDequantizeOutputAttr());
    // clang-format on
    rewriter.replaceOp(op, {alloc, outRecScale, outOffset});
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Lower ZHigh LSTM to ZLow LSTM
//===----------------------------------------------------------------------===//
struct ZHighToZLowLSTMOpLowering : public ConversionPattern {
  ZHighToZLowLSTMOpLowering(TypeConverter &typeConverter, MLIRContext *ctx)
      : ConversionPattern(
            typeConverter, ZHighLSTMOp::getOperationName(), 1, ctx) {}
  LogicalResult matchAndRewrite(Operation *op, ArrayRef<Value> operands,
      ConversionPatternRewriter &rewriter) const final {
    Location loc = op->getLoc();
    ZHighLSTMOp lstmOp = llvm::dyn_cast<ZHighLSTMOp>(op);
    ZHighLSTMOpAdaptor operandAdaptor(operands);

    // Helper builders.
    MultiDialectBuilder<IndexExprBuilderForKrnl> create(rewriter, loc);

    // Compute shape.
    ZHighLSTMOpShapeHelper shapeHelper(op, operands, &create.krnlIE);
    shapeHelper.computeShapeAndAssertOnFailure();

    // Convert type.
    ZMemRefType hnZMemRefType =
        convertZTensorToMemRefType(lstmOp.getResults()[0].getType());
    ZMemRefType cfZMemRefType =
        convertZTensorToMemRefType(lstmOp.getResults()[1].getType());

    // Allocate result buffers.
    Value allocHnOutput = insertAllocForZMemRef(
        hnZMemRefType, shapeHelper.getOutputDims(0), op, rewriter);
    Value allocCfOutput = insertAllocForZMemRef(
        cfZMemRefType, shapeHelper.getOutputDims(1), op, rewriter);

    // Get the original shape before it is vanished by lower passes.
    // Create a 1D MemRef containing necessary dimensions for constructing
    // original shapes.
    // shapeMemRef :: memref<5xindex>
    // - 1st item: direction
    // - 2nd item: timestep
    // - 3rd item: batchSize
    // - 4th item: featureSize
    // - 5th item: hiddenSize
    Value shapeMemRef =
        insertShapeMemRefI64(rewriter, loc, shapeHelper.allOriginalDims);

    // Prepare optional values: input_bias, hidden_bias, initial_h, initial_c.
    Value initial_h = operandAdaptor.getH0();
    Value initial_c = operandAdaptor.getC0();
    Value input_bias = operandAdaptor.getInputBias();
    Value hidden_bias = operandAdaptor.getHiddenBias();
    if (mlir::isa<NoneType>(initial_h.getType())) {
      initial_h = insertAllocOrEmitZeroConstant(shapeHelper.hc0Shape,
          ZTensorEncodingAttr::DataLayout::_3DS, op, rewriter, loc);
    }
    if (mlir::isa<NoneType>(initial_c.getType())) {
      initial_c = insertAllocOrEmitZeroConstant(shapeHelper.hc0Shape,
          ZTensorEncodingAttr::DataLayout::_3DS, op, rewriter, loc);
    }
    if (mlir::isa<NoneType>(input_bias.getType())) {
      input_bias = insertAllocOrEmitZeroConstant(shapeHelper.biasShape,
          ZTensorEncodingAttr::DataLayout::FICO, op, rewriter, loc);
    }
    if (mlir::isa<NoneType>(hidden_bias.getType())) {
      hidden_bias = insertAllocOrEmitZeroConstant(shapeHelper.biasShape,
          ZTensorEncodingAttr::DataLayout::FICO, op, rewriter, loc);
    }

    // Prepare work area. Double the area for the bidirectional mode.
    bool isDouble = lstmOp.getDirectionAttr().getValue().equals_insensitive(
        "bidirectional");
    Value workArea = insertAllocForWorkAreaForRNNOps(create.krnlIE, rewriter,
        loc, operandAdaptor.getInput(), operandAdaptor.getHiddenWeights(),
        /*numOfGates=*/4,
        /*isDouble=*/isDouble);

    // Emit zlow.lstm.
    ZLowLSTMOp::create(rewriter, loc, operandAdaptor.getInput(), initial_h,
        initial_c, operandAdaptor.getInputWeights(), input_bias,
        operandAdaptor.getHiddenWeights(), hidden_bias, workArea, shapeMemRef,
        allocHnOutput, allocCfOutput, lstmOp.getDirectionAttr(),
        lstmOp.getReturnAllStepsAttr(), rewriter.getStringAttr("none"));
    std::vector<Value> outputs = {allocHnOutput, allocCfOutput};
    rewriter.replaceOp(op, outputs);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Lower ZHigh GRU to ZLow GRU
//===----------------------------------------------------------------------===//
struct ZHighToZLowGRUOpLowering : public ConversionPattern {
  ZHighToZLowGRUOpLowering(TypeConverter &typeConverter, MLIRContext *ctx)
      : ConversionPattern(
            typeConverter, ZHighGRUOp::getOperationName(), 1, ctx) {}
  LogicalResult matchAndRewrite(Operation *op, ArrayRef<Value> operands,
      ConversionPatternRewriter &rewriter) const final {
    Location loc = op->getLoc();
    ZHighGRUOp gruOp = llvm::dyn_cast<ZHighGRUOp>(op);
    ZHighGRUOpAdaptor operandAdaptor(operands);

    // Helper builders.
    MultiDialectBuilder<IndexExprBuilderForKrnl> create(rewriter, loc);

    // Compute shape.
    ZHighGRUOpShapeHelper shapeHelper(op, operands, &create.krnlIE);
    shapeHelper.computeShapeAndAssertOnFailure();

    // Convert type.
    ZMemRefType hnZMemRefType =
        convertZTensorToMemRefType(gruOp.getResult().getType());

    // Allocate result buffers.
    Value allocHnOutput = insertAllocForZMemRef(
        hnZMemRefType, shapeHelper.getOutputDims(), op, rewriter);

    // Get the original shape before it is vanished by lower passes.
    // Create a 1D MemRef containing necessary dimensions for constructing
    // original shapes.
    // shapeMemRef :: memref<5xindex>
    // - 1st item: direction
    // - 2nd item: timestep
    // - 3rd item: batchSize
    // - 4th item: featureSize
    // - 5th item: hiddenSize
    Value shapeMemRef =
        insertShapeMemRefI64(rewriter, loc, shapeHelper.allOriginalDims);

    // Prepare optional values: input_bias, hidden_bias, initial_h.
    Value initial_h = operandAdaptor.getH0();
    Value input_bias = operandAdaptor.getInputBias();
    Value hidden_bias = operandAdaptor.getHiddenBias();
    if (mlir::isa<NoneType>(initial_h.getType())) {
      initial_h = insertAllocOrEmitZeroConstant(shapeHelper.h0Shape,
          ZTensorEncodingAttr::DataLayout::_3DS, op, rewriter, loc);
    }
    if (mlir::isa<NoneType>(input_bias.getType())) {
      input_bias = insertAllocOrEmitZeroConstant(shapeHelper.biasShape,
          ZTensorEncodingAttr::DataLayout::ZRH, op, rewriter, loc);
    }
    if (mlir::isa<NoneType>(hidden_bias.getType())) {
      hidden_bias = insertAllocOrEmitZeroConstant(shapeHelper.biasShape,
          ZTensorEncodingAttr::DataLayout::ZRH, op, rewriter, loc);
    }

    // Prepare work area. Double the area for the bidirectional mode.
    bool isDouble =
        gruOp.getDirectionAttr().getValue().equals_insensitive("bidirectional");
    Value workArea = insertAllocForWorkAreaForRNNOps(create.krnlIE, rewriter,
        loc, operandAdaptor.getInput(), operandAdaptor.getHiddenWeights(),
        /*numOfGates=*/3,
        /*isDouble=*/isDouble);

    // Emit zlow.gru.
    ZLowGRUOp::create(rewriter, loc, operandAdaptor.getInput(), initial_h,
        operandAdaptor.getInputWeights(), input_bias,
        operandAdaptor.getHiddenWeights(), hidden_bias, workArea, shapeMemRef,
        allocHnOutput, gruOp.getDirectionAttr(), gruOp.getReturnAllStepsAttr(),
        rewriter.getStringAttr("none"));
    rewriter.replaceOp(op, allocHnOutput);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Lower ZHigh FixGRUY to Krnl
//===----------------------------------------------------------------------===//

struct ZHighToZLowFixGRUYOpLowering : public ConversionPattern {
  ZHighToZLowFixGRUYOpLowering(TypeConverter &typeConverter, MLIRContext *ctx)
      : ConversionPattern(
            typeConverter, ZHighFixGRUYOp::getOperationName(), 1, ctx) {}

  LogicalResult matchAndRewrite(Operation *op, ArrayRef<Value> operands,
      ConversionPatternRewriter &rewriter) const final {
    Location loc = op->getLoc();

    ZHighFixGRUYOpAdaptor operandAdaptor(operands);

    MultiDialectBuilder<KrnlBuilder, IndexExprBuilderForKrnl, MathBuilder,
        MemRefBuilder>
        create(rewriter, loc);

    // create alloc
    ZHighFixGRUYOpShapeHelper shapeHelper(op, operands, &create.krnlIE);
    shapeHelper.computeShapeAndAssertOnFailure();
    MemRefType outputMemRefType = mlir::cast<MemRefType>(
        typeConverter->convertType(op->getResults()[0].getType()));

    // Value alloc =
    //     create.mem.alignedAlloc(outputMemRefType,
    //     shapeHelper.getOutputDims(0));

    Value Y = operands[0];
    Value sequenceLens = operands[1];
    Value initialH = operands[2];
    // Let's just reuse the buffer of Y
    Value alloc = Y;

    int64_t yRank = outputMemRefType.getShape().size();

    // The loop nested for padding is as follows:
    // for (bs  from 0 to batch size ) {
    //   sequenceUB = sequence_lens[bs]
    //   for sequenceIV = max(0, sequenceUB), SEQ_LENGTH
    //     for (directionIV for directions)
    //       for (hs for hidden states)
    //         Y[sequenceIV, directionIV, bs, hs] = initValue

    // Create loop for batch
    Value iZero = create.math.constantIndex(0);
    ValueRange batchLoop = create.krnl.defineLoops(1);
    create.krnl.iterate(batchLoop, batchLoop, {iZero}, {create.mem.dim(Y, 2)},
        [&](const KrnlBuilder &createKrnl, ValueRange batchIndices) {
          MathBuilder createMath(createKrnl);
          IndexExprScope ieScope(createKrnl);
          Value bs = batchIndices[0];
          Value sequenceUB = createKrnl.load(sequenceLens, {bs});
          // The lower bound for loop of padding the batch should be
          // max(0, sequenceUB) in integer type for possible negative value
          Value seqLB = createMath.cast(rewriter.getIndexType(),
              createMath.max(
                  createMath.constant(sequenceUB.getType(), 0), sequenceUB));
          SmallVector<Value, 4> yLbs;
          SmallVector<Value, 4> yUbs;
          yLbs.emplace_back(seqLB);
          yLbs.emplace_back(iZero);
          yLbs.emplace_back(iZero);
          yUbs.emplace_back(create.mem.dim(Y, 0));
          yUbs.emplace_back(create.mem.dim(Y, 1));
          yUbs.emplace_back(create.mem.dim(Y, 3));

          KrnlRegionOp regionOp = KrnlRegionOp::create(rewriter, loc);
          rewriter.setInsertionPointToStart(&regionOp.getBodyRegion().front());
          ValueRange loops = create.krnl.defineLoops(yRank - 1);
          create.krnl.iterate(loops, loops, yLbs, yUbs,
              [&](const KrnlBuilder &createKrnl, ValueRange indices) {
                Value sequenceIV(indices[0]);
                Value directionIV(indices[1]);
                Value hs(indices[2]);
                Value initial;
                if (isNoneValue(initialH)) {
                  initial = createMath.constant(
                      outputMemRefType.getElementType(), 0.);
                } else {
                  initial = createKrnl.load(initialH, {directionIV, bs, hs});
                }
                createKrnl.store(
                    initial, alloc, {sequenceIV, directionIV, bs, hs});
              });
        });

#if 0
    // This implementation is copied from GRU.cpp: calculateState.
    // The code is simple but may be less efficient.
    // I keep the code here for future to test the performance on real model
    SmallVector<Value, 4> yLbs(yRank, iZero);
    SmallVector<Value, 4> yUbs;
    for (unsigned r = 0; r < yRank; ++r) {
      yUbs.emplace_back(create.mem.dim(Y, r));
    }

    ValueRange loops = create.krnl.defineLoops(yRank);
    create.krnl.iterate(loops, loops, yLbs, yUbs,
        [&](const KrnlBuilder  &createKrnl, ValueRange indices) {
          MathBuilder createMath(createKrnl);
          IndexExprScope ieScope(createKrnl);
          Value sequenceIV(indices[0]);
          Value directionIV(indices[1]);
          Value bs(indices[2]), hs(indices[3]);
          Value currentV = createKrnl.load(Y, indices);
          Value sequenceUB = createKrnl.load(sequenceLens, {bs});
          Value initial;
          if (isNoneValue(initialH)) {
            initial = createMath.constant(currentV.getType(), 0.);
          } else {
            initial = createKrnl.load(initialH, {directionIV, bs, hs});
          }
          Value cond = createMath.sge(
              createMath.cast(sequenceUB.getType(), sequenceIV), sequenceUB);
          Value newV = createMath.select(cond, /*padding*/ initial, currentV);
          createKrnl.store(newV, alloc, indices);
        });
#endif

    rewriter.replaceOp(op, alloc);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Lower ZHigh FixGRUYh to Krnl
//===----------------------------------------------------------------------===//

struct ZHighToZLowFixGRUYhOpLowering : public ConversionPattern {
  ZHighToZLowFixGRUYhOpLowering(TypeConverter &typeConverter, MLIRContext *ctx)
      : ConversionPattern(
            typeConverter, ZHighFixGRUYhOp::getOperationName(), 1, ctx) {}

  LogicalResult matchAndRewrite(Operation *op, ArrayRef<Value> operands,
      ConversionPatternRewriter &rewriter) const final {
    Location loc = op->getLoc();

    ZHighFixGRUYhOpAdaptor operandAdaptor(operands);

    MultiDialectBuilder<KrnlBuilder, IndexExprBuilderForKrnl, MathBuilder,
        MemRefBuilder>
        create(rewriter, loc);

    // create alloc
    ZHighFixGRUYhOpShapeHelper shapeHelper(op, operands, &create.krnlIE);
    shapeHelper.computeShapeAndAssertOnFailure();
    MemRefType outputMemRefType = mlir::cast<MemRefType>(
        typeConverter->convertType(op->getResults()[0].getType()));
    Value alloc =
        create.mem.alignedAlloc(outputMemRefType, shapeHelper.getOutputDims(0));

    Value Y = operands[0];
    Value sequenceLens = operands[1];

    // Code copied from GRU.cpp: calculateState
    int64_t htRank = 3;
    Value iZero = create.math.constantIndex(0);
    Value iOne = create.math.constantIndex(1);
    SmallVector<Value, 2> htLbs(htRank, iZero);
    SmallVector<Value, 2> htUbs;
    for (unsigned r = 0; r < htRank; ++r) {
      // skip the first two dim for sequence and batch
      htUbs.emplace_back(create.mem.dim(Y, r + 1));
    }
    Value seqSize = create.mem.dim(Y, 0);
    ValueRange loops = create.krnl.defineLoops(htRank);
    create.krnl.iterate(loops, loops, htLbs, htUbs,
        [&](const KrnlBuilder &createKrnl, ValueRange indices) {
          MathBuilder createMath(createKrnl);
          IndexExprScope ieScope(createKrnl);
          Value bs(indices[1]), hs(indices[2]);
          Value directionIV(indices[0]);
          Value sequenceUB = createKrnl.load(sequenceLens, {bs});
          Value bound = createMath.min(
              createMath.cast(seqSize.getType(), sequenceUB), seqSize);
          Value index = createMath.sub(bound, iOne);
          Value lastHt = createKrnl.load(Y, {index, directionIV, bs, hs});
          createKrnl.store(lastHt, alloc, {directionIV, bs, hs});
        });

    rewriter.replaceOp(op, alloc);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Lower ZHigh Conv2D to ZLow Conv2D
//===----------------------------------------------------------------------===//
struct ZHighToZLowConv2DOpLowering : public ConversionPattern {
  ZHighToZLowConv2DOpLowering(TypeConverter &typeConverter, MLIRContext *ctx)
      : ConversionPattern(
            typeConverter, ZHighConv2DOp::getOperationName(), 1, ctx) {}
  LogicalResult matchAndRewrite(Operation *op, ArrayRef<Value> operands,
      ConversionPatternRewriter &rewriter) const final {
    Location loc = op->getLoc();
    ZHighConv2DOp conv2dOp = llvm::dyn_cast<ZHighConv2DOp>(op);
    ZHighConv2DOpAdaptor operandAdaptor(operands);

    // Helper builders.
    MultiDialectBuilder<IndexExprBuilderForKrnl> create(rewriter, loc);

    // Compute shape.
    ZHighConv2DOpShapeHelper shapeHelper(op, operands, &create.krnlIE);
    shapeHelper.computeShapeAndAssertOnFailure();

    // Convert type.
    ZMemRefType zMemRefType =
        convertZTensorToMemRefType(conv2dOp.getResult().getType());

    // Allocate result buffers.
    Value alloc = insertAllocForZMemRef(
        zMemRefType, shapeHelper.getOutputDims(), op, rewriter);

    // Create a buffer to store the original shape information.
    Value shapeMemRef =
        insertShapeMemRefI64(rewriter, loc, shapeHelper.allOriginalDims);

    // Prepare optional values: input_bias.
    Value bias = operandAdaptor.getInputBias();
    if (mlir::isa<NoneType>(bias.getType())) {
      // Bias's shape is [Channel_out].
      SmallVector<IndexExpr> dims(1, shapeHelper.allOriginalDims[4]);
      bias = insertAllocOrEmitZeroConstant(
          dims, ZTensorEncodingAttr::DataLayout::_1D, op, rewriter, loc);
    }

    // Create a zLow op.
    ZLowConv2DOp::create(rewriter, loc, operandAdaptor.getInput(),
        operandAdaptor.getInputKernel(), bias, shapeMemRef, alloc,
        conv2dOp.getKernelShapeAttr(), conv2dOp.getStridesAttr(),
        conv2dOp.getPaddingTypeAttr(), conv2dOp.getActFuncAttr());

    rewriter.replaceOp(op, alloc);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Lower ZHigh BatchNorm to ZLow BatchNorm
//===----------------------------------------------------------------------===//
struct ZHighToZLowBatchNormOpLowering : public ConversionPattern {
  ZHighToZLowBatchNormOpLowering(TypeConverter &typeConverter, MLIRContext *ctx)
      : ConversionPattern(
            typeConverter, ZHighBatchNormOp::getOperationName(), 1, ctx) {}
  LogicalResult matchAndRewrite(Operation *op, ArrayRef<Value> operands,
      ConversionPatternRewriter &rewriter) const final {
    Location loc = op->getLoc();
    ZHighBatchNormOpAdaptor operandAdaptor(operands);

    // Helper builders.
    MultiDialectBuilder<IndexExprBuilderForKrnl> create(rewriter, loc);

    // Convert ZTensor type to MemRefType.
    ZMemRefType zMemRefType =
        convertZTensorToMemRefType(*op->result_type_begin());

    // Shape helper.
    ONNXUnaryOpShapeHelper shapeHelper(op, operands, &create.krnlIE);
    shapeHelper.computeShapeAndAssertOnFailure();
    SmallVector<IndexExpr, 4> &dims = shapeHelper.getOutputDims();

    // Allocate a buffer for the result MemRef.
    Value alloc = insertAllocForZMemRef(zMemRefType, dims, op, rewriter);

    // Get the original shape before it is vanished by lower passes.
    Value shape = insertShapeMemRefI64(rewriter, loc, dims);

    ZLowBatchNormOp::create(rewriter, loc, operandAdaptor.getInput(),
        operandAdaptor.getA(), operandAdaptor.getB(), shape, alloc);
    rewriter.replaceOp(op, alloc);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Lower ZHigh StickifiedConstantOfShape to ZLow
//===----------------------------------------------------------------------===//

struct ZHighToZLowStickifiedConstantOfShapeOpLowering
    : public ConversionPattern {
  ZHighToZLowStickifiedConstantOfShapeOpLowering(
      TypeConverter &typeConverter, MLIRContext *ctx)
      : ConversionPattern(typeConverter,
            ZHighStickifiedConstantOfShapeOp::getOperationName(), 1, ctx) {}

  LogicalResult matchAndRewrite(Operation *op, ArrayRef<Value> operands,
      ConversionPatternRewriter &rewriter) const final {
    Location loc = op->getLoc();
    MDBuilder create(rewriter, loc);

    auto stickOp = mlir::cast<ZHighStickifiedConstantOfShapeOp>(op);
    FloatAttr value = stickOp.getValueAttr();
    Type i16Ty = rewriter.getI16Type();
    Type i64Ty = rewriter.getI64Type();
    Type f16Ty = rewriter.getF16Type();

    // Convert the scalar value to dlfloat16.
    // Use uint16_t as container.
    float valueF32 = static_cast<float>(value.getValueAsDouble());
    uint16_t valueDLF16;
    fp32_to_dlf16(&valueF32, &valueDLF16, 1);

    // Convert ZTensor type to MemRefType.
    ZMemRefType zMemRefType =
        convertZTensorToMemRefType(*op->result_type_begin());

    // Compute the output shape.
    ZHighStickifiedConstantOfShapeOpShapeHelper shapeHelper(
        op, operands, &create.krnlIE);
    shapeHelper.computeShapeAndAssertOnFailure();

    // Allocate a buffer for the result MemRef.
    Value res = insertAllocForZMemRef(
        zMemRefType, shapeHelper.getOutputDims(), op, rewriter);

    // Create a f16 scalar memref to store dlfloat16.
    // Do not cast value from i16 to f16 but do copy data. Otherwise, the result
    // is wrong.
    // Scalar memref of i16.
    Value valueI16 = create.math.constant(i16Ty, valueDLF16);
    Value memrefI16 = create.mem.alignedAlloc(MemRefType::get({}, i16Ty));
    create.krnl.store(valueI16, memrefI16);
    // Scalar memref of f16.
    Value memrefF16 = create.mem.alignedAlloc(MemRefType::get({}, f16Ty));
    create.krnl.memcpy(memrefF16, memrefI16, create.math.constant(i64Ty, 1));

    // Now, broadcast the scalar value to the output tensor.
    // It's neat if we can do the two following statements.
    // ```C
    // Value valueF16 = create.krnl.load(memrefF16);
    // create.krnl.memset(res, valueF16, /*delayed=*/false);
    // ```
    // But, LLVM will think the load value is real a f16 value, and try to read
    // it to do some optimization, but it fails because s390x does not support
    // f16. Even though LLVM can read the f16 value, the result might be wrong
    // since it is dfloat16.
    //
    // The following manual loop does a trick that puts `create.krnl.load`
    // inside the loop, and LLVM does not seem to read the f16 value.
    uint64_t rank = mlir::cast<MemRefType>(res.getType()).getRank();
    ValueRange loopDef = create.krnl.defineLoops(rank);
    SmallVector<IndexExpr, 4> lbs(rank, LitIE(0));
    SmallVector<IndexExpr, 4> ubs = shapeHelper.getOutputDims();
    create.krnl.iterateIE(loopDef, loopDef, lbs, ubs,
        [&](const KrnlBuilder &createKrnl, ValueRange indices) {
          // Keep this load inside the loop to tweak LLVM.
          Value valueF16 = createKrnl.load(memrefF16);
          createKrnl.store(valueF16, res, indices);
        });

    rewriter.replaceOp(op, res);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// A template to lower ZHigh DLF16ToF32 and F32ToDLF16.
//===----------------------------------------------------------------------===//

template <typename CONVERT_OP>
struct ZHighToZLowDataConversionLowering
    : public OpConversionPattern<CONVERT_OP> {
  using OpAdaptor = typename CONVERT_OP::Adaptor;
  bool fromF32 = false;
  bool enableParallel = false;

  ZHighToZLowDataConversionLowering(TypeConverter &typeConverter,
      MLIRContext *ctx, bool fromF32, bool enableParallel)
      : OpConversionPattern<CONVERT_OP>(typeConverter, ctx), fromF32(fromF32) {
    this->enableParallel =
        enableParallel &&
        OnnxToKrnlLoweringConfiguration::enableSpecificParallelOps.isEnabled(
            CONVERT_OP::getOperationName());
  }

  LogicalResult matchAndRewrite(CONVERT_OP convertOp, OpAdaptor adaptor,
      ConversionPatternRewriter &rewriter) const final {
    Location loc = convertOp.getLoc();
    MDBuilder create(rewriter, loc);

    Operation *op = convertOp.getOperation();
    ValueRange operands = adaptor.getOperands();
    Value X = operands[0];
    int64_t rank = getRank(X.getType());

    // SIMD info.
    // Fixed VL for the conversion instruction: 8 elements per instruction
    // call. Because the VL of the zlow.conversions are not "virtualized" in
    // lengths, we manually unroll the loop containing the SIMD operations.
    // Experiments on a 1024x1024 tensors shows best results with an unrolling
    // of 8 SIMD vectors.
    int64_t archVL = 8; // Vector length as defined by z arch for this type.
    int64_t archVLHalf = archVL / 2;
    int64_t unrollVL = 8;              // Manually unroll the SIMD loop.
    int64_t totVL = unrollVL * archVL; // Total numbers of values unrolled.

    // Convert the output type to MemRef.
    Type outputTensorType = convertOp.getResult().getType();
    Type convertedType = this->typeConverter->convertType(outputTensorType);
    int64_t alignment =
        KrnlTypeConverter::getDefaultAllocAlignment(outputTensorType);
    assert(convertedType && mlir::isa<MemRefType>(convertedType) &&
           "Failed to convert type to MemRefType");

    // Types use archVL and archVL / 2.
    Type f16Type = rewriter.getF16Type();
    Type f32Type = rewriter.getF32Type();
    VectorType vecF16Type = VectorType::get({archVL}, f16Type);
    VectorType vecF32Type = VectorType::get({archVLHalf}, f32Type);

    // Compute output dims.
    DimsExpr outputDims;
    ONNXUnaryOpShapeHelper shapeHelper(op, operands, &create.krnlIE);
    shapeHelper.computeShapeAndAssertOnFailure();
    IndexExprScope allocScope(create.vec, shapeHelper.getScope());
    getIndexExprList<SymIE>(shapeHelper.getOutputDims(), outputDims);

    // Alloc memory with padding for SIMD using totVL.
    MemRefType outputMemRefType = mlir::cast<MemRefType>(convertedType);
    Value alloc = create.mem.alignedAllocWithSimdPadding(
        outputMemRefType, outputDims, totVL, alignment);

    // Flatten the input to 1D.
    int64_t collapsedInnermostLoops = rank;
    DimsExpr inputDims, flattenedInputDims;
    create.krnlIE.getShapeAsSymbols(X, inputDims);
    Value flatInput = create.mem.reshapeToFlatInnermost(
        X, inputDims, flattenedInputDims, collapsedInnermostLoops);

    // Flatten the output to 1D.
    SmallVector<IndexExpr, 4> flattenedOutputDims;
    Value flatOutput = create.mem.reshapeToFlatInnermost(
        alloc, outputDims, flattenedOutputDims, collapsedInnermostLoops);

    // Create loop iteration (flattened to 1D) and block it by totVL.
    DimsExpr lbs = {LitIE(0)};
    bool useParallel = false;
    if (enableParallel) {
      // The bound is in sticks of 64 values; one stick is a conversion of 64
      // values from dlf16 to f32, a load and a store per vector. With the
      // fork-cost test always on, a static size needs ceil(sticks / T) x
      // bodyCost >= forkCost (~17,000 values on z17, near the measured
      // break-even of the unstick). That test, not the 16-stick floor, decides
      // for a static size; a dynamic one stays parallel.
      auto plan = KrnlParallelPlan::noLoopRefs(/*first*/ 0, /*last excl*/ 1,
          {.minTripCount = 16,
              .bodyCost = WorkMix().addSimd(
                  {{GenericOps::ConversionGop, 1}, {GenericOps::MemGop, 2}},
                  rewriter.getF32Type(), /*len=*/64)});
      if (plan.findParallelDim(op, "dlf16-f32 conversion fully parallelized",
              lbs, flattenedOutputDims,
              /*innermostStep=*/64) != NO_PAR_FOUND)
        useParallel = true;
    }
    onnxToKrnlSimdReport(op, /*successful*/ true, archVL,
        flattenedOutputDims[0].isLiteral() ? flattenedOutputDims[0].getLiteral()
                                           : -1,
        "dlf16-f32 conversion fully flattened");

    create.krnl.forLoopIE(lbs[0], flattenedOutputDims[0], totVL, useParallel,
        [&](const KrnlBuilder &b, ValueRange loopInd) {
          MDBuilder create(b);
          // Manually unrolled loop, add archVL offset at each iterations.
          for (int64_t u = 0; u < unrollVL; ++u) {
            Value baseIdx = create.math.add(
                loopInd[0], create.math.constantIndex(u * archVL));
            Value baseIdxNext =
                create.math.add(baseIdx, create.math.constantIndex(archVLHalf));
            if (fromF32) {
              // F32 -> DLF16
              // Load archVL f32 values from the input into two vectors each
              // with archVLHalf f32 values.
              Value vecF32H = create.vec.load(vecF32Type, flatInput, {baseIdx});
              Value vecF32L =
                  create.vec.load(vecF32Type, flatInput, {baseIdxNext});
              Value vecF16 = ZLowConvertF32ToDLF16VectorOp::create(
                  rewriter, loc, vecF32H, vecF32L);
              // Store archVL f16 values back to the output.
              create.vec.store(vecF16, flatOutput, {baseIdx});
            } else {
              // DLF16 -> F32
              // Load archVL f16 values from the input into a register.
              Value vecF16 = create.vec.load(vecF16Type, flatInput, {baseIdx});
              auto convertOp =
                  ZLowConvertDLF16ToF32VectorOp::create(rewriter, loc, vecF16);
              Value vecF32H = convertOp.getResult(0);
              Value vecF32L = convertOp.getResult(1);
              // Store f32 values back to the output.
              create.vec.store(vecF32H, flatOutput, {baseIdx});
              create.vec.store(vecF32L, flatOutput, {baseIdxNext});
            }
          }
        });

    rewriter.replaceOp(convertOp, alloc);

    return success();
  }
};

//===----------------------------------------------------------------------===//
// ExtendedLayoutTransform
//===----------------------------------------------------------------------===//
struct ZHighToZLowExtendedLayoutTransformLowering
    : public OpConversionPattern<ZHighExtendedLayoutTransformOp> {
  using OpAdaptor = typename ZHighExtendedLayoutTransformOp::Adaptor;
  bool enableParallel = false;
  bool enableCollapse = false;
  bool disableSaturation = false;

  ZHighToZLowExtendedLayoutTransformLowering(TypeConverter &typeConverter,
      MLIRContext *ctx, bool enableParallel, bool enableCollapse,
      bool disableSaturation)
      : OpConversionPattern<ZHighExtendedLayoutTransformOp>(typeConverter, ctx),
        enableCollapse(enableCollapse), disableSaturation(disableSaturation) {
    this->enableParallel =
        enableParallel &&
        OnnxToKrnlLoweringConfiguration::enableSpecificParallelOps.isEnabled(
            ZHighExtendedLayoutTransformOp::getOperationName());
  }

  LogicalResult matchAndRewrite(ZHighExtendedLayoutTransformOp layoutTransform,
      OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const final {
    Location loc = layoutTransform.getLoc();
    MDBuilder create(rewriter, loc);

    Operation *op = layoutTransform.getOperation();
    ValueRange operands = adaptor.getOperands();
    Value inputVal = adaptor.getSource();
    Value outputVal = layoutTransform.getResult();
    int64_t reshapeSplitAxis = layoutTransform.getReshapeSplitAxis();
    int64_t factor = layoutTransform.getReshapeSplitFactor();
    std::optional<ArrayAttr> transposePattern =
        layoutTransform.getTransposePattern();
    int64_t reshapeMergeAxis = layoutTransform.getReshapeMergeAxis();
    int64_t inputRank = getRank(inputVal.getType());
    int64_t outputRank = getRank(outputVal.getType());
    // Innermost tile: full (64) or half (32) stick.
    int64_t innerTile = getExtendedLayoutTransformInnerTile(
        layoutTransform.getSource().getType());
    if (innerTile == 0)
      return rewriter.notifyMatchFailure(op, "unsupported innermost dim");

    // Compute output dims.
    ZHighExtendedLayoutTransformOpShapeHelper shapeHelper(
        op, operands, &create.krnlIE);
    shapeHelper.computeShapeAndAssertOnFailure();
    DimsExpr outputDims = shapeHelper.getOutputDims();
    // IndexExprScope allocScope(create.vec, shapeHelper.getScope());
    // getIndexExprList<SymIE>(shapeHelper.getOutputDims(), outputDims);

    Value allocVal;
    if (isZTensor(outputVal.getType())) {
      // Convert output type to MemRef,
      ZMemRefType zMemRefType = convertZTensorToMemRefType(outputVal.getType());
      // Allocate output.
      allocVal = insertAllocForZMemRef(zMemRefType, outputDims, op, rewriter);
    } else {
      // Convert the output type to MemRef.
      Type outputTensorType = outputVal.getType();
      Type convertedType = this->typeConverter->convertType(outputTensorType);
      int64_t alignment =
          KrnlTypeConverter::getDefaultAllocAlignment(outputTensorType);
      assert(convertedType && mlir::isa<MemRefType>(convertedType) &&
             "Failed to convert type to MemRefType");
      // Allocate output.
      int64_t totVL = 64; // From data alloc's perspective.
      MemRefType outputMemRefType = mlir::cast<MemRefType>(convertedType);
      allocVal = create.mem.alignedAllocWithSimdPadding(
          outputMemRefType, outputDims, totVL, alignment);
    }

    // We iterate over the splitted shape, so input+1 if we have a split axis.
    // This is simpler because if we keep it combined and parallelization cut
    // the split axis in chunks that are not friendly, then we may have issues
    // (or have to generate much more conservative code). So the loop ubs
    // reflect the input dimensions.
    int64_t loopRank = (reshapeSplitAxis != -1) ? inputRank + 1 : inputRank;
    ValueRange loopDef = create.krnl.defineLoops(loopRank);
    DimsExpr inputDims = shapeHelper.sourceDims;
    DimsExpr lbs(loopRank, LitIE(0));
    DimsExpr ubs;
    for (int64_t din = 0; din < inputRank; ++din) {
      if (din == reshapeSplitAxis) {
        int64_t factor = layoutTransform.getReshapeSplitFactor();
        ubs.emplace_back(inputDims[din].ceilDiv(factor));
        ubs.emplace_back(LitIE(factor));
      } else {
        ubs.emplace_back(inputDims[din]);
      }
    }
    assert((int64_t)ubs.size() == loopRank && "missing ubs values");
    // Inner dim is tiled by innerTile; guaranteed to be full tile.
    ubs[loopRank - 1] = ubs[loopRank - 1].ceilDiv(innerTile);

    // Handle parallelism here. Each (split) source position maps to exactly one
    // output position through the split, the transpose permutation and the
    // merge, so distinct iterations write disjoint innerTile-wide slices and
    // any run of outer levels may be collapsed. The per-iteration stick
    // pointers (beforeStickLoop) and offsets are computed inside the body, so
    // each thread has its own.
    //
    // The tiled innermost level stays out of both windows: it is the SIMD
    // span (sticks of innerTile elements) and is kept sequential.
    //
    // Both windows stop at the top two levels. A group reaching deeper fuses
    // a dynamic level (e.g. seq) with the levels below it, and recovering the
    // indices then costs several divides by that dynamic extent per iteration,
    // against a body of a single stick. Capped at two, the group is at most
    // batch x seq (one dynamic divide), and the remaining levels run as a
    // sequential loop inside each fused iteration.
    //
    // bodyCost: one innermost iteration copies or converts one stick of
    // innerTile elements (counted as a conversion between dlf16 and f32, a
    // load and a store per vector), plus ~16 scalar ops for the
    // split/transpose/merge indices.
    int64_t parLevels = std::min(loopRank - 1, (int64_t)2);
    KrnlParallelPlan plan(loopDef, enableCollapse,
        /*parFirstInclusiveDim=*/0, /*parLastExclusiveDim=*/parLevels,
        /*collapseLastExclusiveDim=*/parLevels,
        {.minTripCount = 4,
            .bodyCost = WorkMix()
                            .addSimd({{GenericOps::ConversionGop, 1},
                                         {GenericOps::MemGop, 2}},
                                rewriter.getF32Type(), innerTile)
                            .addScalar({{GenericOps::ScalarOnlyGop, 16}})});
    if (enableParallel) {
      plan.tryCreateParallel(
          create.krnl, op, "dlf16-f32 conversion fully parallelized", lbs, ubs);
    }

    // Prepare support for conversion of dlf16 to 64, if needed.
    UnifiedStickSupportList conversionSupportUSS;
    if (layoutTransform.getDlf16ToF32()) {
      assert(UnifiedStickSupport::stickLen == 64 &&
             "used 64 in ExtendedLayoutTransform");
      UnifiedStickSupport inputUSS(create.krnl, layoutTransform.getSource(),
          inputVal, /*read*/ true, false, disableSaturation);
      UnifiedStickSupport outputUSS(create.krnl, outputVal, allocVal,
          /*write*/ false, true, disableSaturation);
      conversionSupportUSS.list = {inputUSS, outputUSS};
    }
    create.krnl.iterateIE(loopDef, plan.optimizedLoopDef(), lbs, ubs,
        [&](const KrnlBuilder &ck, ValueRange indices) {
          // Process innerTile values here at a time.
          MDBuilder create(ck);
          IndexExprScope outerScope(ck);
          // Loop indices: iterate over the iteration space with split dim.
          DimsExpr loopIndices = DimListIE(indices);
          loopIndices[loopRank - 1] = loopIndices[loopRank - 1] * innerTile;

          // Since we iterate over the split iterations; create input indices
          // merging the split dims.
          DimsExpr inputAF;
          for (int64_t d = 0; d < loopRank; ++d) {
            if (d == reshapeSplitAxis) {
              IndexExpr i = loopIndices[d] * factor;
              inputAF.emplace_back(i + loopIndices[d + 1]);
              ++d; // Skip next d.
            } else {
              inputAF.emplace_back(loopIndices[d]);
            }
          }
          assert((int64_t)inputAF.size() == inputRank && "input issue");

          // Now compute the output indices. LoopIndices are already split.
          DimsExpr outputAF = loopIndices;
          // First, perform transpose, if any.
          if (transposePattern.has_value()) {
            DimsExpr tmpAF = outputAF;
            outputAF.clear();
            for (int64_t d = 0; d < loopRank; ++d) {
              int64_t permuteIndex = ArrayAttrIntVal(transposePattern, d);
              outputAF.emplace_back(tmpAF[permuteIndex]);
            }
          }
          // Then: perform merge, if any.
          if (reshapeMergeAxis != -1) {
            DimsExpr tmpAF = outputAF;
            outputAF.clear();
            for (int64_t d = 0; d < loopRank; ++d) {
              if (d == reshapeMergeAxis) {
                IndexExpr i =
                    tmpAF[d] * DimIE(shapeHelper.transposeDims[d + 1]);
                outputAF.emplace_back(i + tmpAF[d + 1]);
                ++d; // Skip next d.
              } else {
                outputAF.emplace_back(tmpAF[d]);
              }
            }
          }
          assert((int64_t)outputAF.size() == outputRank && "output issue");

          // We have now the input and output access function.
          if (!layoutTransform.getDlf16ToF32()) {
            // Simply have a mem copy since we don't have to convert to f32.
            Value inputOffset =
                create.krnl.getLinearOffsetIndexIE(inputVal, inputAF);
            Value outputOffset =
                create.krnl.getLinearOffsetIndexIE(allocVal, outputAF);
            Value len = create.math.constant(rewriter.getI64Type(), innerTile);
            create.krnl.memcpy(
                allocVal, inputVal, len, outputOffset, inputOffset);
          } else {
            conversionSupportUSS.list[0].beforeStickLoop(create.krnl, inputAF);
            conversionSupportUSS.list[1].beforeStickLoop(create.krnl, outputAF);
            int64_t U = 4;
            int64_t totVL = U * UnifiedStickSupport::archVL;
            assert(innerTile % totVL == 0 && "tile not a multiple of totVL");
            // Function simply copy the single input to an output.
            UnifiedStickSupportList::IterateFctOver4xF32 fct =
                [&](const KrnlBuilder &b,
                    mlir::SmallVectorImpl<Value> &inputOfF32Vals) {
                  return inputOfF32Vals[0];
                };
            create.krnl.forLoopIE(LitIE(0), LitIE(innerTile), totVL,
                /*par*/ false, [&](const KrnlBuilder kb, ValueRange loopInd) {
                  IndexExprScope innerScope(kb, &outerScope);
                  MDBuilder create(ck);
                  IndexExpr l = DimIE(loopInd[0]);
                  for (int64_t u = 0; u < U; ++u)
                    conversionSupportUSS.loadComputeStore(
                        create.krnl, fct, l, u);
                });
          }
        });
    rewriter.replaceOp(layoutTransform, allocVal);
    return success();
  }
};

//===----------------------------------------------------------------------===//
//===----------------------------------------------------------------------===//
// ONNXFusedOp lowering — one struct per zhigh.* kind.
// Each struct inherits FusedOpKindLowering<FusionT> which handles kind
// dispatch, retrieve/verify, and the inline fallback automatically.
// A benefit-0 FusedOpInlineFallback catch-all is registered in the general
// ONNX→Krnl pass (ConvertONNXToKrnl.cpp) for any unregistered kind.
//===----------------------------------------------------------------------===//

struct ZHighToZLowFusedExtLayoutTransformLowering
    : public FusedOpKindLowering<ExtLayoutTransformFusionHelper> {
  using Base = FusedOpKindLowering<ExtLayoutTransformFusionHelper>;
  using OpAdaptor = typename ONNXFusedOp::Adaptor;
  bool enableParallel = false;
  bool enableCollapse = false;
  bool disableSaturation = false;

  ZHighToZLowFusedExtLayoutTransformLowering(TypeConverter &typeConverter,
      MLIRContext *ctx, bool enableParallel, bool enableCollapse,
      bool disableSaturation)
      : Base(typeConverter, ctx), enableCollapse(enableCollapse),
        disableSaturation(disableSaturation) {
    this->enableParallel =
        enableParallel &&
        OnnxToKrnlLoweringConfiguration::enableSpecificParallelOps.isEnabled(
            ONNXFusedOp::getOperationName());
  }

  FailureOr<SmallVector<Value>> lowerVerified(ONNXFusedOp fusedOp,
      OpAdaptor adaptor, ConversionPatternRewriter &rewriter,
      ExtLayoutTransformFusionHelper &fusion) const override {
    Location loc = fusedOp.getLoc();
    MDBuilder create(rewriter, loc);
    // Single function-level scope: all DimsExpr must outlive the nested
    // blocks and loop lambdas where they are used, so one scope here is the
    // correct lifetime.  Local scopes inside nested {} would be destroyed
    // before the DimsExpr are consumed → dangling scope pointer → crash.
    IndexExprScope funcScope(create.krnl);

    Operation *op = fusedOp.getOperation();
    // inputs[0] is the single source ZTensor (isolated region contract).
    Value inputVal = adaptor.getInputs()[0];
    Value outputVal = fusedOp.getOutputs()[0];
    int64_t reshapeSplitAxis = fusion.reshapeSplitAxis;
    int64_t reshapeSplitFactor = fusion.reshapeSplitFactor;
    int64_t reshapeMergeAxis = fusion.reshapeMergeAxis;
    bool dlf16ToF32 = fusion.dlf16ToF32;
    std::optional<mlir::ArrayAttr> transposePattern = fusion.transposePattern;
    (void)fusion.finalLayout; // target layout encoded in outputVal's type

    int64_t inputRank = getRank(inputVal.getType());
    int64_t outputRank = getRank(outputVal.getType());
    // Innermost tile: full (64) or half (32) stick.
    int64_t innerTile =
        getExtendedLayoutTransformInnerTile(fusedOp.getInputs()[0].getType());
    if (innerTile == 0)
      return rewriter.notifyMatchFailure(op, "unsupported innermost dim");

    // Compute all derived DimsExpr from the source memref (inputVal).
    // inputVal is already lowered to memref; outputVal and body op results are
    // still tensor-typed, so we must NOT call getShapeAsDims on them (it would
    // emit memref.dim on a tensor, which is invalid).
    // Instead, derive outputDims and transposeDims from inputDims + params,
    // mirroring ZHighExtendedLayoutTransformOpShapeHelper::computeShape().

    // Step 0: source dims from the lowered input memref.
    DimsExpr inputDims;
    create.krnlIE.getShapeAsDims(inputVal, inputDims);

    // Step 1: apply optional split reshape.
    DimsExpr splitDims = inputDims;
    int64_t splitRank = inputRank;
    if (reshapeSplitAxis != -1) {
      splitDims.clear();
      for (int64_t d = 0; d < inputRank; ++d) {
        if (d != reshapeSplitAxis) {
          splitDims.emplace_back(inputDims[d]);
        } else {
          splitDims.emplace_back(inputDims[d].ceilDiv(reshapeSplitFactor));
          splitDims.emplace_back(LitIE(reshapeSplitFactor));
        }
      }
      splitRank = inputRank + 1;
    }

    // Step 2: apply optional transpose permutation.
    DimsExpr transposeDims = splitDims;
    if (transposePattern.has_value()) {
      transposeDims.clear();
      for (int64_t d = 0; d < splitRank; ++d) {
        int64_t permuteIndex = ArrayAttrIntVal(transposePattern, d);
        transposeDims.emplace_back(splitDims[permuteIndex]);
      }
    }

    // Step 3: apply optional merge reshape → these are the final output dims.
    DimsExpr outputDims = transposeDims;
    if (reshapeMergeAxis != -1) {
      outputDims.clear();
      for (int64_t d = 0; d < splitRank; ++d) {
        if (d != reshapeMergeAxis) {
          outputDims.emplace_back(transposeDims[d]);
        } else {
          outputDims.emplace_back(transposeDims[d] * transposeDims[d + 1]);
          ++d; // skip the merged dim
        }
      }
    }
    assert((int64_t)outputDims.size() == outputRank && "output dims mismatch");

    // Allocate the output buffer.
    Value allocVal;
    if (isZTensor(outputVal.getType())) {
      ZMemRefType zMemRefType = convertZTensorToMemRefType(outputVal.getType());
      allocVal = insertAllocForZMemRef(zMemRefType, outputDims, op, rewriter);
    } else {
      Type outputTensorType = outputVal.getType();
      Type convertedType = this->typeConverter->convertType(outputTensorType);
      int64_t alignment =
          KrnlTypeConverter::getDefaultAllocAlignment(outputTensorType);
      assert(convertedType && mlir::isa<MemRefType>(convertedType) &&
             "Failed to convert type to MemRefType");
      int64_t totVL = 64;
      MemRefType outputMemRefType = mlir::cast<MemRefType>(convertedType);
      allocVal = create.mem.alignedAllocWithSimdPadding(
          outputMemRefType, outputDims, totVL, alignment);
    }

    // Loop over the split iteration space, same as the original lowering.
    int64_t loopRank = (reshapeSplitAxis != -1) ? inputRank + 1 : inputRank;
    ValueRange loopDef = create.krnl.defineLoops(loopRank);
    DimsExpr lbs(loopRank, LitIE(0));
    DimsExpr ubs;
    for (int64_t din = 0; din < inputRank; ++din) {
      if (din == reshapeSplitAxis) {
        ubs.emplace_back(inputDims[din].ceilDiv(reshapeSplitFactor));
        ubs.emplace_back(LitIE(reshapeSplitFactor));
      } else {
        ubs.emplace_back(inputDims[din]);
      }
    }
    assert((int64_t)ubs.size() == loopRank && "missing ubs values");
    ubs[loopRank - 1] = ubs[loopRank - 1].ceilDiv(innerTile);

    // A neutral (1.f) scalar means the source chain had no trailing Mul
    // (only possible with dlf16ToF32); skip the multiply entirely rather than
    // emitting a multiply-by-one.
    bool hasMulScalar = dlf16ToF32 && fusion.mulScalar != 1.0f;

    // Same nest, collapse argument and windows as the unfused
    // ZHighToZLowExtendedLayoutTransformLowering above; bodyCost as there,
    // plus the multiply by the scalar.
    int64_t parLevels = std::min(loopRank - 1, (int64_t)2);
    GenOpMix perValue = {
        {GenericOps::ConversionGop, 1}, {GenericOps::MemGop, 2}};
    if (hasMulScalar)
      perValue[GenericOps::MulGop] = 1;
    KrnlParallelPlan plan(loopDef, enableCollapse,
        /*parFirstInclusiveDim=*/0, /*parLastExclusiveDim=*/parLevels,
        /*collapseLastExclusiveDim=*/parLevels,
        {.minTripCount = 4,
            .bodyCost = WorkMix()
                            .addSimd(perValue, rewriter.getF32Type(), innerTile)
                            .addScalar({{GenericOps::ScalarOnlyGop, 16}})});
    if (enableParallel) {
      plan.tryCreateParallel(
          create.krnl, op, "dlf16-f32 conversion fully parallelized", lbs, ubs);
    }
    Value scalarConst = hasMulScalar
                            ? create.math.constant(rewriter.getF32Type(),
                                  (double)fusion.mulScalar)
                            : nullptr;

    UnifiedStickSupportList conversionSupportUSS;
    if (dlf16ToF32) {
      assert(UnifiedStickSupport::stickLen == 64 &&
             "used 64 in FusedExtendedLayoutTransform");
      UnifiedStickSupport inputUSS(create.krnl, fusedOp.getInputs()[0],
          inputVal, /*read*/ true, false, disableSaturation);
      UnifiedStickSupport outputUSS(create.krnl, outputVal, allocVal,
          /*write*/ false, true, disableSaturation);
      conversionSupportUSS.list = {inputUSS, outputUSS};
    }

    create.krnl.iterateIE(loopDef, plan.optimizedLoopDef(), lbs, ubs,
        [&](const KrnlBuilder &ck, ValueRange indices) {
          MDBuilder create(ck);
          IndexExprScope outerScope(ck);
          DimsExpr loopIndices = DimListIE(indices);
          loopIndices[loopRank - 1] = loopIndices[loopRank - 1] * innerTile;

          // Input access function: merge split dims back.
          DimsExpr inputAF;
          for (int64_t d = 0; d < loopRank; ++d) {
            if (d == reshapeSplitAxis) {
              IndexExpr i = loopIndices[d] * reshapeSplitFactor;
              inputAF.emplace_back(i + loopIndices[d + 1]);
              ++d;
            } else {
              inputAF.emplace_back(loopIndices[d]);
            }
          }
          assert((int64_t)inputAF.size() == inputRank && "input issue");

          // Output access function: apply transpose then merge.
          DimsExpr outputAF = loopIndices;
          if (transposePattern.has_value()) {
            DimsExpr tmpAF = outputAF;
            outputAF.clear();
            for (int64_t d = 0; d < loopRank; ++d) {
              int64_t permuteIndex = ArrayAttrIntVal(transposePattern, d);
              outputAF.emplace_back(tmpAF[permuteIndex]);
            }
          }
          if (reshapeMergeAxis != -1) {
            DimsExpr tmpAF = outputAF;
            outputAF.clear();
            for (int64_t d = 0; d < loopRank; ++d) {
              if (d == reshapeMergeAxis) {
                IndexExpr i = tmpAF[d] * DimIE(transposeDims[d + 1]);
                outputAF.emplace_back(i + tmpAF[d + 1]);
                ++d;
              } else {
                outputAF.emplace_back(tmpAF[d]);
              }
            }
          }
          assert((int64_t)outputAF.size() == outputRank && "output issue");

          if (!dlf16ToF32) {
            Value inputOffset =
                create.krnl.getLinearOffsetIndexIE(inputVal, inputAF);
            Value outputOffset =
                create.krnl.getLinearOffsetIndexIE(allocVal, outputAF);
            Value len = create.math.constant(rewriter.getI64Type(), innerTile);
            create.krnl.memcpy(
                allocVal, inputVal, len, outputOffset, inputOffset);
          } else {
            conversionSupportUSS.list[0].beforeStickLoop(create.krnl, inputAF);
            conversionSupportUSS.list[1].beforeStickLoop(create.krnl, outputAF);
            int64_t U = 4;
            int64_t totVL = U * UnifiedStickSupport::archVL;
            assert(innerTile % totVL == 0 && "tile not a multiple of totVL");
            // Copy the single input to the output, scaled by the optional
            // trailing Mul's scalar.
            UnifiedStickSupportList::IterateFctOver4xF32 fct =
                [&](const KrnlBuilder &b,
                    mlir::SmallVectorImpl<Value> &inputOfF32Vals) {
                  if (!hasMulScalar)
                    return inputOfF32Vals[0];
                  MathBuilder createMath(b);
                  return createMath.mul(inputOfF32Vals[0], scalarConst);
                };
            create.krnl.forLoopIE(LitIE(0), LitIE(innerTile), totVL,
                /*par*/ false, [&](const KrnlBuilder kb, ValueRange loopInd) {
                  IndexExprScope innerScope(kb, &outerScope);
                  MDBuilder create(ck);
                  IndexExpr l = DimIE(loopInd[0]);
                  for (int64_t u = 0; u < U; ++u)
                    conversionSupportUSS.loadComputeStore(
                        create.krnl, fct, l, u);
                });
          }
        });

    return SmallVector<Value>{allocVal};
  }
};

//===----------------------------------------------------------------------===//
// Lowering for kind "zhigh.expand-mul-stick":
//   Unsqueeze(axis P) -> Mul(scalar)? -> Expand(dim P: 1->N) -> Reshape
//   (collapses mid-space dims [F, F+C-1]) -> ZHighStick
//
// Computed as a single tiled loop nest over the *original* (pre-unsqueeze)
// input's iteration space: the scalar-multiplied value is computed once per
// input element and fanned out to the N stickified output locations it is
// broadcast to, without ever materializing the intermediate
// unsqueeze/expand/reshape tensors.
//===----------------------------------------------------------------------===//

// Apply a Reshape that merges the run of dims [F, F + C - 1] into one (F ==
// -1: no merge). With \p indices null, maps the pre-reshape \p dims to the
// reshaped dims; otherwise maps the pre-reshape \p indices (within \p dims) to
// the reshaped indices, row major. Used both to size an output and to build its
// access function, so the two cannot disagree.
static DimsExpr collapseReshapeRun(
    const DimsExpr &dims, const DimsExpr *indices, int64_t F, int64_t C) {
  const DimsExpr &in = indices ? *indices : dims;
  if (F == -1)
    return in;
  DimsExpr out(in.begin(), in.begin() + F);
  IndexExpr merged = in[F];
  for (int64_t k = 1; k < C; ++k)
    merged =
        indices ? merged * DimIE(dims[F + k]) + in[F + k] : merged * in[F + k];
  out.emplace_back(merged);
  out.append(in.begin() + F + C, in.end());
  return out;
}

// Build the Rout-length output access function for expand-index n, given the
// R-length loop indices over the original (pre-unsqueeze) iteration space.
// midDims are the (R+1)-length conceptual unsqueeze+expand sizes: dims
// [0,P) come straight from the input, dim P is the expand axis (size N),
// dims (P,R] come from the input shifted by one. They are used as
// multipliers when re-flattening the reshape's collapsed run [F, F+C-1]
// (F == -1 means the reshape did not collapse anything).
static DimsExpr buildExpandMulStickOutputAF(DimsExpr &loopIndices, int64_t n,
    int64_t P, int64_t F, int64_t C, int64_t inputRank, DimsExpr &midDims) {
  DimsExpr midAF;
  for (int64_t d = 0; d <= inputRank; ++d) {
    if (d < P)
      midAF.emplace_back(loopIndices[d]);
    else if (d == P)
      midAF.emplace_back(LitIE(n));
    else
      midAF.emplace_back(loopIndices[d - 1]);
  }
  return collapseReshapeRun(midDims, &midAF, F, C);
}

struct ZHighToZLowFusedExpandMulStickLowering
    : public FusedOpKindLowering<ExpandMulStickFusionHelper> {
  using Base = FusedOpKindLowering<ExpandMulStickFusionHelper>;
  using OpAdaptor = typename ONNXFusedOp::Adaptor;
  bool enableParallel = false;
  bool enableCollapse = false;
  bool disableSaturation = false;

  ZHighToZLowFusedExpandMulStickLowering(TypeConverter &typeConverter,
      MLIRContext *ctx, bool enableParallel, bool enableCollapse,
      bool disableSaturation)
      : Base(typeConverter, ctx), enableCollapse(enableCollapse),
        disableSaturation(disableSaturation) {
    this->enableParallel =
        enableParallel &&
        OnnxToKrnlLoweringConfiguration::enableSpecificParallelOps.isEnabled(
            ONNXFusedOp::getOperationName());
  }

  FailureOr<SmallVector<Value>> lowerVerified(ONNXFusedOp fusedOp,
      OpAdaptor adaptor, ConversionPatternRewriter &rewriter,
      ExpandMulStickFusionHelper &fusion) const override {
    Location loc = fusedOp.getLoc();
    MDBuilder create(rewriter, loc);
    // Single function-level scope: all DimsExpr must outlive the nested
    // blocks and loop lambdas where they are used, so one scope here is the
    // correct lifetime (same rationale as
    // ZHighToZLowFusedExtLayoutTransformLowering above).
    IndexExprScope funcScope(create.krnl);

    Operation *op = fusedOp.getOperation();
    Value inputMemRef = adaptor.getInputs()[0]; // lowered memref, plain F32
    Value inputTensor =
        fusedOp.getInputs()[0]; // tensor, for UnifiedStickSupport
    Value outputTensor = fusedOp.getOutputs()[0]; // tensor-typed zTensor result

    int64_t P = fusion.unsqueezedPosition;
    int64_t N = fusion.expansionN;
    int64_t F = fusion.reshapeFirstCollapsedDim;
    int64_t C = fusion.reshapeCollapsedCount;
    float mulScalar = fusion.mulScalar;

    int64_t inputRank = getRank(inputMemRef.getType());   // R
    int64_t outputRank = getRank(outputTensor.getType()); // Rout

    // Step 0: source dims from the lowered (plain, unstickified) input.
    DimsExpr inputDims;
    create.krnlIE.getShapeAsDims(inputMemRef, inputDims);

    // Step 1: conceptual unsqueeze+expand sizes (rank R+1): insert the
    // expand axis (size N) at position P.
    DimsExpr midDims;
    for (int64_t d = 0; d <= inputRank; ++d) {
      if (d < P)
        midDims.emplace_back(inputDims[d]);
      else if (d == P)
        midDims.emplace_back(LitIE(N));
      else
        midDims.emplace_back(inputDims[d - 1]);
    }

    // Step 2: apply the reshape's head-collapse to get the final output
    // dims, used for allocation.
    DimsExpr outputDims =
        collapseReshapeRun(midDims, /*indices=*/nullptr, F, C);
    assert((int64_t)outputDims.size() == outputRank && "output dims mismatch");

    // Allocate the output buffer: always a ZTensor (the chain always ends in
    // ZHighStickOp).
    ZMemRefType zMemRefType =
        convertZTensorToMemRefType(outputTensor.getType());
    Value allocVal =
        insertAllocForZMemRef(zMemRefType, outputDims, op, rewriter);

    // Loop over the *original* input's iteration space (rank R), tiling only
    // the innermost dim by 64 (exact division, guaranteed by fusion
    // detection: the original input's innermost dim is always static and a
    // multiple of 64, and is never touched by unsqueeze/expand/reshape).
    int64_t loopRank = inputRank;
    ValueRange loopDef = create.krnl.defineLoops(loopRank);
    DimsExpr lbs(loopRank, LitIE(0));
    DimsExpr ubs = inputDims;
    ubs[loopRank - 1] = ubs[loopRank - 1].ceilDiv(64);

    // The two windows are deliberately different widths, because they answer
    // different questions.
    //
    // Collapse-safety reaches every level above the tiled one: the index map
    // this nest applies (buildExpandMulStickOutputAF) is injective -- distinct
    // input coordinates land on distinct output coordinates, and the N slots
    // one input element fans out to are N distinct coordinates too -- so no
    // two iterations write the same location and any run of levels may be
    // fused. Claiming less than that would not be conservatism, it would be a
    // false statement about the kernel that permanently hides the only wide
    // level this nest has (the sequence length at level 2 for a
    // [batch, kv-heads, seq, tiles] nest) from the cost model.
    //
    // Single-level parallelism is capped at the top two levels instead, as
    // every other site does. That is a judgement and not a safety claim: a
    // lone region on a deep level is entered an unknown number of times when
    // anything above it is dynamic, which is the case this whole cost model
    // exists to avoid. A group may still extend past level 1, because a group
    // *starts* at the top and so is entered once.
    //
    // The tiled innermost level is in neither window: it is the SIMD span
    // (dim/64 tiles of a 64-element convert), so it is both the narrowest
    // level and the one worth keeping vectorizable and sequential.
    //
    // bodyCost is per iteration of that innermost level: one 64-element tile
    // loaded in f32, multiplied by the scalar if any, converted to dlf16 with
    // saturation (a min and a max) once, and stored to N slots.
    GenOpMix perValue = {{GenericOps::ConversionGop, 1},
        {GenericOps::MinMaxGop, 2}, {GenericOps::MemGop, 1 + N}};
    if (mulScalar != 1.0f)
      perValue[GenericOps::MulGop] = 1;
    KrnlParallelPlan plan(loopDef, enableCollapse,
        /*parFirstInclusiveDim=*/0,
        /*parLastExclusiveDim=*/std::min(loopRank - 1, (int64_t)2),
        /*collapseLastExclusiveDim=*/loopRank - 1,
        {.minTripCount = 4,
            .bodyCost = WorkMix().addSimd(
                perValue, rewriter.getF32Type(), /*len=*/64)});

    // USS list: 1 read (input) + N writes (same output tensor/alloc, N
    // distinct instances so each can carry its own beforeStickLoop offset).
    SmallVector<Value, 8> ussVals{inputTensor}, ussMemRefs{inputMemRef};
    BitVector isReads(1 + N, false), isWrites(1 + N, false);
    isReads[0] = true;
    for (int64_t n = 0; n < N; ++n) {
      ussVals.push_back(outputTensor);
      ussMemRefs.push_back(allocVal);
      isWrites[1 + n] = true;
    }
    UnifiedStickSupportList uss(
        create.krnl, ussVals, ussMemRefs, isReads, isWrites, disableSaturation);
    // A neutral (1.f) scalar means the source chain had no Mul op at all
    // (ExpandMulStickFusionHelper::detectIfBeneficial leaves mulScalar at its
    // default when the Mul step is absent); skip the multiply entirely
    // rather than emitting a multiply-by-one.
    bool hasMulScalar = mulScalar != 1.0f;
    Value scalarConst =
        hasMulScalar
            ? create.math.constant(rewriter.getF32Type(), (double)mulScalar)
            : nullptr;

    // Emitted immediately before the iterate that consumes the plan, as every
    // other collapse site does: a krnl.collapse substitutes refs, so the
    // iterate must be handed optimizedLoopDef() and not the original list.
    if (enableParallel)
      plan.tryCreateParallel(
          create.krnl, op, "expand-mul-stick fused loop", lbs, ubs);

    create.krnl.iterateIE(loopDef, plan.optimizedLoopDef(), lbs, ubs,
        [&](const KrnlBuilder &ck, ValueRange indices) {
          MDBuilder create(ck);
          IndexExprScope outerScope(ck);
          DimsExpr loopIndices = DimListIE(indices);
          loopIndices[loopRank - 1] = loopIndices[loopRank - 1] * 64;

          // Input access function: the original loop indices, unchanged.
          uss.list[0].beforeStickLoop(create.krnl, loopIndices);
          // Output access functions: one per expand index n, mapping through
          // the unsqueeze/expand/reshape index-space transformation.
          for (int64_t n = 0; n < N; ++n) {
            DimsExpr outputAF = buildExpandMulStickOutputAF(
                loopIndices, n, P, F, C, inputRank, midDims);
            uss.list[1 + n].beforeStickLoop(create.krnl, outputAF);
          }

          int64_t U = 4;
          int64_t totVL = U * UnifiedStickSupport::archVL;
          create.krnl.forLoopIE(LitIE(0), LitIE(64), totVL, /*par*/ false,
              [&](const KrnlBuilder kb, ValueRange loopInd) {
                IndexExprScope innerScope(kb, &outerScope);
                MDBuilder create(ck);
                IndexExpr l = DimIE(loopInd[0]);
                for (int64_t u = 0; u < U; ++u) {
                  // Load the (sole) read reference; no-op for write-only ones.
                  uss.beforeCompute(create.krnl, l, u);
                  Value highIn, lowIn;
                  uss.list[0].get4xF32Vals(highIn, lowIn);

                  // Scale once (if there is a scalar to apply) and convert to
                  // dlf16 once, then reuse the same converted vector for all
                  // N write slots — avoids redoing the saturate+convert step
                  // N times for identical values.
                  MultiDialectBuilder<MathBuilder, ZLowBuilder> mcreate(
                      create.krnl);
                  Value highScaled = hasMulScalar
                                         ? mcreate.math.mul(highIn, scalarConst)
                                         : highIn;
                  Value lowScaled = hasMulScalar
                                        ? mcreate.math.mul(lowIn, scalarConst)
                                        : lowIn;
                  Value dlf16 = mcreate.zlow.convertF32ToDLF16(
                      highScaled, lowScaled, disableSaturation);

                  for (int64_t n = 0; n < N; ++n)
                    uss.list[1 + n].storeConvertedDLF16(
                        create.krnl, dlf16, l, u);
                }
              });
        });

    return SmallVector<Value>{allocVal};
  }
};

//===----------------------------------------------------------------------===//
// Lowering for kind "zhigh.concat-expand-stick":
//   Concat(2 inputs, axis A) -> Unsqueeze(axis P) -> Mul(scalar)? ->
//   F32ToDLF16 -> Expand(dim P: 1->N) -> Reshape (collapses [0..P]) ->
//   LayoutTransform
// or, for the 1-step stick tail:
//   Concat -> Unsqueeze(axis P) -> Mul(scalar)? -> Expand(dim P: 1->N) ->
//   Reshape -> ZHighStick
//
// Computed as an outer loop over dims [0,A) (shared by both concat inputs),
// containing two back-to-back tiled inner loop nests over dims [A,R) -- one
// per concat input -- each reading its own operand and fanning the
// converted value out to the N stickified output locations it broadcasts
// to, exactly like ZHighToZLowFusedExpandMulStickLowering above.
//
// buildExpandMulStickOutputAF is reused verbatim: it only needs a rank-R
// index tuple ranging over the *concatenated* extent at axis A, so operand
// 2's sub-loop simply adds operand 1's axis-A extent as an offset to that
// slot before calling it; operand 1 needs no shift (it occupies [0, S1)).
//
// When yieldConcatResult is set (the concat result also has uses outside the
// chain), a second output is materialized with two ordinary copy loops, one
// per operand, exactly like the standalone ONNXConcatOpLowering.
//===----------------------------------------------------------------------===//

struct ZHighToZLowFusedConcatExpandStickLowering
    : public FusedOpKindLowering<ConcatExpandStickFusionHelper> {
  using Base = FusedOpKindLowering<ConcatExpandStickFusionHelper>;
  using OpAdaptor = typename ONNXFusedOp::Adaptor;
  bool enableParallel = false;
  bool enableCollapse = false;
  bool disableSaturation = false;

  ZHighToZLowFusedConcatExpandStickLowering(TypeConverter &typeConverter,
      MLIRContext *ctx, bool enableParallel, bool enableCollapse,
      bool disableSaturation)
      : Base(typeConverter, ctx), enableCollapse(enableCollapse),
        disableSaturation(disableSaturation) {
    this->enableParallel =
        enableParallel &&
        OnnxToKrnlLoweringConfiguration::enableSpecificParallelOps.isEnabled(
            ONNXFusedOp::getOperationName());
  }

  // Emit the vectorized read-convert-store chunk (64 elements, U=4 SIMD
  // registers of archVL each) for one tile: load the operand's converted
  // F32 halves, run the F32->DLF16 conversion once, and fan the result out
  // to all N stickified output write instances. When concatWriteIdx is set,
  // also store the same (pre-conversion) F32 halves to the plain concat
  // result buffer, so that instance shares this tile's read with the
  // stickified writes instead of being re-read by a separate loop nest.
  // scalarConst, when non-null, is the (once-created) constant for the
  // chain's optional scalar Mul (either tail) -- applied to the F32 read
  // values right before the DLF16 conversion, after the concatWriteIdx store
  // below, since Concat's own result must reflect concat semantics, not the
  // later Mul. Null when the chain has no Mul.
  void emitVectorizedConversion(const KrnlBuilder &ck2,
      IndexExprScope &midScope, int64_t readIdx, int64_t N,
      std::optional<int64_t> concatWriteIdx, UnifiedStickSupportList &uss,
      bool effectiveDisableSaturation, Value scalarConst) const {
    MDBuilder create(ck2);
    int64_t U = 4;
    int64_t totVL = U * UnifiedStickSupport::archVL;
    create.krnl.forLoopIE(LitIE(0), LitIE(64), totVL, /*par*/ false,
        [&](const KrnlBuilder kb, ValueRange loopInd) {
          IndexExprScope innerScope(kb, &midScope);
          MDBuilder create(ck2);
          IndexExpr l = DimIE(loopInd[0]);
          for (int64_t u = 0; u < U; ++u) {
            uss.list[readIdx].beforeCompute(create.krnl, l, u);
            Value highIn, lowIn;
            uss.list[readIdx].get4xF32Vals(highIn, lowIn);
            if (concatWriteIdx.has_value()) {
              uss.list[*concatWriteIdx].set4xF32Vals(highIn, lowIn);
              uss.list[*concatWriteIdx].afterCompute(
                  create.krnl, l, u, /*tempBufferMemRef=*/nullptr);
            }
            MultiDialectBuilder<MathBuilder, ZLowBuilder> mcreate(create.krnl);
            Value highScaled =
                scalarConst ? mcreate.math.mul(highIn, scalarConst) : highIn;
            Value lowScaled =
                scalarConst ? mcreate.math.mul(lowIn, scalarConst) : lowIn;
            Value dlf16 = mcreate.zlow.convertF32ToDLF16(
                highScaled, lowScaled, effectiveDisableSaturation);
            for (int64_t n = 0; n < N; ++n)
              uss.list[2 + n].storeConvertedDLF16(create.krnl, dlf16, l, u);
          }
        });
  }

  // Body of one tile of an operand's inner loop nest: build the read access
  // function (operand's own local coordinate) and the N output access
  // functions (shifted at axis A for operand 2), then emit the vectorized
  // conversion for this tile.
  void emitOperandLoopBody(const KrnlBuilder &ck2, ValueRange indices,
      DimsExpr &outerIndices, int64_t readIdx, int64_t innerRank, int64_t A,
      int64_t R, int64_t N, int64_t P, int64_t F, int64_t C, DimsExpr &midDims,
      std::optional<IndexExpr> axisAShift,
      std::optional<int64_t> concatWriteIdx, UnifiedStickSupportList &uss,
      bool effectiveDisableSaturation, Value scalarConst) const {
    MDBuilder create(ck2);
    IndexExprScope midScope(ck2);
    // outerIndices are Dim-kind index exprs bound to the outer loop's own
    // (now-enclosing) scope; Dim/Symbol/Affine-kind index exprs cannot cross
    // a scope boundary as-is (only literals can, via isEnclosingScope()) --
    // re-home them into this scope before combining with innerIndices,
    // exactly as ProcessStickData.cpp does for the same reason.
    DimsExpr rehomedOuterIndices =
        DimListIE(llvm::ArrayRef<IndexExpr>(outerIndices));
    DimsExpr rehomedMidDims = DimListIE(llvm::ArrayRef<IndexExpr>(midDims));
    DimsExpr innerIndices = DimListIE(indices);
    innerIndices[innerRank - 1] = innerIndices[innerRank - 1] * 64;

    // Read access function: operand's own local coordinate.
    DimsExpr readAF = rehomedOuterIndices;
    for (IndexExpr &e : innerIndices)
      readAF.emplace_back(e);
    uss.list[readIdx].beforeStickLoop(create.krnl, readAF);

    // Output access function: shift axis A when requested. axisAShift is
    // itself a Dim-kind expr bound to the enclosing (outer-loop) scope, so
    // it must be re-homed into this (nested) scope too before combining --
    // same rationale as outerIndices above; DimIE(...) re-homes a single
    // IndexExpr the same way DimListIE(...) does for a list.
    DimsExpr combinedIndices = readAF;
    if (axisAShift.has_value())
      combinedIndices[A] = combinedIndices[A] + DimIE(*axisAShift);
    // combinedIndices is also the concat result's own coordinate (the
    // operand's coordinate shifted at axis A), so hand it directly to the
    // concat write instance -- no expand/reshape access function needed.
    if (concatWriteIdx.has_value())
      uss.list[*concatWriteIdx].beforeStickLoop(create.krnl, combinedIndices);
    for (int64_t n = 0; n < N; ++n) {
      DimsExpr outputAF = buildExpandMulStickOutputAF(
          combinedIndices, n, P, F, C, R, rehomedMidDims);
      uss.list[2 + n].beforeStickLoop(create.krnl, outputAF);
    }

    emitVectorizedConversion(ck2, midScope, readIdx, N, concatWriteIdx, uss,
        effectiveDisableSaturation, scalarConst);
  }

  // Emit the tiled loop nest for one concat operand: iterate over its own
  // dims [A, R), tiling only the innermost dim by 64 (exact division,
  // guaranteed by fusion detection). readIdx selects which USS read entry
  // (0 or 1) to use; axisAShift, when set, is added to the axis-A slot
  // only when building the *output* access function (operand 2 sits
  // after operand 1's extent in the concatenated coordinate space).
  void emitOperandLoop(const KrnlBuilder &ck, DimsExpr &outerIndices,
      int64_t readIdx, DimsExpr &operandDims,
      std::optional<IndexExpr> axisAShift, int64_t A, int64_t R, int64_t N,
      int64_t P, int64_t F, int64_t C, DimsExpr &midDims,
      std::optional<int64_t> concatWriteIdx, UnifiedStickSupportList &uss,
      bool effectiveDisableSaturation, Value scalarConst) const {
    MDBuilder create(ck);
    int64_t innerRank = R - A; // always >= 2, since A <= R - 2.
    ValueRange innerLoopDef = create.krnl.defineLoops(innerRank);
    DimsExpr innerLbs(innerRank, LitIE(0));
    DimsExpr innerUbs;
    for (int64_t d = A; d < R; ++d)
      innerUbs.emplace_back(DimIE(operandDims[d]));
    innerUbs[innerRank - 1] = innerUbs[innerRank - 1].ceilDiv(64);

    create.krnl.iterateIE(innerLoopDef, innerLoopDef, innerLbs, innerUbs,
        [&](const KrnlBuilder &ck2, ValueRange indices) {
          emitOperandLoopBody(ck2, indices, outerIndices, readIdx, innerRank, A,
              R, N, P, F, C, midDims, axisAShift, concatWriteIdx, uss,
              effectiveDisableSaturation, scalarConst);
        });
  }

  FailureOr<SmallVector<Value>> lowerVerified(ONNXFusedOp fusedOp,
      OpAdaptor adaptor, ConversionPatternRewriter &rewriter,
      ConcatExpandStickFusionHelper &fusion) const override {
    Location loc = fusedOp.getLoc();
    MDBuilder create(rewriter, loc);
    // Single function-level scope: all DimsExpr must outlive the nested
    // blocks and loop lambdas where they are used (same rationale as
    // ZHighToZLowFusedExpandMulStickLowering above).
    IndexExprScope funcScope(create.krnl);

    Operation *op = fusedOp.getOperation();
    Value input1MemRef = adaptor.getInputs()[0]; // lowered memref, plain F32
    Value input2MemRef = adaptor.getInputs()[1];
    Value input1Tensor =
        fusedOp.getInputs()[0]; // tensor, for UnifiedStickSupport
    Value input2Tensor = fusedOp.getInputs()[1];
    Value outputTensor = fusedOp.getOutputs()[0]; // tensor-typed zTensor result

    int64_t A = fusion.concatAxis;
    int64_t P = fusion.unsqueezedPosition;
    int64_t N = fusion.expansionN;
    int64_t F = fusion.reshapeFirstCollapsedDim;
    int64_t C = fusion.reshapeCollapsedCount;
    bool effectiveDisableSaturation = fusion.noSaturation || disableSaturation;
    // The optional scalar Mul (either tail) is applied in F32 right before
    // the DLF16 conversion, in emitVectorizedConversion. A neutral (1.f)
    // scalar means the source chain had no Mul op (mulScalar stays at its
    // default then) -- skip the multiply entirely rather than emitting a
    // multiply-by-one, exactly like ZHighToZLowFusedExpandMulStickLowering
    // above.
    bool hasMulScalar = fusion.mulScalar != 1.0f;
    Value scalarConst = hasMulScalar
                            ? create.math.constant(rewriter.getF32Type(),
                                  (double)fusion.mulScalar)
                            : nullptr;

    int64_t R = getRank(input1MemRef.getType()); // concat rank
    int64_t outputRank = getRank(outputTensor.getType());

    // Step 0: source dims from the two lowered (plain, unstickified) inputs.
    DimsExpr input1Dims, input2Dims;
    create.krnlIE.getShapeAsDims(input1MemRef, input1Dims);
    create.krnlIE.getShapeAsDims(input2MemRef, input2Dims);

    // Concatenated dims: identical everywhere except axis A, where the two
    // extents add up.
    DimsExpr concatDims = input1Dims;
    concatDims[A] = input1Dims[A] + input2Dims[A];

    // When the concat's own (plain, unstickified) result also has uses
    // outside the chain, materialize it as a second output: allocate it now
    // (before the USS list is built below) so it can be folded in as an
    // extra write instance in the same tiled loop nest that produces the
    // stickified outputs, exactly like ONNXConcatOpLowering
    // (Tensor/Concat.cpp) would copy each operand at its own coordinates,
    // shifting the axis-A slot by the first operand's extent for the second
    // operand -- but without a separate loop nest to do so.
    Value concatResultTensor, concatAlloc;
    if (fusion.yieldConcatResult) {
      concatResultTensor = fusedOp.getOutputs()[1];
      Type concatConvertedType =
          this->typeConverter->convertType(concatResultTensor.getType());
      assert(concatConvertedType && isa<MemRefType>(concatConvertedType) &&
             "Failed to convert type to MemRefType");
      int64_t concatAlignment = KrnlTypeConverter::getDefaultAllocAlignment(
          concatResultTensor.getType());
      concatAlloc = create.mem.alignedAlloc(
          cast<MemRefType>(concatConvertedType), concatDims, concatAlignment);
    }

    // Step 1: conceptual unsqueeze+expand sizes (rank R+1): insert the
    // expand axis (size N) at position P.
    DimsExpr midDims;
    for (int64_t d = 0; d <= R; ++d) {
      if (d < P)
        midDims.emplace_back(concatDims[d]);
      else if (d == P)
        midDims.emplace_back(LitIE(N));
      else
        midDims.emplace_back(concatDims[d - 1]);
    }

    // Step 2: apply the reshape's head-collapse to get the final output
    // dims, used for allocation.
    // TODO: maybe refactor this into a helper function, since it's identical to
    // the one in ZHighToZLowFusedExpandMulStickLowering above.
    DimsExpr outputDims;
    if (F == -1) {
      outputDims = midDims; // Rout == R + 1
    } else {
      for (int64_t d = 0; d < F; ++d)
        outputDims.emplace_back(midDims[d]);
      IndexExpr mergedSize = midDims[F];
      for (int64_t k = 1; k < C; ++k)
        mergedSize = mergedSize * midDims[F + k];
      outputDims.emplace_back(mergedSize);
      for (int64_t d = F + C; d <= R; ++d)
        outputDims.emplace_back(midDims[d]);
    }
    assert((int64_t)outputDims.size() == outputRank && "output dims mismatch");

    // Allocate the output buffer: always a ZTensor (the chain always ends in
    // either an ONNXLayoutTransformOp or a ZHighStickOp targeting a ZTensor,
    // depending on which tail the fusion matched).
    ZMemRefType zMemRefType =
        convertZTensorToMemRefType(outputTensor.getType());
    Value allocVal =
        insertAllocForZMemRef(zMemRefType, outputDims, op, rewriter);

    // USS list: 2 reads (one per concat input) + N writes (same output
    // tensor/alloc, N distinct instances so each can carry its own
    // beforeStickLoop offset) + optionally 1 more write for the plain concat
    // result (shared by both operands' loops, one instance is enough since
    // each operand's loop calls beforeStickLoop with its own offset before
    // using it, just like the N stickified-output instances above).
    SmallVector<Value, 8> ussVals{input1Tensor, input2Tensor},
        ussMemRefs{input1MemRef, input2MemRef};
    BitVector isReads(2 + N, false), isWrites(2 + N, false);
    isReads[0] = true;
    isReads[1] = true;
    for (int64_t n = 0; n < N; ++n) {
      ussVals.push_back(outputTensor);
      ussMemRefs.push_back(allocVal);
      isWrites[2 + n] = true;
    }
    std::optional<int64_t> concatWriteIdx;
    if (fusion.yieldConcatResult) {
      concatWriteIdx = ussVals.size();
      ussVals.push_back(concatResultTensor);
      ussMemRefs.push_back(concatAlloc);
      isReads.push_back(false);
      isWrites.push_back(true);
    }
    UnifiedStickSupportList uss(create.krnl, ussVals, ussMemRefs, isReads,
        isWrites, effectiveDisableSaturation);

    if (A > 0) {
      ValueRange outerLoopDef = create.krnl.defineLoops(A);
      DimsExpr outerLbs(A, LitIE(0));
      DimsExpr outerUbs;
      for (int64_t d = 0; d < A; ++d)
        outerUbs.emplace_back(concatDims[d]);
      int64_t maxId = std::min(A, (int64_t)2);
      // Collapse-eligible over the whole outer window. The levels in it are
      // plain iteration dims of the concatenated space with no exclusions --
      // the concat axis A and everything below it belong to the inner
      // per-operand nests, not here -- and the body indexes them verbatim
      // (see emitOperandLoopBody's readAF), so a fused index recovered by
      // div/mod is exactly as valid as the original one.
      //
      // This is the granite shape the collapse work exists for: with the
      // window left single-level the region lands on dim 0 alone, which is
      // the dynamic batch, so at decode (batch 1) it forks a thread team
      // around one iteration while dim 1 (the kv-head count) sits
      // sequentially inside it.
      //
      // bodyCost is measured per iteration of the *innermost level of the
      // bounds handed over*, i.e. one iteration of outer level A-1, and that
      // is both operand loops in full: every 64-element tile of dims [A, R),
      // loaded in f32, multiplied by the scalar if any, converted to dlf16
      // with saturation and fanned out to N stick writes (one more for the
      // plain concat result, if kept). A dynamic size there (seq) gets the
      // benefit of the doubt.
      int64_t numWrites = N + (concatWriteIdx ? 1 : 0);
      GenOpMix perValue = {{GenericOps::ConversionGop, 1},
          {GenericOps::MinMaxGop, 2}, {GenericOps::MemGop, 1 + numWrites}};
      if (hasMulScalar)
        perValue[GenericOps::MulGop] = 1;
      WorkMix bodyCost =
          WorkMix().addSimd(perValue, rewriter.getF32Type(), concatDims[R - 1]);
      for (int64_t d = A; d < R - 1; ++d)
        bodyCost.mul(concatDims[d]);
      KrnlParallelPlan plan(outerLoopDef, enableCollapse,
          /*parFirstInclusiveDim=*/0, /*parLastExclusiveDim=*/maxId,
          /*collapseLastExclusiveDim=*/maxId,
          {.minTripCount = 4, .bodyCost = bodyCost});
      if (enableParallel) {
        plan.tryCreateParallel(create.krnl, op,
            "concat-expand-stick fused outer loop", outerLbs, outerUbs);
      }
      create.krnl.iterateIE(outerLoopDef, plan.optimizedLoopDef(), outerLbs,
          outerUbs, [&](const KrnlBuilder &ck, ValueRange indices) {
            MDBuilder create(ck);
            IndexExprScope outerScope(ck);
            DimsExpr outerIndices = DimListIE(indices);
            emitOperandLoop(ck, outerIndices, 0, input1Dims, std::nullopt, A, R,
                N, P, F, C, midDims, concatWriteIdx, uss,
                effectiveDisableSaturation, scalarConst);
            emitOperandLoop(ck, outerIndices, 1, input2Dims,
                DimIE(input1Dims[A]), A, R, N, P, F, C, midDims, concatWriteIdx,
                uss, effectiveDisableSaturation, scalarConst);
          });
    } else {
      DimsExpr emptyOuter;
      emitOperandLoop(create.krnl, emptyOuter, 0, input1Dims, std::nullopt, A,
          R, N, P, F, C, midDims, concatWriteIdx, uss,
          effectiveDisableSaturation, scalarConst);
      emitOperandLoop(create.krnl, emptyOuter, 1, input2Dims,
          DimIE(input1Dims[A]), A, R, N, P, F, C, midDims, concatWriteIdx, uss,
          effectiveDisableSaturation, scalarConst);
    }

    if (!fusion.yieldConcatResult)
      return SmallVector<Value>{allocVal};
    return SmallVector<Value>{allocVal, concatAlloc};
  }
};

//===----------------------------------------------------------------------===//
// Lowering for kind "zhigh.unstick-split-heads":
//   ZHighUnstick (3D/3DS, (A, S, C)) -> Reshape (A, S, N, H, D) ->
//   Transpose (optional, D stays last) -> Split (N unit slices on the N axis)
//
// Output k is:
//   out_k[perm(a, s, 0, h, d)] = unstick(in)[a, s, k*H*D + h*D + d]
//
// One loop nest over (a, j, s), where j in [0, H*D/64) is the stick column
// inside one of the N slices of the innermost dim. In the 3D/3DS layouts,
// the sticks of consecutive s for a fixed (a, stick column) are contiguous,
// and so are the output rows (D is innermost) for a fixed (a, h). With s
// innermost, every read and every write is a stream. Each iteration converts
// N sticks, one per output. A stick holds 64 consecutive values: two whole
// heads when D == 32, or a 64-aligned part of one head when D % 64 == 0. It
// is read once and stored as two 32-value halves, each half to its own
// output row.
//
// A stick-3DS output (Squeeze -> Reshape (A * H, S, D) -> 3DS Stick folded
// in) is not converted: its rows (a * H + h, s) are D consecutive values of
// one input row, so each chunk of min(D, 64) values is copied as dlf16 from
// the input stick to the output stick. With D == 32, the upper half of each
// output stick is left uninitialized, as by the Stick it replaces.
//
// All N outputs are written by the same loop nest (one parallel region).
//===----------------------------------------------------------------------===//

struct ZHighToZLowFusedUnstickSplitHeadsLowering
    : public FusedOpKindLowering<UnstickSplitHeadsFusionHelper> {
  using Base = FusedOpKindLowering<UnstickSplitHeadsFusionHelper>;
  using OpAdaptor = typename ONNXFusedOp::Adaptor;
  bool enableParallel = false;
  bool enableCollapse = false;
  bool disableSaturation = false;

  ZHighToZLowFusedUnstickSplitHeadsLowering(TypeConverter &typeConverter,
      MLIRContext *ctx, bool enableParallel, bool enableCollapse,
      bool disableSaturation)
      : Base(typeConverter, ctx), enableCollapse(enableCollapse),
        disableSaturation(disableSaturation) {
    this->enableParallel =
        enableParallel &&
        OnnxToKrnlLoweringConfiguration::enableSpecificParallelOps.isEnabled(
            ONNXFusedOp::getOperationName());
  }

  // Map an (A, S, N, H, D)-space tuple to the output space by applying the
  // optional transpose. Used both for the output dims (with the N slot set to
  // the size 1 of each output) and for the output access functions (with the
  // N slot set to index 0), so the two can never disagree.
  static DimsExpr mapReshapedToOutput(
      const DimsExpr &reshaped, std::optional<ArrayAttr> transposePattern) {
    if (!transposePattern.has_value())
      return reshaped;
    DimsExpr result;
    for (int64_t p = 0; p < (int64_t)reshaped.size(); ++p)
      result.emplace_back(reshaped[ArrayAttrIntVal(transposePattern, p)]);
    return result;
  }

  FailureOr<SmallVector<Value>> lowerVerified(ONNXFusedOp fusedOp,
      OpAdaptor adaptor, ConversionPatternRewriter &rewriter,
      UnstickSplitHeadsFusionHelper &fusion) const override {
    Location loc = fusedOp.getLoc();
    MDBuilder create(rewriter, loc);
    // Single function-level scope, same rationale as
    // ZHighToZLowFusedExtLayoutTransformLowering above.
    IndexExprScope funcScope(create.krnl);

    Operation *op = fusedOp.getOperation();
    // inputs[0] is the Unstick's ZTensor (first external operand of the
    // first chain op); a later input, if any, is the Reshape shape, unused
    // here since the output dims follow from the input dims and the params.
    Value inputTensor = fusedOp.getInputs()[0];
    Value inputMemRef = adaptor.getInputs()[0];
    if (!isZTensor(inputTensor.getType()))
      return rewriter.notifyMatchFailure(op, "expected a zTensor input");

    int64_t N = fusion.numSplits;
    int64_t H = fusion.numHeads;
    int64_t D = fusion.headDim;
    std::optional<ArrayAttr> transposePattern = fusion.transposePattern;
    int64_t sticksPerSlice = (H * D) / 64;
    constexpr int64_t stickLen = UnifiedStickSupport::stickLen;
    constexpr int64_t halfStick = stickLen / 2;
    // One half stick is U vectors of archVL values.
    constexpr int64_t U = halfStick / UnifiedStickSupport::archVL;
    static_assert(U * UnifiedStickSupport::archVL == halfStick,
        "half stick must be a whole number of vectors");

    // Source dims (A, S, C) from the lowered input.
    DimsExpr inputDims;
    create.krnlIE.getShapeAsDims(inputMemRef, inputDims);
    IndexExpr A = inputDims[0];
    IndexExpr S = inputDims[1];

    // F32 output dims: (A, S, 1, H, D) through the transpose.
    DimsExpr outputDims = mapReshapedToOutput(
        {A, S, LitIE(1), LitIE(H), LitIE(D)}, transposePattern);
    // Stick-3DS output dims: (A * H, S, D).
    DimsExpr stickOutputDims = {A * LitIE(H), S, LitIE(D)};
    auto isStick = [&](int64_t k) {
      return fusion.outputModes[k] ==
             UnstickSplitHeadsFusionHelper::OutputMode::Stick3DS;
    };

    SmallVector<Value> allocs;
    for (int64_t k = 0; k < N; ++k) {
      Type outputTensorType = fusedOp.getOutputs()[k].getType();
      if (isStick(k)) {
        ZMemRefType zMemRefType = convertZTensorToMemRefType(outputTensorType);
        allocs.emplace_back(
            insertAllocForZMemRef(zMemRefType, stickOutputDims, op, rewriter));
        continue;
      }
      Type convertedType = this->typeConverter->convertType(outputTensorType);
      assert(convertedType && mlir::isa<MemRefType>(convertedType) &&
             "Failed to convert type to MemRefType");
      int64_t alignment =
          KrnlTypeConverter::getDefaultAllocAlignment(outputTensorType);
      allocs.emplace_back(create.mem.alignedAllocWithSimdPadding(
          mlir::cast<MemRefType>(convertedType), outputDims, stickLen,
          alignment));
    }

    // One read reference for the stickified input, one write reference per
    // F32 output. Stick-3DS outputs use krnl.memcpy instead.
    UnifiedStickSupport inputUSS(create.krnl, inputTensor, inputMemRef,
        /*read*/ true, /*write*/ false, disableSaturation);
    SmallVector<std::optional<UnifiedStickSupport>, 4> outputUSS(N);
    for (int64_t k = 0; k < N; ++k)
      if (!isStick(k))
        outputUSS[k].emplace(create.krnl, fusedOp.getOutputs()[k], allocs[k],
            /*read*/ false, /*write*/ true, disableSaturation);
    // Values copied per memcpy for stick-3DS outputs: one head (D == 32) or
    // one whole stick (D % 64 == 0).
    int64_t copyLen = std::min(D, stickLen);

    // One loop nest over (a, j, s) writing all N outputs.
    ValueRange loopDef = create.krnl.defineLoops(3);
    DimsExpr lbs(3, LitIE(0));
    DimsExpr ubs = {A, LitIE(sticksPerSlice), S};
    // The index map is injective: distinct (a, j, s, k, half) write
    // distinct locations, so any run of levels may be collapsed, including
    // s (the conversion of the N sticks is unrolled inside the body, so s is
    // not a SIMD span). Single-level parallelism stays on the top two
    // levels, as in the other fused lowerings. bodyCost: one 64-element
    // stick per output, converted to f32 or copied (counted as a conversion,
    // a load and a store per vector).
    KrnlParallelPlan plan(loopDef, enableCollapse,
        /*parFirstInclusiveDim=*/0, /*parLastExclusiveDim=*/2,
        /*collapseLastExclusiveDim=*/3,
        {.minTripCount = 4,
            .bodyCost = WorkMix()
                            .addSimd({{GenericOps::ConversionGop, 1},
                                         {GenericOps::MemGop, 2}},
                                rewriter.getF32Type(), stickLen)
                            .mul(N)});
    if (enableParallel)
      plan.tryCreateParallel(
          create.krnl, op, "unstick-split-heads fused loop", lbs, ubs);

    create.krnl.iterateIE(loopDef, plan.optimizedLoopDef(), lbs, ubs,
        [&](const KrnlBuilder &ck, ValueRange indices) {
          MDBuilder create(ck);
          IndexExprScope outerScope(ck);
          DimsExpr loopIndices = DimListIE(indices);
          IndexExpr a = loopIndices[0];
          IndexExpr j = loopIndices[1];
          IndexExpr s = loopIndices[2];
          for (int64_t k = 0; k < N; ++k) {
            // Stick (j + k * sticksPerSlice) of row (a, s).
            IndexExpr inputCol =
                (j + LitIE(k * sticksPerSlice)) * LitIE(stickLen);
            if (isStick(k)) {
              Value len = create.math.constant(rewriter.getI64Type(), copyLen);
              for (int64_t c = 0; c < stickLen / copyLen; ++c) {
                // Value e of slice k is at (h, d) of row (a, s); it goes to
                // row (a * H + h, s) of the stickified output.
                IndexExpr e = j * LitIE(stickLen) + LitIE(c * copyLen);
                IndexExpr h = e.floorDiv(D);
                IndexExpr d = e % D;
                DimsExpr inputAF = {a, s, inputCol + LitIE(c * copyLen)};
                DimsExpr outputAF = {a * LitIE(H) + h, s, d};
                Value inputOffset =
                    create.krnl.getLinearOffsetIndexIE(inputMemRef, inputAF);
                Value outputOffset =
                    create.krnl.getLinearOffsetIndexIE(allocs[k], outputAF);
                create.krnl.memcpy(
                    allocs[k], inputMemRef, len, outputOffset, inputOffset);
              }
              continue;
            }
            DimsExpr inputAF = {a, s, inputCol};
            inputUSS.beforeStickLoop(create.krnl, inputAF);
            for (int64_t half = 0; half < 2; ++half) {
              // Position of this half stick among the H * D values of
              // slice k, and the (h, d) it starts at.
              IndexExpr e = j * LitIE(stickLen) + LitIE(half * halfStick);
              IndexExpr h = e.floorDiv(D);
              IndexExpr d = e % D;
              DimsExpr outputAF =
                  mapReshapedToOutput({a, s, LitIE(0), h, d}, transposePattern);
              outputUSS[k]->beforeStickLoop(create.krnl, outputAF);
              for (int64_t u = 0; u < U; ++u) {
                inputUSS.beforeCompute(create.krnl, LitIE(half * halfStick), u);
                Value highVal, lowVal;
                inputUSS.get4xF32Vals(highVal, lowVal);
                outputUSS[k]->set4xF32Vals(highVal, lowVal);
                outputUSS[k]->afterCompute(
                    create.krnl, LitIE(0), u, /*tempBufferMemRef=*/nullptr);
              }
            }
          }
        });
    return allocs;
  }
};

//===----------------------------------------------------------------------===//
// Lowering for kind "zhigh.mul-add-stick":
//   (A0 * A1) +/- (B0 * B1) -> [* k] -> Reshape (rank 3) -> ZHighStick 3D/3DS
//
// Each of the four Mul operands is read once (broadcast ones, e.g. rotary
// cos/sin tables, through their static size-1 dims), and the result is
// computed, converted to dlf16, and stored once, without materializing any of
// the F32 intermediate tensors. The loop nest is the join's rank R iteration
// space, with its innermost dim D tiled by (half) sticks:
//   out[collapse(i_0, .., i_{R-2}), i_{R-1}] =
//       (A0 * A1 +/- B0 * B1)[i_0, .., i_{R-1}] * k
// where collapse merges the Reshape's run [F, F + C - 1] (collapseReshapeRun).
//===----------------------------------------------------------------------===//

struct ZHighToZLowFusedMulAddStickLowering
    : public FusedOpKindLowering<MulAddStickFusionHelper> {
  using Base = FusedOpKindLowering<MulAddStickFusionHelper>;
  using OpAdaptor = typename ONNXFusedOp::Adaptor;
  bool enableParallel = false;
  bool enableCollapse = false;
  bool disableSaturation = false;

  ZHighToZLowFusedMulAddStickLowering(TypeConverter &typeConverter,
      MLIRContext *ctx, bool enableParallel, bool enableCollapse,
      bool disableSaturation)
      : Base(typeConverter, ctx), enableCollapse(enableCollapse),
        disableSaturation(disableSaturation) {
    this->enableParallel =
        enableParallel &&
        OnnxToKrnlLoweringConfiguration::enableSpecificParallelOps.isEnabled(
            ONNXFusedOp::getOperationName());
  }

  FailureOr<SmallVector<Value>> lowerVerified(ONNXFusedOp fusedOp,
      OpAdaptor adaptor, ConversionPatternRewriter &rewriter,
      MulAddStickFusionHelper &fusion) const override {
    Location loc = fusedOp.getLoc();
    MDBuilder create(rewriter, loc);
    // Single function-level scope, same rationale as
    // ZHighToZLowFusedExtLayoutTransformLowering above.
    IndexExprScope funcScope(create.krnl);
    Operation *op = fusedOp.getOperation();

    // The four Mul operands, by role: A0, A1 (MulA) and B0, B1 (MulB), where
    // the join computes MulA +/- MulB. They are block arguments of the
    // (verified) body; their numbers give the matching fused op inputs. Any
    // other input (e.g. a computed Reshape shape) is unused: the output dims
    // follow from the operand dims and the params.
    Operation *joinOp = fusion.getJoinOp();
    auto mulA = joinOp->getOperand(0).getDefiningOp<ONNXMulOp>();
    auto mulB = joinOp->getOperand(1).getDefiningOp<ONNXMulOp>();
    SmallVector<Value, 4> operandTensors, operandMemRefs;
    for (ONNXMulOp mulOp : {mulA, mulB}) {
      for (Value v : {mulOp.getA(), mulOp.getB()}) {
        auto arg = dyn_cast<BlockArgument>(v);
        if (!arg)
          return rewriter.notifyMatchFailure(op, "mul operand not an input");
        operandTensors.emplace_back(fusedOp.getInputs()[arg.getArgNumber()]);
        operandMemRefs.emplace_back(adaptor.getInputs()[arg.getArgNumber()]);
      }
    }
    Value outputTensor = fusedOp.getOutputs()[0];

    // Join dims (rank R): per dim, the size of any operand that is not
    // statically 1 there (detection proved them all the same).
    int64_t R = getRank(joinOp->getResult(0).getType());
    DimsExpr joinDims;
    for (int64_t o = 0; o < R; ++o) {
      IndexExpr dim = LitIE(1);
      for (Value m : operandMemRefs) {
        int64_t i = o - (R - getRank(m.getType()));
        if (i >= 0 && getShape(m.getType(), i) != 1) {
          dim = create.krnlIE.getShapeAsDim(m, i);
          break;
        }
      }
      joinDims.emplace_back(dim);
    }
    int64_t F = fusion.reshapeFirstCollapsedDim;
    int64_t C = fusion.reshapeCollapsedCount;
    DimsExpr outputDims =
        collapseReshapeRun(joinDims, /*indices=*/nullptr, F, C);

    ZMemRefType zMemRefType =
        convertZTensorToMemRefType(outputTensor.getType());
    Value allocVal =
        insertAllocForZMemRef(zMemRefType, outputDims, op, rewriter);

    // Innermost dim D: one half stick (D == 32) or D / 64 whole sticks, each
    // tile being U vectors of archVL values.
    constexpr int64_t stickLen = UnifiedStickSupport::stickLen;
    constexpr int64_t archVL = UnifiedStickSupport::archVL;
    int64_t D = getShape(joinOp->getResult(0).getType(), -1);
    int64_t tile = std::min(D, stickLen);
    int64_t U = tile / archVL;
    assert(tile % archVL == 0 && D % tile == 0 && "D == 32 or D % 64 == 0");

    // Read references (A0, A1, B0, B1) and one write reference (the stick).
    BitVector isReads(4, true), isWrites(4, false);
    UnifiedStickSupportList readUSS(create.krnl, operandTensors, operandMemRefs,
        isReads, isWrites, disableSaturation);
    UnifiedStickSupport outputUSS(create.krnl, outputTensor, allocVal,
        /*read*/ false, /*write*/ true, disableSaturation);
    // A neutral (1.f) scalar means no scalar Mul (or a Mul by one): skip it.
    bool hasMulScalar = fusion.mulScalar != 1.0f;
    Value scalarConst = hasMulScalar
                            ? create.math.constant(rewriter.getF32Type(),
                                  (double)fusion.mulScalar)
                            : nullptr;

    // Loops (i_0, .., i_{R-3}, j, i_{R-2}) with j over the D / tile tiles:
    // for a fixed tile, consecutive i_{R-2} write consecutive stick rows and
    // read consecutive rows of the operands.
    ValueRange loopDef = create.krnl.defineLoops(R);
    DimsExpr lbs(R, LitIE(0));
    DimsExpr ubs;
    for (int64_t d = 0; d < R - 2; ++d)
      ubs.emplace_back(joinDims[d]);
    ubs.emplace_back(LitIE(D / tile));
    ubs.emplace_back(joinDims[R - 2]);
    // The index map is injective: distinct iterations write distinct output
    // locations, so any run of levels may be collapsed (the tile itself is
    // fully unrolled in the body, so no level is a SIMD span). Single-level
    // parallelism stays on the top two levels, as in the other fused
    // lowerings. bodyCost: one tile: per value, two multiplies, an add,
    // saturation (a min and a max) and a conversion, four f32 loads and a
    // dlf16 store.
    KrnlParallelPlan plan(loopDef, enableCollapse,
        /*parFirstInclusiveDim=*/0, /*parLastExclusiveDim=*/2,
        /*collapseLastExclusiveDim=*/R,
        {.minTripCount = 4,
            .bodyCost = WorkMix().addSimd(
                {{GenericOps::MulGop, 2}, {GenericOps::ArithmeticGop, 1},
                    {GenericOps::MinMaxGop, 2}, {GenericOps::ConversionGop, 1},
                    {GenericOps::MemGop, 5}},
                rewriter.getF32Type(), tile)});
    if (enableParallel)
      plan.tryCreateParallel(
          create.krnl, op, "mul-add-stick fused loop", lbs, ubs);

    create.krnl.iterateIE(loopDef, plan.optimizedLoopDef(), lbs, ubs,
        [&](const KrnlBuilder &ck, ValueRange indices) {
          MDBuilder create(ck);
          IndexExprScope outerScope(ck);
          DimsExpr loopIndices = DimListIE(indices);
          // Join indices of the first value of the tile.
          DimsExpr joinIndices(
              loopIndices.begin(), loopIndices.begin() + R - 2);
          joinIndices.emplace_back(loopIndices[R - 1]);
          joinIndices.emplace_back(loopIndices[R - 2] * LitIE(tile));
          readUSS.beforeStickLoop(create.krnl, joinIndices);
          DimsExpr outputAF = collapseReshapeRun(joinDims, &joinIndices, F, C);
          outputUSS.beforeStickLoop(create.krnl, outputAF);
          IndexExpr lit0 = LitIE(0);
          for (int64_t u = 0; u < U; ++u) {
            readUSS.beforeCompute(create.krnl, lit0, u);
            Value a0[2], a1[2], b0[2], b1[2];
            readUSS.list[0].get4xF32Vals(a0[0], a0[1]);
            readUSS.list[1].get4xF32Vals(a1[0], a1[1]);
            readUSS.list[2].get4xF32Vals(b0[0], b0[1]);
            readUSS.list[3].get4xF32Vals(b1[0], b1[1]);
            Value res[2];
            for (int64_t h = 0; h < 2; ++h) {
              Value a = create.math.mul(a0[h], a1[h]);
              Value b = create.math.mul(b0[h], b1[h]);
              res[h] =
                  fusion.isSub ? create.math.sub(a, b) : create.math.add(a, b);
              if (hasMulScalar)
                res[h] = create.math.mul(res[h], scalarConst);
            }
            outputUSS.set4xF32Vals(res[0], res[1]);
            outputUSS.afterCompute(
                create.krnl, lit0, u, /*tempBufferMemRef=*/nullptr);
          }
        });
    return SmallVector<Value>{allocVal};
  }
};

//===----------------------------------------------------------------------===//
// Populate all the patterns.
//===----------------------------------------------------------------------===//
void populateZHighToZLowConversionPattern(mlir::RewritePatternSet &patterns,
    mlir::TypeConverter &typeConverter, mlir::MLIRContext *ctx, bool enableSIMD,
    bool enableParallel, bool enableCollapse, bool disableSaturation) {
  // Stickify and unstickify operations.
  patterns.insert<ZHighToZLowStickifiedConstantOpLowering>(typeConverter, ctx);
  patterns.insert<ZHighToZLowStickOpLowering>(typeConverter, ctx);
  patterns.insert<ZHighToZLowStickForLSTMOpLowering>(typeConverter, ctx);
  patterns.insert<ZHighToZLowStickForGRUOpLowering>(typeConverter, ctx);
  patterns.insert<ZHighToZLowStickifiedConstantOfShapeOpLowering>(
      typeConverter, ctx);
  patterns.insert<ZHighToZLowUnstickOpLowering>(typeConverter, ctx);
  patterns.insert<ZHighToZLowDataConversionLowering<ZHighDLF16ToF32Op>>(
      typeConverter, ctx, /*fromF32=*/false, enableParallel);
  patterns.insert<ZHighToZLowDataConversionLowering<ZHighF32ToDLF16Op>>(
      typeConverter, ctx, /*fromF32=*/true, enableParallel);
  // Binary operations
  patterns.insert<ZHighToZLowBinaryOpLowering<ZHighAddOp>>(typeConverter, ctx);
  patterns.insert<ZHighToZLowBinaryOpLowering<ZHighSubOp>>(typeConverter, ctx);
  patterns.insert<ZHighToZLowBinaryOpLowering<ZHighMulOp>>(typeConverter, ctx);
  patterns.insert<ZHighToZLowBinaryOpLowering<ZHighDivOp>>(typeConverter, ctx);
  patterns.insert<ZHighToZLowBinaryOpLowering<ZHighMinOp>>(typeConverter, ctx);
  patterns.insert<ZHighToZLowBinaryOpLowering<ZHighMaxOp>>(typeConverter, ctx);
  // Activations
  patterns.insert<ZHighToZLowUnaryOpLowering<ZHighLogOp>>(typeConverter, ctx);
  patterns.insert<ZHighToZLowUnaryOpLowering<ZHighExpOp>>(typeConverter, ctx);
  patterns.insert<ZHighToZLowUnaryOpLowering<ZHighInvSqrtOp>>(
      typeConverter, ctx);
  patterns.insert<ZHighToZLowUnaryOpLowering<ZHighReluOp>>(typeConverter, ctx);
  patterns.insert<ZHighToZLowUnaryOpLowering<ZHighGeluOp>>(typeConverter, ctx);
  patterns.insert<ZHighToZLowUnaryOpLowering<ZHighSqrtOp>>(typeConverter, ctx);
  patterns.insert<ZHighToZLowUnaryOpLowering<ZHighTanhOp>>(typeConverter, ctx);
  patterns.insert<ZHighToZLowUnaryOpLowering<ZHighSigmoidOp>>(
      typeConverter, ctx);
  // Reshape operations.
  patterns.insert<ZHighToZLowReshapeOpLowering>(typeConverter, ctx);
  // Neural network operations.
  patterns.insert<ZHighToZLowReduceOpLowering<ZHighReduceMaxOp>>(
      typeConverter, ctx);
  patterns.insert<ZHighToZLowReduceOpLowering<ZHighReduceMinOp>>(
      typeConverter, ctx);
  patterns.insert<ZHighToZLowSoftmaxOpLowering>(typeConverter, ctx);
  patterns.insert<ZHighToZLowMeanReduce2DOpLowering>(typeConverter, ctx);
  patterns.insert<ZHighToZLowLeakyReluOpLowering>(typeConverter, ctx);
  patterns.insert<ZHighToZLowMatMulOpLowering>(typeConverter, ctx);
  patterns.insert<ZHighToZLowSDPA3DOpLowering>(typeConverter, ctx);
  patterns.insert<ZHighToZLowLSTMOpLowering>(typeConverter, ctx);
  patterns.insert<ZHighToZLowGRUOpLowering>(typeConverter, ctx);
  patterns.insert<ZHighToZLowFixGRUYOpLowering>(typeConverter, ctx);
  patterns.insert<ZHighToZLowFixGRUYhOpLowering>(typeConverter, ctx);
  patterns.insert<ZHighToZLowBatchNormOpLowering>(typeConverter, ctx);
  patterns.insert<ZHighToZLowConv2DOpLowering>(typeConverter, ctx);
  patterns
      .insert<ZHighToZLowPool2DOpLowering<ZHighMaxPool2DOp, ZLowMaxPool2DOp>>(
          typeConverter, ctx);
  patterns
      .insert<ZHighToZLowPool2DOpLowering<ZHighAvgPool2DOp, ZLowAvgPool2DOp>>(
          typeConverter, ctx);
  // Quantized operations.
  patterns.insert<ZHighToZLowQuantizedStickOpLowering>(
      typeConverter, ctx, enableSIMD, enableParallel);
  patterns.insert<ZHighToZLowQuantizedMatMulOpLowering>(typeConverter, ctx);
  // Extended transpose
  patterns.insert<ZHighToZLowExtendedLayoutTransformLowering>(
      typeConverter, ctx, enableParallel, enableCollapse, disableSaturation);
  // FusedOp: one pattern per zhigh.* kind.  The benefit-0 FusedOpInlineFallback
  // catch-all for unregistered kinds is in populateONNXToKrnlConversionPattern.
  patterns.insert<ZHighToZLowFusedExtLayoutTransformLowering>(
      typeConverter, ctx, enableParallel, enableCollapse, disableSaturation);
  patterns.insert<ZHighToZLowFusedExpandMulStickLowering>(
      typeConverter, ctx, enableParallel, enableCollapse, disableSaturation);
  patterns.insert<ZHighToZLowFusedConcatExpandStickLowering>(
      typeConverter, ctx, enableParallel, enableCollapse, disableSaturation);
  patterns.insert<ZHighToZLowFusedUnstickSplitHeadsLowering>(
      typeConverter, ctx, enableParallel, enableCollapse, disableSaturation);
  patterns.insert<ZHighToZLowFusedMulAddStickLowering>(
      typeConverter, ctx, enableParallel, enableCollapse, disableSaturation);
}

} // namespace zhigh
} // namespace onnx_mlir
