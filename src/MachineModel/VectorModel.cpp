/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===-------- VectorModel.cpp - What SIMD ops the target supports ---------===//
//
// Copyright 2023-2026 The IBM Research Authors.
//
// =============================================================================

#include "src/MachineModel/VectorModel.hpp"

#include "mlir/IR/BuiltinTypes.h"

#include <algorithm>

using namespace mlir;

namespace onnx_mlir {

// =============================================================================
// Methods shared among all VectorModel subclasses

int64_t VectorModel::getArchVL(Type elementType) const {
  if (!isSupported())
    return UNSUPPORTED;
  int64_t simdBitSize = getArchVectorBitWidth();
  int64_t typeBitSize = elementType.getIntOrFloatBitWidth();
  assert(simdBitSize >= typeBitSize && simdBitSize % typeBitSize == 0 &&
         "bad machine vector length");
  return (simdBitSize / typeBitSize);
}

double VectorModel::getAvgArchVL(GenOpMix &genOps, Type elementType,
    int64_t &vectorizedOpNum, int64_t &scalarOpNum,
    int64_t &maxVectorRegisterPressure) const {
  int64_t size = genOps.size();
  vectorizedOpNum = maxVectorRegisterPressure = 0;
  if (!isSupported()) {
    scalarOpNum = size;
    return 1;
  }
  int64_t totProcessedValues = 0.0;
  scalarOpNum = 0;
  bool hasRegisterPressure = false;

  // Determine which operations support SIMD and accumulate their vector
  // lengths.
  for (auto pair : genOps) {
    GenericOps genOp = pair.first;
    int64_t num = pair.second;
    // Handle other metrics first.
    if (genOp == GenericOps::EstimatedVectorRegisterPressure) {
      maxVectorRegisterPressure = std::max(maxVectorRegisterPressure, num);
      hasRegisterPressure = true;
      continue;
    }
    assert(genOp < GenericOps::LastGop && "no metrics here, only genOps");
    int64_t vl = getArchVL(genOp, elementType);
    // Accumulate weighted scalar/vectorized num and vl length.
    if (vl > 1)
      vectorizedOpNum += num;
    else
      scalarOpNum += num;
    // An op that does not vectorize still yields one value.
    int64_t processedValues = std::max(static_cast<int64_t>(1), vl);
    totProcessedValues += processedValues * num;
  }

  // Compute final values
  int64_t totNum = vectorizedOpNum + scalarOpNum;
  if (!hasRegisterPressure) {
    // Estimate default register pressure as one per 2 vector operation.
    maxVectorRegisterPressure =
        std::max(vectorizedOpNum / 2, static_cast<int64_t>(1));
  }
  return totNum != 0 ? (1.0 * totProcessedValues) / (1.0 * totNum) : 1.0;
}

int64_t VectorModel::getMaxUnrollVL(int64_t vectorRegisterPressure) const {
  int64_t vrNum = getArchVectorRegisterNum();
  if (vectorRegisterPressure >= vrNum)
    return 1;
  if (vectorRegisterPressure * 2 >= vrNum)
    return 2;
  if (vectorRegisterPressure * 4 >= vrNum)
    return 4;
  return 8;
}

// =============================================================================
// IBM Z servers
// =============================================================================

bool ZArch14VectorModel::requireCustomASM(
    GenericOps genOp, Type elementType) const {
  assert(genOp < GenericOps::LastGop && "no metrics here, only genOps");
  bool isFloat = mlir::isa<FloatType>(elementType);
  if (isFloat) {
    switch (genOp) {
    case GenericOps::roundEvenGop:
      return true;
    default:
      return false;
    }
  }
  // Integer
  return false;
}

int64_t ZArch14VectorModel::getArchVL(
    GenericOps genOp, Type elementType) const {
  assert(genOp < GenericOps::LastGop && "no metrics here, only genOps");
  int64_t bitWidth = elementType.getIntOrFloatBitWidth();
  int64_t archVL = VectorModel::getArchVL(elementType);
  bool isFloat = mlir::isa<FloatType>(elementType);
  // Support shared between int and float.
  switch (genOp) {
  case GenericOps::ScalarOnlyGop:
    return 1;               // Must be scalar.
  case GenericOps::CallGop: /* One call per vector, if issued per vector. */
  case GenericOps::MemGop:  /* Full-width loads and stores. */
  case GenericOps::SelectGop:
  case GenericOps::ShuffleGop:
    return archVL; // 1 - 16 byte operations.
  default:
    // Continue with typed tests.
    break;
  }

  // Support for float.
  if (isFloat) {
    // Supports only 32 and 64 bit Floats; There is support for extended too
    // but ignore this for now.
    if (!(bitWidth == 32 || bitWidth == 64 ||
            (bitWidth == 16 && genOp == GenericOps::ConversionGop)))
      return UNSUPPORTED;
    // Now we have a supported length, test for specific operations.
    switch (genOp) {
    case GenericOps::AbsGop:        /* Supported via compare and select */
    case GenericOps::ArithmeticGop: /* Add/sub,... */
    case GenericOps::CeilGop:       /* Use load integer & rounding modes*/
    case GenericOps::CompareGop:
    case GenericOps::ConversionGop:
    case GenericOps::CopySignGop:
    case GenericOps::DivGop:
    case GenericOps::ErfGop:
    case GenericOps::FloorGop: /* Use load integer & rounding modes*/
    case GenericOps::FmaGop:
    case GenericOps::MinMaxGop:
    case GenericOps::MulGop:
    case GenericOps::roundEvenGop:
    case GenericOps::SqrtGop:
      return archVL;
    default:
      // Unsupported float op.
      return UNSUPPORTED;
    }
  }
  // Support for integer.
  // Bit width operations not supported for SIMD.
  if (bitWidth == 1)
    return UNSUPPORTED;

  switch (genOp) {
    // 1 - 16 byte operations.
  case GenericOps::ArithmeticGop: /* Add/sub,... */
  case GenericOps::ConversionGop:
  case GenericOps::LogicalGop:
    return archVL;

    // 1 - 8 byte operations.
  case GenericOps::AbsGop: /* supported via compare and select */
  case GenericOps::CompareGop:
  case GenericOps::FmaGop:
  case GenericOps::MinMaxGop:
  case GenericOps::MulGop:
  case GenericOps::ShiftGop:
  case GenericOps::SumAcrossGop:
    return bitWidth <= 64 ? archVL : UNSUPPORTED;
  default:
    // Unsupported integer op.
    return UNSUPPORTED;
  }
  llvm_unreachable("should have handled all cases above");
}

// =============================================================================
// INTEL SSE x86 SSE 4.1 & 4.2 with width = 128; AVX2 with width = 256.
// This may be an approximation of the actual capabilities.
// =============================================================================

bool SSE42x86VectorModel::requireCustomASM(
    GenericOps genOp, Type elementType) const {
  assert(genOp < GenericOps::LastGop && "no metrics here, only genOps");
  return false;
}

int64_t SSE42x86VectorModel::getArchVL(
    GenericOps genOp, Type elementType) const {
  assert(genOp < GenericOps::LastGop && "no metrics here, only genOps");
  int64_t bitWidth = elementType.getIntOrFloatBitWidth();
  int64_t archVL = VectorModel::getArchVL(elementType);
  bool isFloat = mlir::isa<FloatType>(elementType);

  // Support shared between int and float.
  switch (genOp) {
  case GenericOps::ScalarOnlyGop:
    return 1;               // Must be scalar.
  case GenericOps::CallGop: /* One call per vector, if issued per vector. */
  case GenericOps::MemGop:  /* Full-width loads and stores. */
  case GenericOps::SelectGop:
  case GenericOps::ShuffleGop:
    return archVL; //// 1 - 16 byte operations.
  default:
    // Continue with typed tests.
    break;
  }

  // Support for float.
  if (isFloat) {
    // Supports only 32 and 64 bit Floats; There is support for extended too
    // but ignore this for now.
    if (!(bitWidth == 32 || bitWidth == 64 ||
            (bitWidth == 16 && genOp == GenericOps::ConversionGop)))
      return UNSUPPORTED;
    // Now we have a supported length, test for specific operations.
    switch (genOp) {
    case GenericOps::AbsGop:
    case GenericOps::ArithmeticGop: /* Add/sub,... */
    case GenericOps::CeilGop:
    case GenericOps::CompareGop:
    case GenericOps::ConversionGop:
    case GenericOps::CopySignGop:
    case GenericOps::DivGop:
    case GenericOps::FloorGop:
    case GenericOps::FmaGop:
    case GenericOps::MinMaxGop:
    case GenericOps::MulGop:
    case GenericOps::roundEvenGop:
    case GenericOps::SqrtGop:
    case GenericOps::SumAcrossGop:
      return archVL;
    default:
      // Unsupported float op.
      return UNSUPPORTED;
    }
  }
  // Support for integer.
  // Bit width operations not supported for SIMD.
  if (bitWidth == 1)
    return UNSUPPORTED;

  switch (genOp) {
    // 1 - 16 byte operations.
  case GenericOps::ArithmeticGop: /* Add/sub,... */
  case GenericOps::ConversionGop:
  case GenericOps::LogicalGop:
  case GenericOps::MinMaxGop:
  case GenericOps::CompareGop:
  case GenericOps::AbsGop:
    return archVL;

    // 1 - 8 byte operations.
  case GenericOps::ShiftGop:
    return bitWidth <= 64 ? archVL : UNSUPPORTED;

    // 1 - 4 byte operations.
  case GenericOps::FmaGop:
    return bitWidth <= 32 ? archVL : UNSUPPORTED;

    // 4 - 16 byte operations.
  case GenericOps::MulGop:
    return bitWidth >= 32 && bitWidth <= 128 ? archVL : UNSUPPORTED;

    // 4 - 8 byte operations.
  case GenericOps::SumAcrossGop:
    return bitWidth >= 32 && bitWidth <= 64 ? archVL : UNSUPPORTED;

  default:
    // Unsupported integer op.
    return UNSUPPORTED;
  }
  llvm_unreachable("should have handled all cases above");
}

// =============================================================================
// Arm with Neon.
// This may be an approximation of the actual capabilities.
// =============================================================================

bool NeonVectorModel::requireCustomASM(
    GenericOps genOp, Type elementType) const {
  assert(genOp < GenericOps::LastGop && "no metrics here, only genOps");
  return false;
}

int64_t NeonVectorModel::getArchVL(GenericOps genOp, Type elementType) const {
  assert(genOp < GenericOps::LastGop && "no metrics here, only genOps");
  int64_t bitWidth = elementType.getIntOrFloatBitWidth();
  int64_t archVL = VectorModel::getArchVL(elementType);
  bool isFloat = mlir::isa<FloatType>(elementType);

  // Support shared between int and float.
  switch (genOp) {
  case GenericOps::ScalarOnlyGop:
    return 1;               // Must be scalar.
  case GenericOps::CallGop: /* One call per vector, if issued per vector. */
  case GenericOps::MemGop:  /* Full-width loads and stores. */
  case GenericOps::SelectGop:
  case GenericOps::ShuffleGop:
    return archVL; // 1 - 16 byte operations.
  default:
    // Continue with typed tests.
    break;
  }

  // Support for float.
  if (isFloat) {
    // Supports only 32 and 64 bit Floats;
    if (!(bitWidth == 32 || bitWidth == 64 ||
            (bitWidth == 16 && genOp == GenericOps::ConversionGop)))
      return UNSUPPORTED;
    // Now we have a supported length, test for specific operations.
    switch (genOp) {
    case GenericOps::AbsGop:
    case GenericOps::ArithmeticGop: /* Add/sub,... */
    case GenericOps::CeilGop:
    case GenericOps::CompareGop:
    case GenericOps::ConversionGop:
    case GenericOps::CopySignGop:
    case GenericOps::DivGop:
    case GenericOps::FloorGop:
    case GenericOps::FmaGop:
    case GenericOps::MinMaxGop:
    case GenericOps::MulGop:
    case GenericOps::roundEvenGop:
    case GenericOps::SqrtGop:
    case GenericOps::SumAcrossGop:
      return archVL;
    default:
      // Unsupported float op.
      return UNSUPPORTED;
    }
  }
  // Support for integer
  // Bit width operations not supported for SIMD.
  if (bitWidth == 1)
    return UNSUPPORTED;

  switch (genOp) {
    // 1 - 16 byte operations.
  case GenericOps::ArithmeticGop: /* Add/sub,... */
  case GenericOps::ConversionGop:
  case GenericOps::LogicalGop:
  case GenericOps::MinMaxGop:
  case GenericOps::CompareGop:
  case GenericOps::AbsGop:
    return archVL;

    // 1 - 8 byte operations.
  case GenericOps::ShiftGop:
    return bitWidth <= 64 ? archVL : UNSUPPORTED;

    // 1 - 4 byte operations.
  case GenericOps::FmaGop:
    return bitWidth <= 32 ? archVL : UNSUPPORTED;

    // 4 - 16 byte operations.
  case GenericOps::MulGop:
    return bitWidth >= 32 && bitWidth <= 128 ? archVL : UNSUPPORTED;

    // 4 - 8 byte operations.
  case GenericOps::SumAcrossGop:
    return bitWidth >= 32 && bitWidth <= 64 ? archVL : UNSUPPORTED;

  default:
    // Unsupported integer op.
    return UNSUPPORTED;
  }
  llvm_unreachable("should have handled all cases above");
}

// =============================================================================
// Support for Generic Operation Mix

} // namespace onnx_mlir
