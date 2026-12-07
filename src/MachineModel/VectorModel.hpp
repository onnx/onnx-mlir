/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===-------- VectorModel.hpp - What SIMD ops the target supports ---------===//
//
// Copyright 2023-2024 The IBM Research Authors.
//
// =============================================================================
//
// The vector part of the machine model (MachineModel.hpp): which generic op
// vectorizes on the target, and at what vector length. Does not need to be
// exact (the LLVM backend can lower any vector code), but a rough idea of what
// the target hardware eventually supports helps direct high level
// optimizations. Reached through MachineModel::simd().
//
//===----------------------------------------------------------------------===//

#ifndef ONNX_MLIR_VECTOR_MODEL_H
#define ONNX_MLIR_VECTOR_MODEL_H

#include "mlir/IR/Types.h"
#include "llvm/ADT/SmallVector.h"

#include "src/MachineModel/GenericOps.hpp"

#include <string>

namespace onnx_mlir {

//===----------------------------------------------------------------------===//
// Generic vector model, refined for each supported machine type.

class VectorModel {
public:
  virtual ~VectorModel() = default;

  virtual std::string getArchName() const = 0;

  // Determine if the machine has simd.
  bool isSupported() const { return getArchVectorRegisterNum() > 0; }

  // Determine if custom asm is needed (aka operation not supported by llvm).
  virtual bool requireCustomASM(
      GenericOps gop, mlir::Type elementType) const = 0;

  // When querying Vector length for machines with unsupported simd, UNSUPPORTED
  // (aka 0) is returned.
  static const int64_t UNSUPPORTED = 1;

  // Number of vector registers available.
  virtual int64_t getArchVectorRegisterNum() const = 0;

  // Return the bit width of the SIMD unit regardless of the type/operation.
  // This is an upper bound and does not guarantee that an actual operation can
  // provide this VL. A value of zero means no SIMD available.
  virtual int64_t getArchVectorBitWidth() const = 0;

  // Return the number of elements that can be processed in SIMD fashion
  // regardless of the operation. This is an upper bound and does not guarantee
  // that an actual operation can provide this VL. A value of zero means no SIMD
  // available.
  virtual int64_t getArchVL(mlir::Type elementType) const;

  // Return the number of elements that can be processed in SIMD fashion if
  // support exists. A value of zero means no SIMD available.
  virtual int64_t getArchVL(GenericOps gop, mlir::Type elementType) const = 0;

  // Analyze the benefits of using SIMD on a list of generic ops in an algorithm
  // where each op on the list occurs a given number of times. The function
  // returns the weighted average vector length among the operations listed in
  // the GenOps list, where each entry is a pair of generic operation and the
  // number of times that generic operation was found. Note that scalar
  // operation have a vector length of one in the weighted average as they still
  // contribute one result.
  // Max vector register pressure is also reported, either from an explicit
  // mention in the genOps, or estimated as one vector register per vector
  // operation.
  double getAvgArchVL(GenOpMix &genOps, mlir::Type elementType,
      int64_t &vectorizedOpNum, int64_t &scalarOpNum,
      int64_t &maxVectorRegisterPressure) const;

protected:
  VectorModel() = default;
};

// No support for SIMD.
class NoVectorModel final : public VectorModel {
public:
  std::string getArchName() const override { return "no_vector"; }
  bool requireCustomASM(GenericOps gop, mlir::Type elementType) const override {
    return false;
  }
  int64_t getArchVectorRegisterNum() const override { return 0; }
  int64_t getArchVectorBitWidth() const override { return 0; }
  int64_t getArchVL(mlir::Type elementType) const override {
    return UNSUPPORTED;
  }
  int64_t getArchVL(GenericOps gop, mlir::Type elementType) const override {
    return UNSUPPORTED;
  }
};

// Support for IBM Z servers.

class ZArch14VectorModel : public VectorModel {
public:
  using VectorModel::getArchVL;
  std::string getArchName() const override { return "z16/arch14 equivalent"; }
  bool requireCustomASM(GenericOps gop, mlir::Type elementType) const override;
  int64_t getArchVectorRegisterNum() const override { return 32; }
  int64_t getArchVectorBitWidth() const override { return 128; }
  int64_t getArchVL(GenericOps gop, mlir::Type elementType) const override;
};

// TODO: create models for arch12, arch13, arch15.
using ZArch12VectorModel = ZArch14VectorModel;
using ZArch13VectorModel = ZArch14VectorModel;
using ZArch15VectorModel = ZArch14VectorModel;

// Support for x86 processors (SSE 4.2 and AVX2)
class SSE42x86VectorModel : public VectorModel {
public:
  using VectorModel::getArchVL;
  std::string getArchName() const override { return "x86-sse4.2"; }
  bool requireCustomASM(GenericOps gop, mlir::Type elementType) const override;
  int64_t getArchVectorRegisterNum() const override { return 16; }
  int64_t getArchVectorBitWidth() const override { return 128; }
  int64_t getArchVL(GenericOps gop, mlir::Type elementType) const override;
};

class AVX2x86VectorModel final : public SSE42x86VectorModel {
public:
  std::string getArchName() const override { return "x86-avx2"; }
  int64_t getArchVectorBitWidth() const override { return 256; }
};

// Support for Arm 64

class NeonVectorModel final : public VectorModel {
public:
  using VectorModel::getArchVL;
  std::string getArchName() const override { return "arm64-neon"; }
  bool requireCustomASM(GenericOps gop, mlir::Type elementType) const override;
  int64_t getArchVectorRegisterNum() const override { return 32; }
  int64_t getArchVectorBitWidth() const override { return 128; }
  int64_t getArchVL(GenericOps gop, mlir::Type elementType) const override;
};

} // namespace onnx_mlir
#endif
