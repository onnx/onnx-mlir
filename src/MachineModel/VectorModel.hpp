/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===-------- VectorModel.hpp - What SIMD ops the target supports ---------===//
//
// Copyright 2023-2026 The IBM Research Authors.
//
// =============================================================================
//
// The vector part of the machine model (MachineModel.hpp): which generic op
// vectorizes on the target, at what vector length, and how many vector
// registers there are. Does not need to be exact (the LLVM backend can lower
// any vector code), but a rough idea of what the target hardware eventually
// supports helps direct high level optimizations. Reached through
// MachineModel::simd().
//
// A base class with one subclass per SIMD unit: the subclasses implement
// what differs (which ops vectorize, register count and width); the base
// holds what is computed from those for every target (getArchVL of a type,
// getAvgArchVL, getMaxUnrollVL). "Arch" in a name means one hardware vector
// register, as in archVL, as opposed to an unrolled group of them (unrollVL,
// totVL = archVL * unrollVL).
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
// The vector model: a base, refined for each SIMD unit below.

class VectorModel {
public:
  virtual ~VectorModel() = default;

  // Name of the SIMD unit (e.g. "z-vector", "x86-avx2"), for debug output;
  // the target's own name is MachineModel::getName.
  virtual std::string getName() const = 0;

  // Determine if the machine has simd.
  bool isSupported() const { return getArchVectorRegisterNum() > 0; }

  // Determine if custom asm is needed (aka operation not supported by llvm).
  virtual bool requireCustomASM(
      GenericOps gop, mlir::Type elementType) const = 0;

  // The vector length of an op that does not vectorize: 1, as it processes
  // one element.
  static const int64_t UNSUPPORTED = 1;

  // Number of vector registers available.
  virtual int64_t getArchVectorRegisterNum() const = 0;

  // Return the bit width of the SIMD unit regardless of the type/operation.
  // This is an upper bound and does not guarantee that an actual operation can
  // provide this VL. A value of zero means no SIMD available.
  virtual int64_t getArchVectorBitWidth() const = 0;

  // Return the number of elements that can be processed in SIMD fashion
  // regardless of the operation. This is an upper bound and does not guarantee
  // that an actual operation can provide this VL. UNSUPPORTED (1) on a target
  // without SIMD.
  int64_t getArchVL(mlir::Type elementType) const;

  // Return the number of elements of `elementType` one instruction of `gop`
  // processes: above 1 if it vectorizes, UNSUPPORTED (1) if it does not.
  virtual int64_t getArchVL(GenericOps gop, mlir::Type elementType) const = 0;

  // Average vector length of the ops in `genOps`, weighted by their counts; an
  // op that does not vectorize counts with a vector length of 1, as it still
  // yields one result. Also reports how many ops do and do not vectorize, and
  // the max vector register pressure: the mix's
  // EstimatedVectorRegisterPressure if given, else one register per two
  // vector ops.
  double getAvgArchVL(GenOpMix &genOps, mlir::Type elementType,
      int64_t &vectorizedOpNum, int64_t &scalarOpNum,
      int64_t &maxVectorRegisterPressure) const;

  // Largest unrollVL (1, 2, 4 or 8) for which `unrollVL` copies of a body that
  // needs `vectorRegisterPressure` vector registers still fit in the target's
  // vector registers (getArchVectorRegisterNum). 1 when even one copy does not
  // fit, or the target has no SIMD.
  int64_t getMaxUnrollVL(int64_t vectorRegisterPressure) const;

protected:
  VectorModel() = default;
};

// No support for SIMD.
class NoVectorModel final : public VectorModel {
public:
  using VectorModel::getArchVL;
  std::string getName() const override { return "none"; }
  bool requireCustomASM(GenericOps gop, mlir::Type elementType) const override {
    return false;
  }
  int64_t getArchVectorRegisterNum() const override { return 0; }
  int64_t getArchVectorBitWidth() const override { return 0; }
  int64_t getArchVL(GenericOps gop, mlir::Type elementType) const override {
    return UNSUPPORTED;
  }
};

// Support for IBM Z servers: one model for every Z level, as their vector
// facilities are modeled alike.

class ZArch14VectorModel : public VectorModel {
public:
  using VectorModel::getArchVL;
  std::string getName() const override { return "z-vector"; }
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
  std::string getName() const override { return "x86-sse4.2"; }
  bool requireCustomASM(GenericOps gop, mlir::Type elementType) const override;
  int64_t getArchVectorRegisterNum() const override { return 16; }
  int64_t getArchVectorBitWidth() const override { return 128; }
  int64_t getArchVL(GenericOps gop, mlir::Type elementType) const override;
};

class AVX2x86VectorModel final : public SSE42x86VectorModel {
public:
  std::string getName() const override { return "x86-avx2"; }
  int64_t getArchVectorBitWidth() const override { return 256; }
};

// Support for Arm 64

class NeonVectorModel final : public VectorModel {
public:
  using VectorModel::getArchVL;
  std::string getName() const override { return "arm64-neon"; }
  bool requireCustomASM(GenericOps gop, mlir::Type elementType) const override;
  int64_t getArchVectorRegisterNum() const override { return 32; }
  int64_t getArchVectorBitWidth() const override { return 128; }
  int64_t getArchVL(GenericOps gop, mlir::Type elementType) const override;
};

} // namespace onnx_mlir
#endif
