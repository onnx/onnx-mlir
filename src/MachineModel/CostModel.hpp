/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===-------------- CostModel.hpp - Op prices of the target ---------------===//
//
// Copyright 2026 The IBM Research Authors.
//
// =============================================================================
//
// The cost part of the machine model (MachineModel.hpp): what one instruction
// of each generic op costs on the target, in work units. Reached through
// MachineModel::cost().
//
// A base class with one subclass per measured target: a subclass gives the
// price of one instruction of each op (getWorkPerInstruction, a table of
// measurements); the base adds the prices up over a mix of ops, as scalar code
// or over a SIMD span (getScalarWork, getSimdWork), the same way for every
// target. Targets that are not measured use DefaultCostModel.
//
//===----------------------------------------------------------------------===//
// Work units.
//
// Work is counted in work units: one unit is one simple instruction on the
// target being compiled for, scalar or SIMD alike, as both take about the same
// time (z17: ~0.1 ns, about two per cycle; Apple M4: ~0.07 ns). Every cost in
// the machine model is in the units of the target's cost model, the fork cost
// of its parallel model included: how many simple instructions one region
// entry costs there.
//
// A call site never states a cost. It states what one iteration of its body
// does (KrnlParallelCost::bodyCost, built as a WorkMix in
// KrnlParallelPlan.hpp): how many of each generic op (GenericOps), loads and
// stores (MemGop) and runtime calls (CallGop) included, as scalar code or over
// a SIMD span of a given type and length. The target's cost model prices each
// op (getScalarWork, getSimdWork), and the prices add up:
//
//   work = sum over ops of instructions x price per instruction
//          (CostModel::getWorkPerInstruction: 1 for a simple op, more for a
//          load or store, a divide, an erf, a call; a vector load or store
//          costs more than a scalar one).
//
// A plain sum, with no account of instruction-level parallelism or of loads
// overlapping with the ops: the model only has to place a region on the right
// side of the fork-cost threshold, where a factor of two in the estimate costs
// little, and caches move memory costs by more than that anyway. One digit of
// precision is enough.
//
//===----------------------------------------------------------------------===//

#ifndef ONNX_MLIR_COST_MODEL_H
#define ONNX_MLIR_COST_MODEL_H

#include "mlir/IR/Types.h"
#include "llvm/Support/MathExtras.h"

#include "src/MachineModel/GenericOps.hpp"

#include <cassert>
#include <cstdint>
#include <limits>

namespace onnx_mlir {

class VectorModel;

// Arithmetic on work and trip counts, here and in KrnlParallelPlan.hpp.
// Products of large literal counts can overflow; saturate instead (a saturated
// value is above any threshold and drives a quotient to 0).
inline int64_t saturatingMul(int64_t a, int64_t b) {
  assert(a >= 0 && b >= 0 && "expected non-negative counts");
  int64_t r;
  if (llvm::MulOverflow(a, b, r))
    return std::numeric_limits<int64_t>::max();
  return r;
}

// Sums of large literal counts can overflow too; saturate the same way.
inline int64_t saturatingAdd(int64_t a, int64_t b) {
  assert(a >= 0 && b >= 0 && "expected non-negative counts");
  int64_t r;
  if (llvm::AddOverflow(a, b, r))
    return std::numeric_limits<int64_t>::max();
  return r;
}

class CostModel {
public:
  virtual ~CostModel() = default;

  // Work of one instruction of `gop`, in work units: 1 for a simple op, more
  // for a load or store, a divide, an erf or a call; 0 for a metric. isVector:
  // a SIMD instruction (one whose vector length for its type is above 1),
  // priced as its scalar counterpart except where the target says otherwise
  // (a vector load or store). A simple instruction (ArithmeticGop, scalar or
  // SIMD) is the work unit, so it costs exactly 1 on every target, by
  // definition.
  virtual int64_t getWorkPerInstruction(
      GenericOps gop, bool isVector = false) const = 0;

  // Work of `count` runs of `mix` as scalar code: one instruction per op per
  // run, each at its scalar price. Metrics in `mix` are skipped. Saturates
  // instead of overflowing.
  int64_t getScalarWork(const GenOpMix &mix, int64_t count = 1) const;

  // Work of `mix` applied to each of `len` elements of `type` in SIMD code:
  // each op issues ceil(len / VL) instructions at its vector price, VL being
  // its vector length for that type in `simd` (len instructions at its scalar
  // price if `simd` does not vectorize it). `type` may be a memref, tensor or
  // vector type, standing for its element type. `simd` is the vector model of
  // the same target, given explicitly: a part never reads the global model.
  int64_t getSimdWork(const GenOpMix &mix, mlir::Type type, int64_t len,
      const VectorModel &simd) const;

protected:
  CostModel() = default;
};

// Measured on z17; used by every IBM Z target.
class Z17CostModel final : public CostModel {
public:
  int64_t getWorkPerInstruction(
      GenericOps gop, bool isVector = false) const override;
};

// Measured on Apple silicon (M4 Max).
class AppleMCostModel final : public CostModel {
public:
  int64_t getWorkPerInstruction(
      GenericOps gop, bool isVector = false) const override;
};

// The prices of every target that is not measured (x86, arm64 other than
// Apple silicon, and no -march): Apple silicon's, the measured CPU closest to
// them. The parallel models of these targets state forkCost in its unit.
using DefaultCostModel = AppleMCostModel;

} // namespace onnx_mlir
#endif
