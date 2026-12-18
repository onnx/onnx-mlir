/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===-------------- CostModel.cpp - Op prices of the target ---------------===//
//
// Copyright 2026 The IBM Research Authors.
//
// =============================================================================

#include "src/MachineModel/CostModel.hpp"
#include "src/MachineModel/VectorModel.hpp"

#include "mlir/IR/TypeUtilities.h"

#include <algorithm>

namespace onnx_mlir {

namespace {

// The work of one instruction of each generic op, in work units, a SIMD
// instruction priced as its scalar counterpart except for loads and stores,
// which move more bytes (CostModel::getSimdWork counts how many instructions
// a span takes: one per vector, or one per element for an op the target does
// not vectorize). One digit of precision is enough.
//
// z17, from measurements per value (2026-11-23, sequential, f32, at ~0.1 ns per
// work unit): Erf ~2.8 ns per value, SIMD on z, so ~110 per 4-wide
// instruction; Pow ~12 ns and Sin ~10 ns per value, scalar library calls on
// z. A load or store (MemGop) costs more as a vector instruction, which moves
// four times the bytes: onnx-mlir's SIMD Abs measured ~2.1 units per value
// (2026-12-03, f32, a load, the op and a store per vector of 4), ReduceSum
// ~1.1 (a load per vector) and the stick conversions ~1.7, so ~3 per vector
// load or store; a scalar one is kept at 2 (scalar copies measured faster than
// any per-load price explains, which points at LLVM vectorizing them). A
// memcpy call's own cost (CallGop): ~1.1 ns measured, 12 units. An integer
// divide: a dynamic index recovery (divide, multiply, subtract) measured ~33
// units. Square root, exp and log are estimates. Every enumerator is listed,
// with no default, so a new GenericOps value must be priced here.
constexpr int64_t z17WorkPerInstruction(GenericOps gop, bool isVector) {
  switch (gop) {
  case GenericOps::ErfGop:
  case GenericOps::PowGop:
  case GenericOps::TrigArcGop:
  case GenericOps::TrigGop:
  case GenericOps::TrigHyperbolicGop:
    return 100;
  case GenericOps::CeilDivGop:
  case GenericOps::FloorDivGop:
  case GenericOps::RemGop:
    return 30; // An integer divide, never vectorized on z.
  case GenericOps::DivGop:
  case GenericOps::ExpGop:
  case GenericOps::LogGop:
  case GenericOps::SqrtGop:
    return 20;
  case GenericOps::CallGop:
    return 12; // The call and its argument setup.
  case GenericOps::MinMaxAcrossGop:
  case GenericOps::SumAcrossGop:
    return 4; // A few shuffle and op steps across the vector.
  case GenericOps::MemGop:
    return isVector ? 3 : 2; // A load or a store.
  case GenericOps::AbsGop:
  case GenericOps::ArithmeticGop:
  case GenericOps::CeilGop:
  case GenericOps::CompareGop:
  case GenericOps::ConversionGop:
  case GenericOps::CopySignGop:
  case GenericOps::FloorGop:
  case GenericOps::FmaGop:
  case GenericOps::LogicalGop:
  case GenericOps::MinMaxGop:
  case GenericOps::MulGop:
  case GenericOps::roundEvenGop:
  case GenericOps::ScalarOnlyGop:
  case GenericOps::SelectGop:
  case GenericOps::ShiftGop:
  case GenericOps::ShuffleGop:
    return 1;
  case GenericOps::LastGop:
  case GenericOps::EstimatedVectorRegisterPressure:
    return 0; // Metrics, not operations.
  }
  return 0; // Unreachable: every enumerator is listed above.
}

// Apple silicon, from measurements on an M4 Max (2026-12-07, sequential, f32,
// one op per value over 64k values, on one performance core; with the
// benchmark that became utils/MachineMicroBench, whose cost.py prints a price
// function like this one). A simple SIMD instruction measured 0.0685 and 0.0786
// ns on two days; prices use 0.07 ns per work unit. On Neon, only Div and Sqrt
// of these vectorize (NeonVectorModel), so the other expensive ops are priced
// per scalar value: the time per value, less a scalar load and store.
//
// Measured: Erf ~9 units per value, Exp ~20, Log ~25, Pow ~30, Atan ~47, Sin
// ~60, Tanh ~70. SIMD Abs takes 4.6 units per vector of 4 (a load, the op and
// a store), so ~2 per vector load or store; streaming y = x + 1 gives 1.1 to
// 1.4. SIMD Div and Sqrt add only ~1 to 2 to their loads and stores; priced 3.
// A memcpy call's own cost: 4 to 5 units. A dynamic index recovery (divide,
// multiply, subtract) measured 3.1 to 3.7 units, so the integer divide is ~2.
// Across-vector reductions are estimates, as on z17. Every enumerator is
// listed, with no default, so a new GenericOps value must be priced here.
constexpr int64_t appleMWorkPerInstruction(GenericOps gop, bool isVector) {
  switch (gop) {
  case GenericOps::TrigHyperbolicGop:
    return 70;
  case GenericOps::TrigGop:
    return 60;
  case GenericOps::TrigArcGop:
    return 50;
  case GenericOps::PowGop:
    return 30;
  case GenericOps::ExpGop:
  case GenericOps::LogGop:
    return 20;
  case GenericOps::ErfGop:
    return 8;
  case GenericOps::CallGop:
    return 5; // The call and its argument setup.
  case GenericOps::MinMaxAcrossGop:
  case GenericOps::SumAcrossGop:
    return 4; // A few shuffle and op steps across the vector.
  case GenericOps::DivGop:
  case GenericOps::SqrtGop:
    return 3;
  case GenericOps::CeilDivGop:
  case GenericOps::FloorDivGop:
  case GenericOps::RemGop:
    return 2; // An integer divide.
  case GenericOps::MemGop:
    return isVector ? 2 : 1; // A load or a store.
  case GenericOps::AbsGop:
  case GenericOps::ArithmeticGop:
  case GenericOps::CeilGop:
  case GenericOps::CompareGop:
  case GenericOps::ConversionGop:
  case GenericOps::CopySignGop:
  case GenericOps::FloorGop:
  case GenericOps::FmaGop:
  case GenericOps::LogicalGop:
  case GenericOps::MinMaxGop:
  case GenericOps::MulGop:
  case GenericOps::roundEvenGop:
  case GenericOps::ScalarOnlyGop:
  case GenericOps::SelectGop:
  case GenericOps::ShiftGop:
  case GenericOps::ShuffleGop:
    return 1;
  case GenericOps::LastGop:
  case GenericOps::EstimatedVectorRegisterPressure:
    return 0; // Metrics, not operations.
  }
  return 0; // Unreachable: every enumerator is listed above.
}

// A simple instruction is the work unit (CostModel::getWorkPerInstruction).
constexpr bool isWorkUnit(int64_t (*price)(GenericOps, bool)) {
  return price(GenericOps::ArithmeticGop, false) == 1 &&
         price(GenericOps::ArithmeticGop, true) == 1;
}
static_assert(
    isWorkUnit(z17WorkPerInstruction) && isWorkUnit(appleMWorkPerInstruction),
    "a simple instruction must cost exactly one work unit");

} // namespace

// =============================================================================
// Shared by all targets: the work of a mix of ops.

int64_t CostModel::getScalarWork(const GenOpMix &mix, int64_t count) const {
  int64_t work = 0;
  for (auto [gop, num] : mix) {
    if (gop >= GenericOps::LastGop)
      continue; // A metric, not an op.
    int64_t instructions = std::max<int64_t>(0, saturatingMul(num, count));
    work = saturatingAdd(
        work, saturatingMul(instructions, getWorkPerInstruction(gop, false)));
  }
  return work;
}

int64_t CostModel::getSimdWork(const GenOpMix &mix, mlir::Type type,
    int64_t len, const VectorModel &simd) const {
  type = mlir::getElementTypeOrSelf(type);
  len = std::max<int64_t>(0, len);
  int64_t work = 0;
  for (auto [gop, num] : mix) {
    if (gop >= GenericOps::LastGop)
      continue; // A metric, not an op.
    int64_t vl = type.isIntOrFloat() ? simd.getArchVL(gop, type) : 1;
    int64_t instructions = vl > 1 ? llvm::divideCeil(len, vl) : len;
    instructions = std::max<int64_t>(0, saturatingMul(num, instructions));
    work = saturatingAdd(
        work, saturatingMul(instructions, getWorkPerInstruction(gop, vl > 1)));
  }
  return work;
}

// =============================================================================
// Per-target prices.

int64_t Z17CostModel::getWorkPerInstruction(
    GenericOps gop, bool isVector) const {
  return z17WorkPerInstruction(gop, isVector);
}

int64_t AppleMCostModel::getWorkPerInstruction(
    GenericOps gop, bool isVector) const {
  return appleMWorkPerInstruction(gop, isVector);
}

} // namespace onnx_mlir
