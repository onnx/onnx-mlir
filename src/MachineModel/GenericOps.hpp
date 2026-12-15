/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===------------- GenericOps.hpp - Generic ops of a kernel --------------===//
//
// Copyright 2023-2026 The IBM Research Authors.
//
// =============================================================================
//
// The generic ops a kernel is made of, and a count of each: the vocabulary
// shared by the parts of the machine model (MachineModel.hpp): the vector
// model (which ops vectorize, at what length) and the cost model (what each op
// costs).
//
//===----------------------------------------------------------------------===//

#ifndef ONNX_MLIR_GENERIC_OPS_H
#define ONNX_MLIR_GENERIC_OPS_H

#include "llvm/ADT/DenseMap.h"

#include <cstdint>

namespace onnx_mlir {

//===----------------------------------------------------------------------===//
// Generic ops: the kinds of instruction a kernel is made of, coarse enough to
// be shared across targets. Each part of the machine model answers per
// generic op: the vector model whether it vectorizes, and at what vector
// length for a given element type (VectorModel::getArchVL); the cost model
// what one instruction of it costs (CostModel::getWorkPerInstruction). The
// list roughly follows the operations of MathDialectBuilder, with similar
// operations combined (e.g. all the compares), plus what a kernel does
// besides computing: loads and stores (MemGop) and runtime calls (CallGop).
// Entries past LastGop are metrics of a kernel, not operations.

enum class GenericOps {
  /////////////////////////////////////
  // Generic ops.
  /////////////////////////////////////

  AbsGop,
  ArithmeticGop, /* Simple compute ops: add/sub/neg + ops of same complexity. */
  CallGop,       /* A runtime call the code makes (memcpy, ...), its setup
                    included; not the work the call does. */
  CeilDivGop,
  CeilGop,
  CompareGop, /* All compare operations, signed/unsigned fixed/float. */
  ConversionGop,
  CopySignGop,
  DivGop,
  ExpGop,
  ErfGop,
  FloorDivGop,
  FloorGop,
  FmaGop,
  LogGop,
  LogicalGop, /* All logical ops: and, or, xor, not, nor, nand,... */
  MemGop,     /* A load or a store instruction. */
  MinMaxGop,
  MinMaxAcrossGop, /* Compute min/max across vector. */
  MulGop,
  PowGop,
  RemGop,
  roundEvenGop,  /* FP to FP round to nearest even ONNX */
  ScalarOnlyGop, /* Any ops that are guaranteed to be scalar on any arch. */
  SelectGop,
  ShiftGop,   /* Shift operations: logical/arithmetic. */
  ShuffleGop, /* All bit/byte moving operations: shuffle, rotate, shift. */
  SqrtGop,
  SumAcrossGop,      /* Sum across vector. */
  TrigArcGop,        /* Arc trigonometry ops: asin, acos, atan. */
  TrigGop,           /* Trigonometry ops: sin, cos, tan. */
  TrigHyperbolicGop, /* Hyperbolic trig. */

  LastGop, /* Marker of the last op. Used to delineate from other metrics. */

  /////////////////////////////////////
  // Metrics others than operations.
  /////////////////////////////////////

  // Estimated maximum number of vector registers live at once in one copy of
  // the kernel's SIMD body (unroll 1). Compared with the target's vector
  // register count to limit unrolling (VectorModel::getMaxUnrollVL). If a
  // kernel does not give it, getAvgArchVL estimates it as one register per two
  // vector ops. Vector registers only: scalar code uses a separate register
  // file, and would get its own metric if one were ever needed.
  EstimatedVectorRegisterPressure,
};

// The mix of generic ops in a kernel: each generic op with the number of times
// it occurs (a metric with its value). Used for the kernel's average vector
// length (VectorModel::getAvgArchVL) and for its work
// (CostModel::getScalarWork, getSimdWork).
using GenOpMix = llvm::SmallDenseMap<GenericOps, int64_t, 8>;

GenOpMix computeGenOpMixUnion(const GenOpMix &mix1, const GenOpMix &mix2);

} // namespace onnx_mlir
#endif
