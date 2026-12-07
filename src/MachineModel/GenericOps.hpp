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
// Generic ops to determine if operations are supported for lowering to vector
// SIMD operations. An additional operation's element type will be provided to
// further refine whether an operation can be effectively vectorized on the
// given target hardware. This list roughly corresponds to the operations
// supported by MathDialectBuilder, with some combining of similar operations
// (e.g. all the compares).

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

  // Metric that provides an estimate of the maximum number of vector registers
  // used in a kernel. If none is provided, we estimate the pressure based on
  // the number of operations.
  EstimatedVectorRegisterPressure,
};

// Describe the mix of Generic operations in a given kernel. Each generic
// operation is associated with a number, which indicates the number of
// occurrence of that generic op in the given kernel.
using GenOpMix = llvm::SmallDenseMap<GenericOps, int64_t, 8>;

GenOpMix computeGenOpMixUnion(const GenOpMix &mix1, const GenOpMix &mix2);

} // namespace onnx_mlir
#endif
