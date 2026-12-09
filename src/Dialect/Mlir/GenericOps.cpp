/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===------------- GenericOps.cpp - Generic ops of a kernel --------------===//
//
// Copyright 2023-2026 The IBM Research Authors.
//
// =============================================================================

#include "src/Dialect/Mlir/GenericOps.hpp"

#include <algorithm>

namespace onnx_mlir {

GenOpMix computeGenOpMixUnion(const GenOpMix &mix1, const GenOpMix &mix2) {
  GenOpMix u;
  // Pick ops from the first mix.
  for (auto pair : mix1) {
    GenericOps genOp = pair.first;
    int64_t num = pair.second;
    u[genOp] = num;
  }
  // Merge entries from the second mix.
  for (auto pair : mix2) {
    GenericOps genOp = pair.first;
    int64_t num = pair.second;
    if (u.find(genOp) != u.end()) {
      // Merge the 2 operation counts/metrics.
      if (genOp == GenericOps::EstimatedVectorRegisterPressure) {
        // For register pressure, pick the max of both.
        u[genOp] = std::max(u[genOp], num);
      } else {
        // For operation count, use the sum of both
        u[genOp] += num;
      }
    } else {
      // First time we have this.
      u[genOp] = num;
    }
  }
  return u;
}

} // namespace onnx_mlir
