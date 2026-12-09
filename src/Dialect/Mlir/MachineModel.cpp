/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===------------ MachineModel.cpp - Cost model of the target ------------===//
//
// Copyright 2026 The IBM Research Authors.
//
// =============================================================================

#include "src/Dialect/Mlir/MachineModel.hpp"
#include "src/Compiler/CompilerOptions.hpp"
#include "src/Dialect/Mlir/VectorMachineSupport.hpp"

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/ErrorHandling.h"

#define DEBUG_TYPE "dialect_builder"

namespace onnx_mlir {

// =============================================================================
// Handling of global machine model pointer

/*static*/ MachineModel *MachineModel::globalMachineModel = nullptr;

int64_t getMachineTargetIndex(const std::string &arch, const std::string &cpu) {
  int64_t zArchNum = getZArchNum(arch, cpu);
  bool isAppleArm = zArchNum < 0 && isAppleSiliconArch(arch);
  llvm::StringRef name = "generic";
  if (zArchNum >= 15)
    name = "z17/arch15";
  else if (zArchNum == 14)
    name = "z16/arch14";
  else if (isAppleArm)
    name = "apple-m*";
  for (int64_t i = 0; i < kNumMachineTargets; ++i)
    if (name == kMachineTargets[i].name)
      return i;
  llvm_unreachable("target name missing from kMachineTargets");
}

/*static*/ void MachineModel::setGlobalMachineModel(const std::string &triple,
    const std::string &arch, const std::string &cpu) {
  const MachineTarget *target =
      &kMachineTargets[getMachineTargetIndex(arch, cpu)];
  globalMachineModel = new MachineModel(*target);

  // Start from the target's own values, then let an explicitly given
  // command-line option win. A negative value means "not given": these
  // overrides are how a number stops being justified-by-argument and starts
  // being measured, per target, which is the only way the measurement means
  // anything.
  ParallelTuning tuning = target->parallel;
  if (collapseMinParTripCountFloor >= 0)
    tuning.minParTripCountFloor = collapseMinParTripCountFloor;
  if (collapseMinAmortWork >= 0)
    tuning.minAmortWork = collapseMinAmortWork;
  if (collapseMaxForkCount >= 0)
    tuning.maxForkCount = collapseMaxForkCount;
  if (parallelForkCost > 0)
    tuning.forkCost = parallelForkCost;
  if (parallelExpectedThreads > 0)
    tuning.expectedThreads = parallelExpectedThreads;
  if (parallelForkCostStatic >= 0)
    tuning.forkCostStatic = parallelForkCostStatic != 0;
  assert(tuning.isValid() && "invalid parallel tuning after overrides");
  globalMachineModel->parallel = tuning;

  LLVM_DEBUG(llvm::dbgs() << "use machine model " << getTargetName()
                          << " for triple \"" << triple << "\" arch \"" << arch
                          << "\" cpu \"" << cpu << "\" with SIMD arch "
                          << VectorMachineSupport::getArchName()
                          << ": minParTripCountFloor "
                          << tuning.minParTripCountFloor << ", minAmortWork "
                          << tuning.minAmortWork << ", maxForkCount "
                          << tuning.maxForkCount << ", forkCost "
                          << tuning.forkCost << ", expectedThreads "
                          << tuning.expectedThreads << ", fork-cost-static "
                          << (tuning.forkCostStatic ? "on" : "off") << "\n");
}

/*static*/ void MachineModel::clearGlobalMachineModel() {
  if (!globalMachineModel)
    return;
  delete globalMachineModel;
  globalMachineModel = nullptr;
}

} // namespace onnx_mlir
