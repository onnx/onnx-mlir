/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===----------- MachineModel.cpp - Model of the target machine -----------===//
//
// Copyright 2026 The IBM Research Authors.
//
// =============================================================================

#include "src/MachineModel/MachineModel.hpp"
#include "src/Compiler/CompilerOptions.hpp"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Debug.h"
#include "llvm/TargetParser/X86TargetParser.h"

#define DEBUG_TYPE "dialect_builder"

namespace onnx_mlir {

/*static*/ std::unique_ptr<MachineModel> MachineModel::globalMachineModel;

// True if the x86 CPU the code is generated for has AVX2. That CPU is the one
// given by --mcpu, else by --march (e.g. "znver3", as --march=native returns),
// as for the llc --mcpu option (getTargetCPUOption).
static bool hasX86AVX2(const std::string &arch, const std::string &cpu) {
  llvm::SmallVector<llvm::StringRef, 64> features;
  llvm::X86::getFeaturesForCPU(cpu.empty() ? arch : cpu, features);
  return llvm::is_contained(features, "avx2");
}

// The one decode of -march / -mcpu into a target: its name (getName) and the
// subclass of each part.
//
//   -march / -mcpu    name         vector     cost     parallel
//   arch15 and up     z17/arch15   ZArch15    Z17      Z17
//   arch14            z16/arch14   ZArch14    Z17      Z16
//   arch12, arch13    z14/arch12,  ZArch12/13 Z17      Generic
//                     z15/arch13
//   x86 with AVX2     x86-avx2     AVX2       Default  Generic
//   x86               x86-sse4.2   SSE4.2     Default  Generic
//   apple-m*          apple-m*     Neon       AppleM   AppleM
//   aarch64, arm64    arm64        Neon       Default  Generic
//   other or none     generic      NoVector   Default  Generic
//
// IBM Z by its arch number (from --march, else the deprecated --mcpu; z16 is
// arch14, z17 arch15); x86 by an x86 --march known to LLVM, with AVX2 if the
// CPU has it; Apple silicon by an apple-m* --march (what --march=native gives
// on a Mac). Default is DefaultCostModel; Generic is the parallel model of a
// target without measured numbers.
/*static*/ std::unique_ptr<MachineModel> MachineModel::create(
    const std::string &triple, const std::string &arch,
    const std::string &cpu) {
  std::string name;
  std::unique_ptr<VectorModel> vect;
  // The default prices, for every target not measured; a measured target
  // sets its own in its branch below.
  std::unique_ptr<CostModel> cost = std::make_unique<DefaultCostModel>();
  std::unique_ptr<ParallelModel> par;
  int64_t zArchNum = getZArchNum(arch, cpu);
  if (zArchNum >= 15) {
    name = "z17/arch15";
    vect = std::make_unique<ZArch15VectorModel>();
    cost = std::make_unique<Z17CostModel>();
    par = std::make_unique<Z17ParallelModel>();
  } else if (zArchNum == 14) {
    name = "z16/arch14";
    vect = std::make_unique<ZArch14VectorModel>();
    cost = std::make_unique<Z17CostModel>();
    par = std::make_unique<Z16ParallelModel>();
  } else if (zArchNum == 12 || zArchNum == 13) {
    name =
        "z" + std::to_string(zArchNum + 2) + "/arch" + std::to_string(zArchNum);
    vect = std::make_unique<ZArch13VectorModel>();
    cost = std::make_unique<Z17CostModel>();
    par = std::make_unique<GenericParallelModel>();
  } else if (llvm::X86::parseArchX86(arch, /*Only64Bit=*/true) !=
             llvm::X86::CK_None) {
    if (hasX86AVX2(arch, cpu)) {
      name = "x86-avx2";
      vect = std::make_unique<AVX2x86VectorModel>();
    } else {
      name = "x86-sse4.2";
      vect = std::make_unique<SSE42x86VectorModel>();
    }
    par = std::make_unique<GenericParallelModel>();
  } else if (isAppleSiliconArch(arch)) {
    name = "apple-m*";
    vect = std::make_unique<NeonVectorModel>();
    cost = std::make_unique<AppleMCostModel>();
    par = std::make_unique<AppleMParallelModel>();
  } else if (arch == "aarch64" || arch == "arm64") {
    name = "arm64";
    vect = std::make_unique<NeonVectorModel>();
    par = std::make_unique<GenericParallelModel>();
  } else {
    name = "generic";
    vect = std::make_unique<NoVectorModel>();
    par = std::make_unique<GenericParallelModel>();
  }
  par->finalize();
  std::unique_ptr<MachineModel> model(new MachineModel(
      std::move(name), std::move(vect), std::move(cost), std::move(par)));

  LLVM_DEBUG({
    const ParallelModel &p = model->parallelModel();
    llvm::dbgs() << "machine model " << model->getName() << " for triple \""
                 << triple << "\" arch \"" << arch << "\" cpu \"" << cpu
                 << "\": vector " << model->vectModel().getName()
                 << ", minParTripCountFloor " << p.minParTripCountFloor
                 << ", minAmortWork " << p.minAmortWork << ", maxForkCount "
                 << p.maxForkCount << ", forkCost " << p.forkCost
                 << ", expectedThreads " << p.expectedThreads
                 << ", fork-cost-static " << (p.forkCostStatic ? "on" : "off")
                 << "\n";
  });
  return model;
}

/*static*/ void MachineModel::setGlobalMachineModel(const std::string &triple,
    const std::string &arch, const std::string &cpu) {
  globalMachineModel = create(triple, arch, cpu);
}

/*static*/ void MachineModel::clearGlobalMachineModel() {
  globalMachineModel.reset();
}

} // namespace onnx_mlir
