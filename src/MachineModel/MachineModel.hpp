/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===----------- MachineModel.hpp - Model of the target machine -----------===//
//
// Copyright 2026 The IBM Research Authors.
//
// =============================================================================
//
// The model of the target being compiled for, in three parts, each reached
// through a static accessor:
//
//   simd()     VectorModel   (VectorModel.hpp):   which generic op vectorizes,
//                                                 at what vector length, and
//                                                 how many vector registers.
//   cost()     CostModel     (CostModel.hpp):     what each generic op costs,
//                                                 in work units, alone or in
//                                                 a mix.
//   parallel() ParallelModel (ParallelModel.hpp): what a parallel region costs
//                                                 and when one is worth it.
//
// The generic ops they are stated in are in GenericOps.hpp.
//
// Each part is a base class with one subclass per target that differs. A
// subclass gives what is specific to its target: the vector and cost
// subclasses implement their target's behavior (which ops vectorize, the
// price of each op), the parallel subclasses only set their target's numbers.
// The base class holds what is computed the same way for every target from
// those answers (e.g. getAvgArchVL, getScalarWork, the command-line overrides
// of the parallel model).
//
// MachineModel itself only holds the parts. MachineModel::create is the only
// place that decodes -march / -mcpu (and the triple) into a target: it names
// the target (getName) and picks the subclass of each part for it. A target
// that is not measured shares the parts of the closest one that is (see the
// table in MachineModel.cpp).
//
// Lifecycle: set once from the driver (configurePasses) before the pipeline
// runs, immutable thereafter, and read from anywhere through the static
// accessors, e.g. MachineModel::simd().getArchVL(type). These are target
// constants and not pass state: derived from the command line, fixed before
// the first pass runs and identical for every pass, which is why they are not
// threaded through pattern constructors.
//
// The parts never read the global model: a part that needs another (e.g. the
// cost of a SIMD span needs the vector lengths) takes it as a parameter. A
// model built by create() without being made global (the --help scan, a test)
// then answers for its own target, not for whichever one is global.
//
//===----------------------------------------------------------------------===//

#ifndef ONNX_MLIR_MACHINE_MODEL_H
#define ONNX_MLIR_MACHINE_MODEL_H

#include "src/MachineModel/CostModel.hpp"
#include "src/MachineModel/ParallelModel.hpp"
#include "src/MachineModel/VectorModel.hpp"

#include <cassert>
#include <memory>
#include <string>

namespace onnx_mlir {

class MachineModel final {
public:
  // The model of the target given by -march / -mcpu, with the command-line
  // overrides of the parallel model applied (ParallelModel::finalize). Takes
  // the triple as well: region-entry cost depends on the OpenMP runtime, so
  // z/OS and Linux on Z may differ at an identical -march (no target is keyed
  // on it yet).
  //
  // The target is decoded from -march / -mcpu only, not from the default
  // (host) triple, so a build without -march -- every lit test that does not
  // pin a target -- gets the generic model on any host. A Mac cross-compiling
  // with -march=z17 gets the z17 model, as it should.
  static std::unique_ptr<MachineModel> create(const std::string &triple,
      const std::string &arch, const std::string &cpu);

  // Must call setGlobalMachineModel once before using any accessor below.
  // Calling it again replaces the previous model.
  static void setGlobalMachineModel(const std::string &triple,
      const std::string &arch, const std::string &cpu);
  static void clearGlobalMachineModel();

  // The model set by setGlobalMachineModel.
  static const MachineModel &get() {
    assert(globalMachineModel && "machine model undefined");
    return *globalMachineModel;
  }
  static const VectorModel &simd() { return get().vectModel(); }
  static const CostModel &cost() { return get().costModel(); }
  static const ParallelModel &parallel() { return get().parallelModel(); }

  // Accessors on a given model, e.g. one returned by create. getName is the
  // target's name (e.g. "z17/arch15"); the parts' own names, where they have
  // one (VectorModel::getName), name the unit they model.
  const std::string &getName() const { return name; }
  const VectorModel &vectModel() const { return *vectPart; }
  const CostModel &costModel() const { return *costPart; }
  const ParallelModel &parallelModel() const { return *parallelPart; }

private:
  MachineModel(std::string name, std::unique_ptr<VectorModel> vectPart,
      std::unique_ptr<CostModel> costPart,
      std::unique_ptr<ParallelModel> parallelPart)
      : name(std::move(name)), vectPart(std::move(vectPart)),
        costPart(std::move(costPart)), parallelPart(std::move(parallelPart)) {}

  std::string name;
  std::unique_ptr<VectorModel> vectPart;
  std::unique_ptr<CostModel> costPart;
  std::unique_ptr<ParallelModel> parallelPart;

  static std::unique_ptr<MachineModel> globalMachineModel;
};

} // namespace onnx_mlir
#endif
