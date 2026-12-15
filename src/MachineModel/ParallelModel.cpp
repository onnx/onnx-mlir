/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===---------- ParallelModel.cpp - Parallel regions on the target
//----------===//
//
// Copyright 2026 The IBM Research Authors.
//
// =============================================================================

#include "src/MachineModel/ParallelModel.hpp"
#include "src/Compiler/CompilerOptions.hpp"

#include <cassert>

namespace onnx_mlir {

// =============================================================================
// Shared by all targets.

bool ParallelModel::isValid() const {
  return minParTripCountFloor >= 0 && minAmortWork >= 0 && maxForkCount >= 0 &&
         forkCost > 0 && expectedThreads > 0 && memcpyMinParallelBytes > 0 &&
         memcpyChunkBytes > 0;
}

void ParallelModel::finalize() {
  assert(isValid() && "a parallel model subclass left a field unset");
  // Let an explicitly given command-line option win over the target's value.
  // A negative value means "not given": these overrides are how a number stops
  // being justified-by-argument and starts being measured, per target, which
  // is the only way the measurement means anything.
  if (collapseMinParTripCountFloor >= 0)
    minParTripCountFloor = collapseMinParTripCountFloor;
  if (collapseMinAmortWork >= 0)
    minAmortWork = collapseMinAmortWork;
  if (collapseMaxForkCount >= 0)
    maxForkCount = collapseMaxForkCount;
  if (parallelForkCost > 0)
    forkCost = parallelForkCost;
  if (parallelExpectedThreads > 0)
    expectedThreads = parallelExpectedThreads;
  if (parallelForkCostStatic >= 0)
    forkCostStatic = parallelForkCostStatic != 0;
  assert(isValid() && "invalid parallel model after overrides");
}

// =============================================================================
// Per-target values.
//
// Of these, only forkCost and the memcpy fields come from measurements, which
// utils/MachineMicroBench/parallel.py fork makes and prints as a constructor
// (it links onnx-mlir's OpenMP runtime); the collapse knobs are estimates, the
// same for every target. Measured times are converted into work units at the
// time of a simple instruction of the target's cost model (CostModel.hpp).
// Adding a target is a subclass here and a line in MachineModel::create; see
// utils/MachineMicroBench/README.md.

// IBM z17 (arch15). Measured 2026-11-20 on Linux on Z, one thread per core,
// default wait policy: an empty region costs 86 / 530 / 925 ns at 1 / 4 / 8
// threads. A simple instruction is taken as ~0.1 ns, about two per cycle at
// 5.5 GHz, which agrees with the measured scalar Slice copy (~0.34 ns per
// value for about four instructions). forkCost is the 4-thread value, 530 ns.
// Going parallel breaks even at about forkCost * T / (T - 1) of work and
// halves the time at about 4 * forkCost on 4 threads.
Z17ParallelModel::Z17ParallelModel() {
  minParTripCountFloor = 0;
  minAmortWork = 32;
  maxForkCount = 2;
  forkCost = 5300;
  expectedThreads = 4;
  forkCostStatic = true;
  // z17, 2026-11-24 (ScatterElements copy, 4 and 8 threads): with 64 KB chunks
  // a parallel copy is 1.9 to 2.1x faster than sequential at 256 KB, 1.5x at
  // 1 MB (4 threads) and 3.3x at 4 MB; the chunk size makes no difference at
  // 16 MB.
  memcpyMinParallelBytes = 256 << 10;
  memcpyChunkBytes = 64 << 10;
}

// IBM z16 (arch14). Measured 2026-12-04 on Linux on Z, 4 cores, one thread per
// core, default wait policy: a simple SIMD instruction takes 0.096 ns and an
// empty region costs 88 / 507 / 537 / 564 ns at 1 / 2 / 3 / 4 threads, so
// forkCost is the 4-thread value, ~5,900 units. Loads and stores, call cost,
// index recovery and the per-op ratios match z17's within the model's error,
// so z16 uses z17's prices (Z17CostModel). Parallel whole-buffer copy
// (ScatterElements, 64 KB chunks, 2026-12-04): no gain at 64 KB (one chunk),
// 1.7 to 2.6x faster than sequential at 256 KB, 3.3x at 4 MB and 3.7x at 16 MB
// on 4 threads; 1 MB gains least (0.8 to 1.1x), as on z17. So the gate is
// 256 KB, as on z17.
Z16ParallelModel::Z16ParallelModel() {
  minParTripCountFloor = 0;
  minAmortWork = 32;
  maxForkCount = 2;
  forkCost = 5900;
  expectedThreads = 4;
  forkCostStatic = true;
  memcpyMinParallelBytes = 256 << 10;
  memcpyChunkBytes = 64 << 10;
}

// Apple silicon Macs, selected by -march=apple-m* (what -march=native gives).
// Measured on an M4 Max, threads not pinned: an empty region costs 8.2 to
// 8.6 us at 4 threads (2026-11-20, 2026-12-03, 2026-12-07). At 0.07 ns per
// work unit, the unit of AppleMCostModel's prices (a simple SIMD instruction
// measured 0.0685 and 0.0786 ns), forkCost is ~120,000 work units. A
// development target: these mostly keep Mac runs from being dominated by
// fork/join.
AppleMParallelModel::AppleMParallelModel() {
  minParTripCountFloor = 0;
  minAmortWork = 32;
  maxForkCount = 2;
  forkCost = 120000;
  expectedThreads = 4;
  forkCostStatic = true;
  memcpyMinParallelBytes = 8 << 20;
  memcpyChunkBytes = 1 << 20;
}

// Unknown targets (x86, arm64 other than Apple silicon, z12 and z13), and any
// build without -march. Not measured. forkCost is a middle value between the
// measured targets: ~0.56 us in DefaultCostModel's unit (0.07 ns), which the
// non-Z targets use, ~0.8 us in z17's (0.1 ns), which z12 and z13 use; the
// measured z17 region entry is 0.53 us at 4 threads. forkCostStatic is off: a
// static region is placed by its trip counts alone, and only a region under a
// dynamic loop must repay its fork per entry. Measuring a generic (e.g. x86)
// target is a new subclass with its own forkCost and forkCostStatic on.
GenericParallelModel::GenericParallelModel() {
  minParTripCountFloor = 0;
  minAmortWork = 32;
  maxForkCount = 2;
  forkCost = 8000;
  expectedThreads = 4;
  forkCostStatic = false;
  // Measured on an 18-thread x86 CPU: a parallel copy was slower at 1 MB and
  // faster at 17 MB.
  memcpyMinParallelBytes = 8 << 20;
  memcpyChunkBytes = 1 << 20;
}

} // namespace onnx_mlir
