/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===-- ParallelMachineSupport.hpp - Parallel cost model constants --------===//
//
// Copyright 2026 The IBM Research Authors.
//
// =============================================================================
//
// Target-derived constants for the parallel-region cost model: how wide a
// collapsed loop must be to be worth a region, how much work must sit under it,
// and how much entering a region costs. Sibling of VectorMachineSupport, with
// the same lifecycle: set once from the driver before the pipeline runs,
// immutable thereafter, read from anywhere through static accessors.
//
// These are target constants and not pass state. They are derived from the
// command line, fixed before the first pass runs, and identical for every pass,
// which is why they live here rather than being threaded through pattern
// constructors -- exactly as the vector length already is. A transformation
// on/off switch is a different kind of thing and does not belong here; see
// enableCollapse, which is a pass parameter.
//
//===----------------------------------------------------------------------===//

#ifndef ONNX_MLIR_PARALLEL_MACHINE_H
#define ONNX_MLIR_PARALLEL_MACHINE_H

#include <cassert>
#include <cstdint>
#include <string>

namespace onnx_mlir {

//===----------------------------------------------------------------------===//
// Work units.
//
// Work is counted in work units: one unit is one simple vectorized element op
// on the target being compiled for (z17: ~0.2 ns, about one cycle; Apple M4:
// ~0.075 ns). Costs are therefore ratios to a simple op, and every per-target
// value in work units (forkCost below) is in that target's own units: how many
// simple element ops one region entry costs there.
//
// The per-element costs below are such ratios, measured on z17 (2026-11-23,
// sequential, per value: Abs 0.8, Relu 0.6, ReduceSum 0.5, PRelu 1.0, Greater
// with a Cast 0.9, Slice ~1.7, Erf 14, Sin on sticks 48, Pow 62), and assumed
// to carry over to other targets until measured there. The per-op ones are read
// through VectorMachineSupport::getWorkUnitsPerElement, which a target can
// override. One digit of precision is enough.

// A streamed copy or conversion, or a group of up to kSimpleOpsPerWorkUnit
// simple ops; loads and stores overlap with the ops and are not counted.
inline constexpr int64_t kWorkSimple = 1;
// Simple ops that issue together for one unit (z17: one to three of Abs, Relu,
// PRelu, Greater with a Cast all measured ~1 per value).
inline constexpr int64_t kSimpleOpsPerWorkUnit = 3;
// A strided or scalar copy.
inline constexpr int64_t kWorkStridedCopy = 2;
// A divide, square root, exp or log.
inline constexpr int64_t kWorkExpensiveOp = 10;
// A scalar body of a handful of ops: a gather or scatter with its index math.
inline constexpr int64_t kWorkScalarIndexedBody = 10;
// An erf (measured 14, but compute-bound ops gain from threads sooner).
inline constexpr int64_t kWorkErf = 30;
// A pow or a trigonometric op.
inline constexpr int64_t kWorkVeryExpensiveOp = 50;

//===----------------------------------------------------------------------===//
// The cost-model constants themselves.

// Every cost here is in work units (above). The collapse knobs are stated
// estimates, not measurements, and are deliberately coarse: only their ratios
// are ever used, so being off by a factor of two in the same direction
// everywhere changes nothing.
struct ParallelTuning {
  // Raises every site's floor on the trip count worth a parallel region. The
  // target is max(this, the site's own minTripCount), so a value of
  // 0 leaves every site exactly where it is today. This is where a
  // "4 x threads" rule goes once someone has a thread count to put in it.
  //
  // To investigate: a work-based test (trip count times body cost against
  // forkCost) would decide whether a region has enough work more directly, and
  // so would likely subsume this floor. Kept until measured on more models.
  int64_t minParTripCountFloor;
  // Smallest amount of work one collapsed iteration must cover for an index
  // recovery chain to stay amortized, in KrnlParallelCost::bodyCost's
  // work units -- one simple vectorized element op per unit -- since that is
  // what it is compared against.
  //
  // A *depth* guard, not a worth-it guard: it stops a collapsed group from
  // growing onto the innermost level, preserving both the hoist of the recovery
  // arithmetic and that level for vectorization. Raising it makes groups
  // shallower, which is not the same as making them cheaper -- at
  // LayoutTransform's fast path, raising it past the body's own cost drops the
  // group entirely and lands the region on the innermost level under an unknown
  // entry count, which is worse. Which *start* wins among candidate groups is
  // decided by the ordering in isRankedHigher (KrnlParallelPlan.cpp), not here.
  //
  // Still needed with forkCost: z17 measurements (2026-11-20) put index
  // recovery at ~1 ns per collapsed iteration, ~5 work units, against a ~0.2 ns
  // copy body, so collapsing small bodies does cost time. A candidate for
  // per-target calibration.
  int64_t minAmortWork;
  // Largest statically known fork count accepted without penalty, i.e. how
  // many times a region may be entered before its depth stops being free.
  //
  // To investigate: this is the static counterpart of the per-entry test that
  // forkCost (below) drives for a dynamic prefix. A static prefix of K entries
  // is fine whenever each entry repays its fork/join, so the same test could
  // replace this count. Kept as is until that is measured.
  int64_t maxForkCount;
  // No total price is computed for an unresolved (dynamic) fork count. Earlier
  // drafts summed a flat ~4000 cycles per region entry into the candidate's
  // cost beside the index-recovery estimate; that was removed, since
  // the total depends on the number of entries, which is exactly what is
  // unknown when a dynamic level sits above the group, and the flat penalty
  // decided every comparison it appeared in. See the "Fork overhead" paragraph
  // in KrnlParallelPlan.cpp's banner. forkCost below brings the region
  // entry cost back as a per-entry test instead, which needs no entry count.
  //
  // Cost of entering one parallel region (fork/join and the static schedule),
  // in this target's work units, for a typical thread count. Not summed into a
  // candidate's cost, for the reason above: it prices *one entry*. A region
  // under a dynamic level is accepted only if the known work per thread of one
  // entry is at least forkCost, so each entry repays itself however many
  // entries there are, which needs no guess at the unknown entry count. (A
  // factor above 1 is a candidate for evaluation.) Must be > 0.
  int64_t forkCost;
  // Thread count the compile-time decisions assume (the real count is a
  // run-time setting). Used with forkCost, which is measured at that count, for
  // the work per thread of a region entry, and for the width a region needs to
  // keep every thread busy (balanced trip count, about 4 x this). It only
  // steers how far levels are collapsed and which level gets the region, never
  // whether the code is correct. Must be > 0.
  int64_t expectedThreads;
  // Whole-buffer copies (emitMemcpy, used by ScatterND and ScatterElements):
  // the smallest copy worth a parallel region, and the chunk each parallel
  // iteration copies, in bytes. Bound by memory bandwidth rather than by work,
  // so measured per target, not derived from forkCost.
  int64_t memcpyMinParallelBytes;
  int64_t memcpyChunkBytes;

  // Every field in range. Checked at compile time for each target below, and
  // again once the command-line overrides are applied.
  constexpr bool isValid() const {
    return minParTripCountFloor >= 0 && minAmortWork >= 0 &&
           maxForkCount >= 0 && forkCost > 0 && expectedThreads > 0 &&
           memcpyMinParallelBytes > 0 && memcpyChunkBytes > 0;
  }
};

//===----------------------------------------------------------------------===//
// Per-target tuning values.
//
// Only forkCost and the memcpy fields are measured per target (forkCost with
// amodels/micro-bench/fork_cost, which links onnx-mlir's OpenMP runtime); the
// collapse knobs keep the values they had for every target. Adding a target is
// an entry here and a line in setGlobalParallelMachineSupport, which maps
// -march/-mcpu to a name. Header only, so that code outside this library (the
// --parallel help text in CompilerOptions.cpp) can list the targets without
// linking it.

struct ParallelTarget {
  const char *name;
  ParallelTuning tuning;
};

inline constexpr ParallelTarget kParallelTargets[] = {
    // IBM z17 (arch15) and later, until a newer machine is measured. Measured
    // 2026-11-20 on Linux on Z, one thread per core, default wait policy: an
    // empty region costs 86 / 530 / 925 ns at 1 / 4 / 8 threads and a simple
    // vectorized element op ~0.19 ns, so one work unit is ~0.2 ns. forkCost
    // is the 4-thread value (530 ns). Going parallel breaks even at about
    // forkCost * T / (T - 1) of work and halves the time at about
    // 4 * forkCost on 4 threads.
    {.name = "z17/arch15",
        .tuning = {.minParTripCountFloor = 0,
            .minAmortWork = 16,
            .maxForkCount = 2,
            .forkCost = 2700,
            .expectedThreads = 4,
            // z17, 2026-11-24 (ScatterElements copy, 4 and 8 threads): with
            // 64 KB chunks a parallel copy is 1.9 to 2.1x faster than
            // sequential at 256 KB, 1.5x at 1 MB (4 threads) and 3.3x at
            // 4 MB; the chunk size makes no difference at 16 MB.
            .memcpyMinParallelBytes = 256 << 10,
            .memcpyChunkBytes = 64 << 10}},
    // IBM z16 (arch14). Not measured yet: a copy of the z17 values, so that
    // -march=z16 gets z17's placement rather than the generic one until the
    // z16 runs are in (see "Tuning onnx-mlir's parallel placement for a new
    // target"). Replace every field once measured.
    {.name = "z16/arch14",
        .tuning = {.minParTripCountFloor = 0,
            .minAmortWork = 16,
            .maxForkCount = 2,
            .forkCost = 2700,
            .expectedThreads = 4,
            .memcpyMinParallelBytes = 256 << 10,
            .memcpyChunkBytes = 64 << 10}},
    // Apple silicon Macs, selected by -march=apple-m* (what -march=native
    // gives). Measured 2026-11-20 on an M4 Max, threads not pinned: an empty
    // region costs ~8.3 us at 4 threads and a simple element op ~0.075 ns, so
    // forkCost is ~110,000 work units. A development target: these mostly
    // keep Mac runs from being dominated by fork/join.
    {.name = "apple-m*",
        .tuning = {.minParTripCountFloor = 0,
            .minAmortWork = 16,
            .maxForkCount = 2,
            .forkCost = 110000,
            .expectedThreads = 4,
            .memcpyMinParallelBytes = 8 << 20,
            .memcpyChunkBytes = 1 << 20}},
    // Unknown targets, and any build without -march. forkCost is the
    // ~4000-cycle region entry of an earlier draft, a middle value between
    // the measured targets. Regions are placed as before, except that none is
    // placed under a dynamic loop for little work per entry. Must stay last:
    // it is the fallback.
    {.name = "generic",
        .tuning = {.minParTripCountFloor = 0,
            .minAmortWork = 16,
            .maxForkCount = 2,
            .forkCost = 4000,
            .expectedThreads = 4,
            // Measured on an 18-thread x86 CPU: a parallel copy was slower
            // at 1 MB and faster at 17 MB.
            .memcpyMinParallelBytes = 8 << 20,
            .memcpyChunkBytes = 1 << 20}},
};

// A bad table entry fails the build, not a compile.
constexpr bool allParallelTargetsValid() {
  for (const ParallelTarget &target : kParallelTargets)
    if (!target.tuning.isValid())
      return false;
  return true;
}
static_assert(allParallelTargetsValid(), "invalid ParallelTuning entry");

//===----------------------------------------------------------------------===//
// Access to the tuning of the target being compiled for.

class ParallelMachineSupport {
public:
  // Must call setGlobalParallelMachineSupport once before using any call below.
  // Takes the triple as well as arch/cpu, unlike its vector counterpart:
  // region-entry cost depends on the OpenMP runtime, so z/OS and Linux on Z
  // differ at an identical -march.
  static void setGlobalParallelMachineSupport(const std::string &triple,
      const std::string &arch, const std::string &cpu);
  static void clearGlobalParallelMachineSupport();

  static std::string getArchName() { return pms()->target->name; }

  // The tuning constants for the target, with any command-line override
  // already applied. Valid only after setGlobalParallelMachineSupport.
  static const ParallelTuning &getTuning() { return pms()->tuning; }

private:
  explicit ParallelMachineSupport(const ParallelTarget &target)
      : target(&target), tuning(target.tuning) {}

  const ParallelTarget *target;
  // The target's tuning, then overridden per field by whichever command-line
  // options were given.
  ParallelTuning tuning;

  static ParallelMachineSupport *pms() {
    assert(
        globalParallelMachineSupport && "parallel machine support undefined");
    return globalParallelMachineSupport;
  }

  static ParallelMachineSupport *globalParallelMachineSupport; // Init to null.
};

} // namespace onnx_mlir
#endif
