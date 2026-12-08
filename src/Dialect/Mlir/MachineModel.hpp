/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===------------ MachineModel.hpp - Cost model of the target ------------===//
//
// Copyright 2026 The IBM Research Authors.
//
// =============================================================================
//
// The cost model of the target being compiled for: what each generic op costs
// (one instruction of it, in work units), and the parallel-region model (how
// much entering an OpenMP region costs, how wide a collapsed loop must be to
// be worth one, how much work must sit under it). One table, one entry per
// target. Sibling of VectorMachineSupport, which says what vectorizes, with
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

#ifndef ONNX_MLIR_MACHINE_MODEL_H
#define ONNX_MLIR_MACHINE_MODEL_H

#include "src/Dialect/Mlir/GenericOps.hpp"

#include <cassert>
#include <cstdint>
#include <string>

namespace onnx_mlir {

//===----------------------------------------------------------------------===//
// Work units.
//
// Work is counted in work units: one unit is one simple instruction on the
// target being compiled for, scalar or SIMD alike, as both take about the same
// time (z17: ~0.1 ns, about two per cycle; Apple M4: ~0.06 ns). Every cost in
// the model is in that target's own units, forkCost included: how many simple
// instructions one region entry costs there.
//
// A call site never states a cost. It states what one iteration of its body
// does (KrnlParallelCost::bodyCost, built as a WorkMix in
// KrnlParallelPlan.hpp): how many of each generic op (GenericOps), loads and
// stores (MemGop) and runtime calls (CallGop) included, as scalar code or over
// a SIMD span of a given type and length. The target prices each op as it is
// added, and the prices add up:
//
//   work = sum over ops of instructions x price per instruction
//          (MachineModel::getWorkPerInstruction: 1 for a simple op,
//          more for a load or store, a divide, an erf, a call; a vector
//          load or store costs more than a scalar one).
//
// A plain sum, with no account of instruction-level parallelism or of loads
// overlapping with the ops: the model only has to place a region on the right
// side of the fork-cost threshold, where a factor of two in the estimate costs
// little, and caches move memory costs by more than that anyway. One digit of
// precision is enough.
//
//===----------------------------------------------------------------------===//
// Op prices: the work of one instruction of each generic op, in work units, a
// SIMD instruction priced as its scalar counterpart except for loads and
// stores, which move more bytes (WorkMix counts how many instructions a span
// takes: one per vector, or one per element for an op the target does not
// vectorize). One digit of precision is enough.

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
inline constexpr int64_t z17WorkPerInstruction(GenericOps gop, bool isVector) {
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

//===----------------------------------------------------------------------===//
// The parallel-region model.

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
  // work units, since that is what it is compared against.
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
  // recovery at ~1 ns per collapsed iteration, ~10 work units, against a
  // ~0.3 ns copy body, so collapsing small bodies does cost time. A candidate
  // for per-target calibration.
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
  // drafts summed a flat region-entry cost into the candidate's cost beside
  // the index-recovery estimate; that was removed, since the total depends on
  // the number of entries, which is exactly what is unknown when a dynamic
  // level sits above the group, and the flat penalty decided every comparison
  // it appeared in. See the "Fork overhead" paragraph in KrnlParallelPlan.cpp's
  // banner. forkCost below brings the region entry cost back as a per-entry
  // test instead, which needs no entry count.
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
  // Whether the per-entry forkCost test also applies to a region with a
  // static entry count, at sites that estimate their work (KrnlParallelCost::
  // bodyCost). On a measured target, a static region that does less work per
  // thread than forkCost is left sequential. Off on generic, which is not
  // measured: there, static regions are placed as before the fork cost model,
  // and only the dynamic test (a region under a dynamic loop) applies.
  // Overridden by --parallel-fork-cost-static.
  bool forkCostStatic;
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
// Op prices are measured on z17 only; the other targets use them until
// measured. Of the parallel tuning, only forkCost and the memcpy fields come
// from measurements; the collapse knobs keep the values they had for every
// target. The time of a simple instruction, which converts the measured times
// into work units, is an estimate as well until it is measured directly.
// utils/MachineMicroBench measures all of these on a machine: the op prices
// and the work unit (cost/cost.py), forkCost and the memcpy fields
// (parallel/parallel.py fork, linked with onnx-mlir's OpenMP runtime), and
// checks the resulting decisions (parallel/parallel.py check). Adding a target
// is an entry here and a line in getMachineTargetIndex, which maps
// -march/-mcpu to a name. Header only, op prices included, so that code
// outside this library (the --parallel help text in CompilerOptions.cpp) can
// list the targets without linking it.

struct MachineTarget {
  const char *name;
  // Work of one instruction of an op; isVector: a SIMD instruction (one whose
  // vector length for its type is above 1), which a target may price apart.
  int64_t (*workPerInstruction)(GenericOps gop, bool isVector);
  ParallelTuning parallel;
};

inline constexpr MachineTarget kMachineTargets[] = {
    // IBM z17 (arch15) and later, until a newer machine is measured. Measured
    // 2026-11-20 on Linux on Z, one thread per core, default wait policy: an
    // empty region costs 86 / 530 / 925 ns at 1 / 4 / 8 threads. A simple
    // instruction is taken as ~0.1 ns, about two per cycle at 5.5 GHz, which
    // agrees with the measured scalar Slice copy (~0.34 ns per value for about
    // four instructions). forkCost is the 4-thread value, 530 ns. Going
    // parallel breaks even at
    // about forkCost * T / (T - 1) of work and halves the time at about
    // 4 * forkCost on 4 threads.
    {.name = "z17/arch15",
        .workPerInstruction = z17WorkPerInstruction,
        .parallel = {.minParTripCountFloor = 0,
            .minAmortWork = 32,
            .maxForkCount = 2,
            .forkCost = 5300,
            .expectedThreads = 4,
            .forkCostStatic = true,
            // z17, 2026-11-24 (ScatterElements copy, 4 and 8 threads): with
            // 64 KB chunks a parallel copy is 1.9 to 2.1x faster than
            // sequential at 256 KB, 1.5x at 1 MB (4 threads) and 3.3x at
            // 4 MB; the chunk size makes no difference at 16 MB.
            .memcpyMinParallelBytes = 256 << 10,
            .memcpyChunkBytes = 64 << 10}},
    // IBM z16 (arch14). Measured 2026-12-04 on Linux on Z, 4 cores, one
    // thread per core, default wait policy: a simple SIMD instruction takes
    // 0.096 ns and an empty region costs 88 / 507 / 537 / 564 ns at 1 / 2 /
    // 3 / 4 threads, so forkCost is the 4-thread value, ~5,900 units. Loads
    // and stores, call cost, index recovery and the per-op ratios match
    // z17's within the model's error, so z16 uses z17's prices. Parallel
    // whole-buffer copy (ScatterElements, 64 KB chunks, 2026-12-04): no gain
    // at 64 KB (one chunk), 1.7 to 2.6x faster than sequential at 256 KB,
    // 3.3x at 4 MB and 3.7x at 16 MB on 4 threads; 1 MB gains least (0.8 to
    // 1.1x), as on z17. So the gate is 256 KB, as on z17.
    {.name = "z16/arch14",
        .workPerInstruction = z17WorkPerInstruction,
        .parallel = {.minParTripCountFloor = 0,
            .minAmortWork = 32,
            .maxForkCount = 2,
            .forkCost = 5900,
            .expectedThreads = 4,
            .forkCostStatic = true,
            .memcpyMinParallelBytes = 256 << 10,
            .memcpyChunkBytes = 64 << 10}},
    // Apple silicon Macs, selected by -march=apple-m* (what -march=native
    // gives). Measured 2026-11-20 on an M4 Max, threads not pinned: an empty
    // region costs ~8.3 us at 4 threads; a simple instruction is taken as
    // ~0.06 ns (a wide core at ~4.5 GHz), so forkCost is ~140,000 work units.
    // A development target: these mostly keep Mac runs from being dominated
    // by fork/join.
    {.name = "apple-m*",
        .workPerInstruction = z17WorkPerInstruction,
        .parallel = {.minParTripCountFloor = 0,
            .minAmortWork = 32,
            .maxForkCount = 2,
            .forkCost = 140000,
            .expectedThreads = 4,
            .forkCostStatic = true,
            .memcpyMinParallelBytes = 8 << 20,
            .memcpyChunkBytes = 1 << 20}},
    // Unknown targets, and any build without -march. forkCost is the
    // ~4000-cycle region entry of an earlier draft, at z17's two simple
    // instructions per cycle, a middle value between the measured targets.
    // The other per-unit values are z17's. Regions are placed as before,
    // except that none is placed under a dynamic loop for little work per
    // entry: forkCostStatic is off until a generic (e.g. x86) target is
    // measured. Measuring one is a new entry with its own forkCost and
    // forkCostStatic on. Must stay last: it is the fallback.
    {.name = "generic",
        .workPerInstruction = z17WorkPerInstruction,
        .parallel = {.minParTripCountFloor = 0,
            .minAmortWork = 32,
            .maxForkCount = 2,
            .forkCost = 8000,
            .expectedThreads = 4,
            .forkCostStatic = false,
            // Measured on an 18-thread x86 CPU: a parallel copy was slower
            // at 1 MB and faster at 17 MB.
            .memcpyMinParallelBytes = 8 << 20,
            .memcpyChunkBytes = 1 << 20}},
};

inline constexpr int64_t kNumMachineTargets =
    sizeof(kMachineTargets) / sizeof(kMachineTargets[0]);

// A bad table entry fails the build, not a compile. A simple instruction
// (ArithmeticGop, scalar or SIMD) is the work unit, so it costs exactly 1 on
// every target, by definition.
constexpr bool allMachineTargetsValid() {
  for (const MachineTarget &target : kMachineTargets)
    if (!target.workPerInstruction || !target.parallel.isValid() ||
        target.workPerInstruction(GenericOps::ArithmeticGop, false) != 1 ||
        target.workPerInstruction(GenericOps::ArithmeticGop, true) != 1)
      return false;
  return true;
}
static_assert(allMachineTargetsValid(), "invalid MachineTarget entry");

// The decode of -march/-mcpu into a target: an index into kMachineTargets.
// IBM Z by its arch number, Apple silicon
// by an apple-m* arch (what -march=native gives on a Mac). Not from the default
// (host) triple, so a build without -march -- every lit test that does not pin
// a target -- gets the generic numbers on any host. A Mac cross-compiling with
// -march=z17 gets the z17 numbers, as it should.
int64_t getMachineTargetIndex(const std::string &arch, const std::string &cpu);

//===----------------------------------------------------------------------===//
// Access to the model of the target being compiled for.

class MachineModel {
public:
  // Must call setGlobalMachineModel once before using any call below. Takes
  // the triple as well as arch/cpu: region-entry cost depends on the OpenMP
  // runtime, so z/OS and Linux on Z may differ at an identical -march (no
  // target is keyed on it yet).
  static void setGlobalMachineModel(const std::string &triple,
      const std::string &arch, const std::string &cpu);
  static void clearGlobalMachineModel();

  static std::string getTargetName() { return mm()->target->name; }

  // Work of one instruction of `gop`, in work units: 1 for a simple op, more
  // for a load or store, a divide, an erf or a call; 0 for a metric. isVector:
  // a SIMD instruction, priced as its scalar counterpart except where the
  // target says otherwise (a vector load or store).
  static int64_t getWorkPerInstruction(GenericOps gop, bool isVector = false) {
    return mm()->target->workPerInstruction(gop, isVector);
  }

  // The parallel-region model of the target, with any command-line override
  // already applied.
  static const ParallelTuning &getParallelTuning() { return mm()->parallel; }

private:
  explicit MachineModel(const MachineTarget &target)
      : target(&target), parallel(target.parallel) {}

  const MachineTarget *target;
  // The target's parallel tuning, then overridden per field by whichever
  // command-line options were given.
  ParallelTuning parallel;

  static MachineModel *mm() {
    assert(globalMachineModel && "machine model undefined");
    return globalMachineModel;
  }

  static MachineModel *globalMachineModel; // Init to null.
};

} // namespace onnx_mlir
#endif
