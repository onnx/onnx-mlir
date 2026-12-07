/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===--------- ParallelModel.hpp - Parallel regions on the target ---------===//
//
// Copyright 2026 The IBM Research Authors.
//
// =============================================================================
//
// The parallel part of the machine model (MachineModel.hpp): how much entering
// an OpenMP region costs, how wide a collapsed loop must be to be worth one,
// how much work must sit under it. Reached through
// MachineModel::parallel(). Every cost here is in work units
// (CostModel.hpp).
//
// These are target constants and not pass state. They are derived from the
// command line, fixed before the first pass runs, and identical for every pass,
// which is why they live here rather than being threaded through pattern
// constructors -- exactly as the vector length already is. A transformation
// on/off switch is a different kind of thing and does not belong here; see
// enableCollapse, which is a pass parameter.
//
//===----------------------------------------------------------------------===//

#ifndef ONNX_MLIR_PARALLEL_MODEL_H
#define ONNX_MLIR_PARALLEL_MODEL_H

#include <cstdint>

namespace onnx_mlir {

//===----------------------------------------------------------------------===//
// The parallel model: one subclass per target, whose constructor sets every
// field below to the target's value. A field the subclass does not set keeps
// -1, which isValid rejects. MachineModel::create then calls finalize, which
// applies the command-line overrides and checks the result.
//
// The collapse knobs are stated estimates, not measurements, and are
// deliberately coarse: only their ratios are ever used, so being off by a
// factor of two in the same direction everywhere changes nothing. The fields
// are public: callers only ever see a const ParallelModel
// (MachineModel::parallel()).

class ParallelModel {
public:
  virtual ~ParallelModel() = default;

  // Raises every site's floor on the trip count worth a parallel region. The
  // target is max(this, the site's own minTripCount), so a value of
  // 0 leaves every site exactly where it is today. This is where a
  // "4 x threads" rule goes once someone has a thread count to put in it.
  //
  // To investigate: a work-based test (trip count times body cost against
  // forkCost) would decide whether a region has enough work more directly, and
  // so would likely subsume this floor. Kept until measured on more models.
  int64_t minParTripCountFloor = -1;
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
  int64_t minAmortWork = -1;
  // Largest statically known fork count accepted without penalty, i.e. how
  // many times a region may be entered before its depth stops being free.
  //
  // To investigate: this is the static counterpart of the per-entry test that
  // forkCost (below) drives for a dynamic prefix. A static prefix of K entries
  // is fine whenever each entry repays its fork/join, so the same test could
  // replace this count. Kept as is until that is measured.
  int64_t maxForkCount = -1;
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
  int64_t forkCost = -1;
  // Thread count the compile-time decisions assume (the real count is a
  // run-time setting). Used with forkCost, which is measured at that count, for
  // the work per thread of a region entry, and for the width a region needs to
  // keep every thread busy (balanced trip count, about 4 x this). It only
  // steers how far levels are collapsed and which level gets the region, never
  // whether the code is correct. Must be > 0.
  int64_t expectedThreads = -1;
  // Whether the per-entry forkCost test also applies to a region with a
  // static entry count, at sites that estimate their work (KrnlParallelCost::
  // bodyCost). On a measured target, a static region that does less work per
  // thread than forkCost is left sequential. Off on generic, which is not
  // measured: there, static regions are placed as before the fork cost model,
  // and only the dynamic test (a region under a dynamic loop) applies.
  // Overridden by --parallel-fork-cost-static.
  bool forkCostStatic = false; // No illegal value: not checked.
  // Whole-buffer copies (emitMemcpy, used by ScatterND and ScatterElements):
  // the smallest copy worth a parallel region, and the chunk each parallel
  // iteration copies, in bytes. Bound by memory bandwidth rather than by work,
  // so measured per target, not derived from forkCost.
  int64_t memcpyMinParallelBytes = -1;
  int64_t memcpyChunkBytes = -1;

  // Every field set and in range.
  bool isValid() const;

  // Apply the command-line overrides to the target's values, then assert that
  // the result is valid. Called once, by MachineModel::create.
  void finalize();

protected:
  ParallelModel() = default;
};

// IBM z17 (arch15) and later, until a newer machine is measured.
class Z17ParallelModel final : public ParallelModel {
public:
  Z17ParallelModel();
};

// IBM z16 (arch14).
class Z16ParallelModel final : public ParallelModel {
public:
  Z16ParallelModel();
};

// Apple silicon Macs, a development target.
class AppleMParallelModel final : public ParallelModel {
public:
  AppleMParallelModel();
};

// Unknown targets, and any build without -march.
class GenericParallelModel final : public ParallelModel {
public:
  GenericParallelModel();
};

} // namespace onnx_mlir
#endif
