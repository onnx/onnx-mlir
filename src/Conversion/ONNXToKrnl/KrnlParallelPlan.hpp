/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===------ KrnlParallelPlan.hpp - Parallel region decision procedure -----===//
//
// Copyright 2026 The IBM Research Authors.
//
// =============================================================================
//
// Deciding where a parallel region goes, and emitting it.
//
// Every ONNX-to-Krnl site that wants a region asks the same two questions -- is
// one worth it here, and over which loop level -- so the decision procedure and
// the two entry points onto it live here. A region may span several adjacent
// levels collapsed into one by krnl.collapse, which makes the answer a *group*
// of levels; KrnlParallelPlan carries that answer to the following
// krnl.iterate.
//
// Included from ONNXToKrnlCommon.hpp, so every lowering site sees it.
//
//===----------------------------------------------------------------------===//

#ifndef ONNX_MLIR_KRNL_PARALLEL_PLAN_H
#define ONNX_MLIR_KRNL_PARALLEL_PLAN_H

#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/MathExtras.h"

#include "src/Dialect/Krnl/DialectBuilder.hpp"
#include "src/Dialect/Mlir/IndexExpr.hpp"
#include "src/Dialect/Mlir/MachineModel.hpp"
#include "src/Dialect/Mlir/VectorMachineSupport.hpp"

#include <algorithm>
#include <cassert>
#include <limits>
#include <optional>
#include <string>

namespace onnx_mlir {

// "No loop level was found worth parallelizing." Returned by findParallelDim
// and tryCreateParallel, and the value of KrnlParallelDecision::firstDim when
// there is no decision.
//
// Not reused for the other -1s here, which mean different things:
// NO_COLLAPSE_CLAIM below, and the -1s handed to onnxToKrnlParallelReport,
// that report's own "unknown at compile time" sentinel.
static constexpr int64_t NO_PAR_FOUND = -1;

// A collapseLastExclusiveDim of NO_COLLAPSE_CLAIM: "this site makes no
// collapse-safety claim", so no levels may be collapsed.
static constexpr int64_t NO_COLLAPSE_CLAIM = -1;

// Products of large literal counts can overflow; saturate instead (a saturated
// value is above any threshold and drives a quotient to 0).
inline int64_t saturatingMul(int64_t a, int64_t b) {
  assert(a >= 0 && b >= 0 && "expected non-negative counts");
  int64_t r;
  if (llvm::MulOverflow(a, b, r))
    return std::numeric_limits<int64_t>::max();
  return r;
}

// Sums of large literal counts can overflow too; saturate the same way.
inline int64_t saturatingAdd(int64_t a, int64_t b) {
  assert(a >= 0 && b >= 0 && "expected non-negative counts");
  int64_t r;
  if (llvm::AddOverflow(a, b, r))
    return std::numeric_limits<int64_t>::max();
  return r;
}

enum class AtLeast { NO = 0, MAYBE = 1, YES = 2 };

// A count known only in part: a known lower bound, exact when there are no
// dynamic factors, and the number of dynamic sizes that may make it larger.
// Used for trip-count products (widths, entry counts) and, through WorkMix
// below, for the work of one iteration, where a body may hide a dynamic size
// the plan's bounds do not show. Every operation is monotonic, so
// literalProduct stays a lower bound.
struct TripCountProduct {
  int64_t literalProduct = 1;
  int64_t dynSizeCount = 0;

  // Multiply in a factor. A negative one (a trip count with ub < lb) is an
  // empty loop: 0, not 1.
  TripCountProduct &mul(int64_t factor) {
    literalProduct =
        saturatingMul(literalProduct, std::max<int64_t>(0, factor));
    return *this;
  }

  // Multiply in a factor that may be dynamic: its value if literal; otherwise
  // one more dynamic size, and minFactorIfDynamic for the known part. That
  // value must be a guaranteed minimum, not an estimate: the plan relies on
  // the known part as certain work under a dynamic loop.
  TripCountProduct &mul(IndexExpr factor, int64_t minFactorIfDynamic = 1) {
    if (factor.isLiteral())
      return mul(factor.getLiteral());
    ++dynSizeCount;
    return mul(minFactorIfDynamic);
  }

  // Multiply in another partly known count.
  TripCountProduct &mul(const TripCountProduct &other) {
    dynSizeCount += other.dynSizeCount;
    return mul(other.literalProduct);
  }

  // The known part: a lower bound, exact when getNumDyn() is 0.
  int64_t getLiteral() const { return literalProduct; }
  // How many dynamic sizes may make the count larger than getLiteral().
  int64_t getNumDyn() const { return dynSizeCount; }

  // Is the count at least `target`? YES on its literal part alone, MAYBE if
  // it has a dynamic factor, NO otherwise.
  AtLeast atLeast(int64_t target) const {
    if (literalProduct >= target)
      return AtLeast::YES;
    return dynSizeCount > 0 ? AtLeast::MAYBE : AtLeast::NO;
  }
};

// The work of one iteration of a body, in work units (see "Work units" in
// MachineModel.hpp), built by describing what the body does:
//
//   WorkMix()
//       .addScalar({{GenericOps::CompareGop, 1}, {GenericOps::MemGop, 3}})
//       .addSimd({{GenericOps::ArithmeticGop, 1}, {GenericOps::MemGop, 3}},
//           f32Type, rowLen)
//       .mul(numRows)
//
// Each op is priced by the target as it is added (instructions x price per
// instruction, MachineModel::getWorkPerInstruction), and the prices
// are summed. Memory accesses are ops too (MemGop, one per load or store
// instruction), and so are runtime calls (CallGop, one per call). The chain
// reads left to right: mul multiplies everything added before it, not what
// comes after, so a per-block overhead added after a mul is counted once.
//
// A WorkMix is a TripCountProduct, with no data of its own: assigning it to
// KrnlParallelCost::bodyCost keeps everything. Only a WorkMix has addScalar
// and addSimd, so a width or an entry count cannot be given work by mistake.
struct WorkMix : TripCountProduct {
  // No work yet.
  WorkMix() : TripCountProduct{.literalProduct = 0, .dynSizeCount = 0} {}

  // `count` runs of `mix` as scalar code: one instruction per op per run.
  WorkMix &addScalar(const GenOpMix &mix, int64_t count = 1);

  // `mix` applied to each of `len` elements of `type` in SIMD code: each op
  // issues ceil(len / VL) instructions, VL being its own vector length for
  // that type on the target (1 if the target does not vectorize it). `type`
  // may be a memref, tensor or vector type, standing for its element type.
  WorkMix &addSimd(const GenOpMix &mix, mlir::Type type, int64_t len);

  // Same, with a length that may be dynamic: if it is, it counts as
  // minLenIfDynamic elements (a guaranteed minimum, as for mul; 1 element is
  // one instruction of each op) plus one dynamic size.
  WorkMix &addSimd(const GenOpMix &mix, mlir::Type type, IndexExpr len,
      int64_t minLenIfDynamic = 1);

  // As TripCountProduct::mul, keeping the chain a WorkMix.
  WorkMix &mul(int64_t factor) {
    TripCountProduct::mul(factor);
    return *this;
  }
  WorkMix &mul(IndexExpr factor, int64_t minFactorIfDynamic = 1) {
    TripCountProduct::mul(factor, minFactorIfDynamic);
    return *this;
  }
};

// What only the call site knows. Kept apart from the plan's bounds: those say
// *which loop refs*, these say *how much work*. Neither indexes into the loop
// list. Sites state facts about their nest; the plan decides what to do with
// them.
//
// Hazard: this and the `exclusiveDims` parameter that follows it at every
// factory are both constructible from `{someInt}`, so a site passing exclusions
// while omitting the cost binds its exclusion list to the cost and compiles
// clean. Keep `cost` ahead of `exclusiveDims` and keep both labelled.
struct KrnlParallelCost {
  // This site's floor on the trip count worth a parallel region.
  int64_t minTripCount = 4;

  // Work of one iteration of the innermost level of the bounds handed to the
  // decision, including everything the body hides there (inner krnl or scf
  // loops, SIMD spans, memcpy), in work units (MachineModel.hpp).
  // Never a number written at the site: describe the body as a WorkMix and let
  // the target price it. A scalar gather is a scalar mix of its index clamp,
  // its address arithmetic and its loads and stores. A SIMD elementwise row is
  // a simd mix of the op and a load or store per array, over the row's length.
  // A memcpy is one scalar call plus a simd load and store over the values it
  // copies.
  //
  // A size the body hides goes in as a simd length or with mul: if dynamic, it
  // counts as a dynamic size of the work, and the plan gives it the benefit of
  // the doubt, as it does for a dynamic size of its own bounds.
  //
  // Read by the collapse growth guard and the index-recovery ratio (is the
  // body big enough to hide an integer divide?) and by the fork-cost test
  // (does one entry do at least forkCost of work?). Under-declaring stops a
  // group from growing, which can pick an answer worse than no collapse, and
  // drops regions that would pay; over-declaring places regions that do not.
  // Any site whose iteration hides a loop, a memcpy or a SIMD span must count
  // it. It cannot be inferred: the body is not built yet.
  //
  // Left unset (nullopt), the site has not estimated its work, which is not
  // the same as work with a dynamic size: the plan then counts 1 unit per
  // iteration (for the growth guard, the index-recovery ratio and a region
  // under a dynamic loop), and a region entered a known number of times skips
  // the per-entry fork cost check. Once declared, each entry must repay its
  // fork cost (work per thread per entry >= forkCost). Collapse-eligible sites
  // must declare it (asserted by their constructor).
  // On z17 at 4 threads, an f32 stream of simple elementwise ops (~1.75 per
  // value for a unary op, ~2.5 for a binary one: per vector of 4, the op and
  // a vector load or store per array at 3 each) then needs ~8,500 to 12,000
  // values.
  //
  // This also covers a region entered repeatedly by a loop around the nest
  // that the site does not hand over: with its work declared, each entry must
  // repay its fork cost, however many entries there are.
  std::optional<TripCountProduct> bodyCost;
};

// What the decision procedure concluded: no parallelism, one level, or a group
// of adjacent levels to be collapsed into a single region.
struct KrnlParallelDecision {
  // No parallel region.
  KrnlParallelDecision() = default;
  // Levels [firstDim, firstDim + numDims); a single level by default.
  explicit KrnlParallelDecision(int64_t firstDim, int64_t numDims = 1)
      : firstDim(firstDim), numDims(numDims) {}

  // NO_PAR_FOUND <=> !hasParallel(); otherwise the level, or a group's
  // outermost level.
  int64_t firstDim = NO_PAR_FOUND;
  // 0 none, 1 a single level (no collapse), >1 a collapsed group.
  int64_t numDims = 0;
  bool hasParallel() const { return numDims > 0; }
  bool isCollapse() const { return numDims > 1; }
};

// Everything a site knows about *which* loops a parallel decision may range
// over, plus the two entry points that act on it. Every site builds one, so the
// decision is always made through the same object.
//
// It also carries the optimized-loop list from the decision to the krnl.iterate
// that consumes it: krnl.parallel is a label on an existing ref, but
// krnl.collapse *substitutes* refs, so a site that may collapse must hand
// optimizedLoopDef() to its iterate.
class KrnlParallelPlan {
public:
  // Collapse-eligible when enableCollapse is set; otherwise exactly a
  // noCollapse plan. Everything a site declares arrives here in one statement:
  // which loop refs, which levels may be searched, which may be collapsed,
  // which are excluded, and how much work there is. Only the iteration bounds
  // stay a call argument, since a site that merely asks may pass bounds for a
  // loop it never defined.
  //
  // For every constructor, first dim is max-ed with 0 and last dim min-ed with
  // the size of the bounds, so the search window is always valid.
  //
  // `cost` has no default here while the factories below keep theirs. At a
  // noCollapse or noLoopRefs site, bodyCost is read only by the fork-cost
  // test. At a collapse-eligible site it is always read, and leaving it
  // unestimated can produce an answer worse than no collapse (see
  // KrnlParallelCost), so this constructor asserts that it is set. Write it
  // with designated initializers, as the collapse sites do; that also makes a
  // stray `{someInt}` in this slot visible.
  KrnlParallelPlan(mlir::ValueRange loopDef, bool enableCollapse,
      int64_t parFirstInclusiveDim, int64_t parLastExclusiveDim,
      int64_t collapseLastExclusiveDim, KrnlParallelCost cost,
      mlir::ArrayRef<int64_t> exclusiveDims = {});

  // *Never* collapse-eligible, whatever the flag says: blocked or permuted
  // refs, iterArgs, or a decision made over a subset of the iterate's loops.
  // Named so the set of sites not yet migrated is greppable. Still takes the
  // search window and exclusions, since the single-level search runs
  // regardless.
  //
  // The window has no default here or below: which levels a site may
  // parallelize is a statement about that nest, not something to inherit.
  static KrnlParallelPlan noCollapse(mlir::ValueRange loopDef,
      int64_t parFirstInclusiveDim, int64_t parLastExclusiveDim,
      KrnlParallelCost cost = {}, mlir::ArrayRef<int64_t> exclusiveDims = {});

  // For a site that asks the question but emits its own parallelism through
  // forLoopIE/forLoopsIE's useParallel flag, and so has no krnl.iterate
  // optimized-loop list at all. No refs to collapse, hence never
  // collapse-eligible. Use with findParallelDim; tryCreateParallel has nothing
  // to emit onto.
  static KrnlParallelPlan noLoopRefs(int64_t parFirstInclusiveDim,
      int64_t parLastExclusiveDim, KrnlParallelCost cost = {},
      mlir::ArrayRef<int64_t> exclusiveDims = {});

  // Asserts that a plan which emitted a krnl.collapse was actually consumed. A
  // collapse absent from every iterate's optimized-loop list is never gathered,
  // so it never runs, and nothing downstream can see that.
  ~KrnlParallelPlan();

  //===--------------------------------------------------------------------===//
  // The two entry points.

  // Ask only: "is a region here worth it, and over which level?" Returns the
  // level or NO_PAR_FOUND. Emits nothing, mutates nothing.
  //
  // Single-level even on a collapse-eligible plan: the sites that ask hand the
  // answer to forLoopIE/forLoopsIE's useParallel, which parallelizes one level
  // and cannot express a collapsed iteration space, and several size per-thread
  // buffers off it.
  //
  // innermostStep: the innermost level runs from its lower bound (which must
  // then be a literal 0) to its upper bound by this step, as in forLoopIE, so
  // it is counted in steps of that many: bodyCost is the work of one step
  // (one SIMD iteration, one stick, ...).
  int64_t findParallelDim(mlir::Operation *op, std::string msg,
      mlir::ArrayRef<IndexExpr> lbs, mlir::ArrayRef<IndexExpr> ubs,
      int64_t innermostStep = 1) const;

  // Decide and emit: a krnl.collapse when the decision is a group, then the
  // krnl.parallel. Returns the level, or NO_PAR_FOUND having emitted nothing.
  // Substitutes any collapsed ref into this plan's loop list, so the following
  // krnl.iterate must be handed optimizedLoopDef().
  //
  // Needs no rank guard at the call site: a rank-0 nest answers NO_PAR_FOUND,
  // and a parLastExclusiveDim wider than this plan's refs is lowered to what
  // the refs support.
  int64_t tryCreateParallel(const onnx_mlir::KrnlBuilder &createKrnl,
      mlir::Operation *op, std::string msg, mlir::ArrayRef<IndexExpr> lbs,
      mlir::ArrayRef<IndexExpr> ubs);

  // The optimized-loop list, to be passed to whatever builds the krnl.iterate.
  // Reading it marks the plan consumed.
  mlir::ValueRange optimizedLoopDef() const;

  int64_t getNumLoopRefs() const { return optLoopDef.size(); }

private:
  // Apply a decision to the loop list and return the ref to parallelize: the
  // level itself for a single-level decision, or the result of a krnl.collapse
  // replacing the group's entries. A group of one is the identity, emitting
  // nothing.
  mlir::Value collapseIfNeeded(
      const onnx_mlir::KrnlBuilder &createKrnl, KrnlParallelDecision decision);

  KrnlParallelPlan(mlir::ValueRange loopDef, int64_t parFirstInclusiveDim,
      int64_t parLastExclusiveDim, int64_t collapseLastExclusiveDim,
      KrnlParallelCost cost, mlir::ArrayRef<int64_t> exclusiveDims);

  llvm::SmallVector<mlir::Value, 6> optLoopDef;
  int64_t parFirstInclusiveDim;
  int64_t parLastExclusiveDim;
  int64_t collapseLastExclusiveDim; // NO_COLLAPSE_CLAIM if not eligible.
  KrnlParallelCost cost;
  llvm::SmallVector<int64_t, 2> exclusiveDims;
  bool collapsed = false;
  mutable bool consumed = false;
  // Set only by the noLoopRefs factory, so that tryCreateParallel can reject
  // such a plan while still tolerating a rank-0 one, whose empty optLoopDef is
  // an answer rather than a mistake.
  bool noLoopRefsByDesign = false;
};

} // namespace onnx_mlir
#endif
