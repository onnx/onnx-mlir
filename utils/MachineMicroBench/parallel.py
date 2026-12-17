#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

##################### parallel.py ##############################################
#
# Copyright 2026 The IBM Research Authors.
#
################################################################################
#
# The parallel model of a target (its ParallelModel subclass, e.g.
# Z17ParallelModel in src/MachineModel/ParallelModel.cpp), and a check of the
# decisions onnx-mlir makes with it.
#
#   python3 parallel.py fork  [--threads 8]
#   python3 parallel.py check [--threads 4] [--op LIST] [--maccel NNPA]
#
# fork: kernels.c at each thread count: the cost of entering a region, in work
#   units (forkCost), and the whole-buffer copies a parallel copy speeds up
#   (memcpyMinParallelBytes, memcpyChunkBytes). Prints the subclass's
#   constructor.
#
# check: the site patterns of models.py at S x 64 values, S = 4 to 1024 (about
#   the fork-cost threshold), each compiled three ways by the same onnx-mlir
#   and timed: "on" (--parallel=<n>, the target's tuning), "off" (also
#   --parallel-fork-cost-static=false: a static region is placed by its trip
#   counts only) and "seq" (no -parallel, on one core). Good tuning makes "on"
#   about as fast as the faster of the other two.
#
################################################################################

import argparse
import collections
import os
import sys

sys.dont_write_bytecode = True  # No __pycache__ next to the scripts.
import common  # noqa: E402
import models  # noqa: E402

SIZES = [4, 8, 16, 32, 64, 128, 256, 512, 1024]
GAIN = 0.8  # A parallel copy must take at most this much of the sequential time.
# ParallelModel fields no script measures, at the value every target uses.
NOT_MEASURED = {"minParTripCountFloor": "0", "minAmortWork": "32", "maxForkCount": "2"}


def memcpy_gate(k):
    """Return (table lines, (gate, chunk)) of the parallel whole-buffer copy."""
    # gate: the smallest size from which a parallel copy takes at most GAIN of
    # the sequential time at every larger size; chunk: the smallest one within
    # 5% of the best over those sizes.
    seq = k["memcpy_seq"]
    par = {
        int(n.rsplit("_", 1)[1]): t for n, t in k.items() if n.startswith("memcpy_par_")
    }
    ratio = {c: {b: t[b] / seq[b] for b in t} for c, t in par.items()}
    lines = ["  size     sequential us   parallel / sequential, by chunk"]
    lines.append(" " * 26 + "".join(f"{c >> 10:>7d} KB" for c in ratio))
    for b in seq:
        cells = "".join(
            f"{r[b]:10.2f}" if b in r else f"{'-':>10s}" for r in ratio.values()
        )
        lines.append(f"  {b >> 10:5d} KB {seq[b] / 1e3:14.1f}  {cells}")
    best = {}  # size -> the best ratio over the chunks measured at it
    for r in ratio.values():
        for b, v in r.items():
            best[b] = min(best.get(b, v), v)
    sizes = sorted(best)
    gate = next(
        (b for i, b in enumerate(sizes) if max(best[s] for s in sizes[i:]) <= GAIN),
        None,
    )
    if gate is None:
        return lines, (None, None)
    total = {
        c: sum(r[b] for b in sizes if b >= gate) for c, r in ratio.items() if gate in r
    }
    chunk = min(c for c in total if total[c] <= 1.05 * min(total.values()))
    return lines, (gate, chunk)


def kib(b):
    """A byte count as ParallelModel.cpp writes it, e.g. 256 << 10."""
    return f"{b >> 20} << 20" if b % (1 << 20) == 0 else f"{b >> 10} << 10"


def fork(args, out, cpus):
    """Measure region entry and parallel copies; print the ParallelModel constructor."""
    exe = common.build_kernels(out)
    runs = {n: common.run_kernels(exe, n, cpus, out) for n in args.counts}
    # The unit of cost.py's prices, when given, so that forkCost and the prices
    # are in the same unit; else the one measured here.
    unit = args.unit or runs[min(runs)]["unit"][0]
    source = "--unit, from cost.py" if args.unit else "measured here"
    lines = [
        f"work unit: one simple SIMD instruction = {unit:.4f} ns ({source})",
        "",
        "  threads  region ns  forkCost",
    ]
    for n, k in runs.items():
        lines.append(
            f"  {n:7d} {k['empty_region'][n]:10.0f} {k['empty_region'][n] / unit:9.0f}"
        )
    gates = {}
    for n, k in runs.items():
        if n > 1:
            table, gates[n] = memcpy_gate(k)
            lines += [f"\nwhole-buffer copy on {n} threads:"] + table

    t = min(runs, key=lambda n: abs(n - args.expected_threads))
    ns = runs[t]["empty_region"][t]
    gate, chunk = gates.get(t, (None, None))
    name, _, now = common.target(args.march, out)

    # The constructor, ready to paste: measured fields from this run, the
    # others at the values every measured target uses.
    entry = [
        (f, v, f"not measured: {v} on every target") for f, v in NOT_MEASURED.items()
    ]
    entry += [
        ("forkCost", str(int(float(f"{ns / unit:.2g}"))), f"measured: {ns:.0f} ns / {unit:.4f} ns"),
        ("expectedThreads", str(t), "the deployments' usual thread count"),
        ("forkCostStatic", "true", "true on a measured target"),
        ("memcpyMinParallelBytes", kib(gate) if gate else "64 << 20", "measured" if gate else "no size gained: keep it large"),
        ("memcpyChunkBytes", kib(chunk) if chunk else "1 << 20", "measured" if chunk else "unused"),
    ]  # fmt: skip
    cls = f"{common.class_prefix(name, common.PARALLEL_CLASS)}ParallelModel"
    lines.append(
        f"\nParallelModel.cpp, for {name or 'the target of -march=' + args.march}"
        f" (forkCost is measured at expectedThreads = {t}):"
    )
    lines.append(f"{cls}::{cls}() {{")
    for field, value, why in entry:
        # The target's current value, where the debug line gives one.
        current = now.get("fork-cost-static" if field == "forkCostStatic" else field)
        why += f" (now {current})" if current else ""
        lines.append(f"  {field + ' = ' + value + ';':38s} // {why}")
    lines.append("}")
    common.write_summary(out, lines)


def check(args, out, cpus):
    """Time the site patterns built on, off and seq, at every size."""
    counts = [n for n in args.counts if n > 1]  # --parallel=1 is not a count.
    maccel = f" -maccel={args.maccel}" if args.maccel else ""
    nnpa = args.maccel.upper() == "NNPA"
    default = ["abs", "erf"] + [
        n for n, q in models.PATTERNS.items() if not q.gop and (nnpa or not q.nnpa)
    ]
    names = models.select(args.op, default)
    base = f"-O3 -march={args.march}{maccel}"
    times, plans = {}, {}  # (S, build, threads) -> pattern -> us, decisions
    for S in SIZES:
        text, values = models.build(names, S, common.COPIES)
        model = os.path.join(out, f"model-{S}.mlir")
        with open(model, "w") as f:
            f.write(text)
        builds = [("seq", 1, base)]
        for n in counts:
            par = f"{base} --parallel={n} -opt-report=Parallel"
            builds += [
                ("on", n, par),
                ("off", n, f"{par} --parallel-fork-cost-static=false"),
            ]
        for build, n, opts in builds:
            print(f"S = {S}: {build}, {n} threads")
            logs = common.run_model(
                model, values, os.path.join(out, f"{S}-{build}-{n}"), opts, n, cpus
            )
            if logs:
                compile_log, run_log = logs
                times[S, build, n] = common.pattern_times(run_log, common.COPIES)
                plan = collections.defaultdict(set)
                for r in common.report(compile_log, "par"):  # None for seq.
                    plan[r[0]].add(r[1:])
                plans[S, build, n] = plan

    def us(S, build, n, p):
        """A time of the table, "-" if its run failed."""
        t = times.get((S, build, n), {}).get(p)
        return "-" if t is None else f"{t:.1f}"

    name, vector, _ = common.target(args.march, out)
    lines = [
        common.describe_target(args.march, name, vector),
        "us per pattern: off / on / seq; * where on and off place a region differently."
        "\nGood: on is no slower than off at a *, and about seq or faster elsewhere.",
    ]
    for n in counts:
        lines.append(
            f"\n{n} threads\n  {'pattern':13s}"
            + "".join(f"{'S=' + str(S):>19s}" for S in SIZES)
        )
        for p in names:
            cells = ""
            for S in SIZES:
                on, off = (plans.get((S, b, n), {}).get(p) for b in ("on", "off"))
                cell = "/".join(
                    us(S, b, m, p) for b, m in (("off", n), ("on", n), ("seq", 1))
                )
                cells += f"{cell + ('*' if on != off else ' '):>19s}"
            lines.append(f"  {p:13s}{cells}")
    common.write_summary(out, lines)


def main():
    """Parse the options and run fork or check."""
    p = argparse.ArgumentParser(
        description="Measure and check a target's parallel tuning."
    )
    p.add_argument("command", choices=["fork", "check"])
    p.add_argument(
        "--threads",
        help="Thread counts, e.g. 1,2,4,8 (default: fork, 1,2,4,8; check, the"
        " expected threads).",
    )
    p.add_argument(
        "--expected-threads",
        type=int,
        default=4,
        help="Threads the target's decisions assume (ParallelModel::expectedThreads; default 4).",
    )
    p.add_argument(
        "--unit",
        type=float,
        help="fork: the work unit in ns, as cost.py prints it, so that forkCost is"
        " in the unit of the prices (default: measured by fork itself).",
    )
    p.add_argument(
        "--op",
        help="check: patterns (default: abs, erf and the sites; python3 models.py lists them).",
    )
    p.add_argument(
        "--maccel",
        default="",
        help="check: accelerator, e.g. NNPA (adds the NNPA sites).",
    )
    common.add_common_args(p)
    args = p.parse_args()
    default = "1,2,4,8" if args.command == "fork" else str(args.expected_threads)
    args.counts = sorted(int(n) for n in (args.threads or default).split(","))
    out, cpus = common.out_dir(args, f"parallel-{args.command}"), common.cpus(args)
    (fork if args.command == "fork" else check)(args, out, cpus)


if __name__ == "__main__":
    main()
