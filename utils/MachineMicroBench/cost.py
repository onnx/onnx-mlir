#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

##################### cost.py ##################################################
#
# Copyright 2026 The IBM Research Authors.
#
################################################################################
#
# The op prices of a target's cost model (src/MachineModel/CostModel.cpp: the
# price function its CostModel subclass returns from getWorkPerInstruction,
# e.g. z17WorkPerInstruction for Z17CostModel): the work of one instruction of
# each generic op, in work units, a unit being one simple instruction on this
# machine. On one pinned core:
#
# - kernels.c: the work unit, and the cost of a memcpy call (CallGop).
# - One model with every price pattern (models.py), compiled without -parallel
#   and on the CPU only (with -maccel=NNPA many of these ops would run on the
#   NNPA). A pattern applies one op to each value. Its time per value, times
#   the vector length if onnx-mlir vectorized it (-opt-report=Simd), is the
#   work of one instruction of the op plus its loads and store. A load or
#   store (MemGop) is priced from Add, whose op costs 1 unit by definition.
#
# Prints the whole price function, ready to paste.
#
#   python3 cost.py [--op LIST] [--march native] [--vector-bytes N]
#
################################################################################

import argparse
import os
import re
import sys

sys.dont_write_bytecode = True  # No __pycache__ next to the scripts.
import common  # noqa: E402
import models  # noqa: E402

S, COPIES = 4096, 8  # 1 MB per tensor: well above the profile's 1 us, in L2.

# SIMD register bytes of each vector model (VectorModel::getName), "none" for
# no SIMD.
VECTOR_BYTES = {
    "z-vector": 16,
    "arm64-neon": 16,
    "x86-sse4.2": 16,
    "x86-avx2": 32,
    "none": 0,
}
# Generic ops no pattern measures, and the price they get: simple ops 1, the
# across-vector reductions 4 (the estimate of every table), metrics 0.
ACROSS, METRICS = ("MinMaxAcrossGop", "SumAcrossGop"), (
    "LastGop",
    "EstimatedVectorRegisterPressure",
)


def price(x):
    """One significant digit, as the model keeps its prices; at least 1."""
    return 1 if x < 1.5 else int(round(x, 1 - len(str(int(x)))))


def call_ns(calls):
    """The cost of a call alone: the intercept of a line fit of ns over floats."""
    mx, my = sum(calls) / len(calls), sum(calls.values()) / len(calls)
    slope = sum((f - mx) * (t - my) for f, t in calls.items())
    slope /= sum((f - mx) ** 2 for f in calls)
    return my - slope * mx


def generic_ops():
    """The enumerators of GenericOps, from GenericOps.hpp in this checkout."""
    path = os.path.join(
        common.HERE, "..", "..", "src", "MachineModel", "GenericOps.hpp"
    )
    if not os.path.exists(path):
        return []
    text = open(path).read()
    body = text[
        text.index("enum class GenericOps {") : text.index(
            "};", text.index("enum class GenericOps")
        )
    ]
    return re.findall(r"^\s*(\w+),", body, re.M)


def price_function(name, prices, unit):
    """The price function of the measured prices, as CostModel.cpp writes it."""
    # Every enumerator listed, equal prices grouped, no default (a new
    # GenericOps value must be priced). Ops no pattern measures get the values
    # every table gives them; the integer divides share RemGop's price.
    measured = sorted(prices)
    every = dict(prices, ArithmeticGop=1)
    for gop in generic_ops():
        if gop not in every:
            if gop in ("CeilDivGop", "FloorDivGop") and "RemGop" in prices:
                every[gop] = prices["RemGop"]
            else:
                every[gop] = 0 if gop in METRICS else 4 if gop in ACROSS else 1
    mem = every.pop("MemGop")
    metrics = [g for g in METRICS if every.pop(g, None) is not None]
    fn = common.class_prefix(name)
    fn = fn[0].lower() + fn[1:] + "WorkPerInstruction"
    lines = [
        f"\nCostModel.cpp, for {name or 'this target'} ({common.class_prefix(name)}CostModel::getWorkPerInstruction returns it):",
        f"// Measured with utils/MachineMicroBench/cost.py at {unit:.4f} ns per work unit:",
        f"// {', '.join(g for g in measured)}.",
        "// The others are not measured: simple ops 1, across-vector reductions 4,",
        "// CeilDivGop and FloorDivGop at RemGop's price.",
        f"constexpr int64_t {fn}(GenericOps gop, bool isVector) {{",
        "  switch (gop) {",
    ]
    for value in sorted(set(every.values()), reverse=True):
        ops = sorted(g for g, v in every.items() if v == value)
        lines += [f"  case GenericOps::{g}:" for g in ops] + [f"    return {value};"]
    lines += [
        "  case GenericOps::MemGop:",
        f"    return isVector ? {mem} : {mem}; // A load or a store; scalar: not measured.",
    ]
    if metrics:
        lines += [f"  case GenericOps::{g}:" for g in metrics]
        lines += ["    return 0; // Metrics, not operations."]
    lines += [
        "  }",
        "  return 0; // Unreachable: every enumerator is listed above.",
        "}",
    ]
    return lines


def main():
    """Measure the anchors and price patterns; print the price table."""
    p = argparse.ArgumentParser(description="Measure a target's op prices.")
    p.add_argument(
        "--op", help="Price patterns (default: all; python3 models.py lists them)."
    )
    p.add_argument(
        "--vector-bytes",
        type=int,
        help="Bytes of the SIMD registers onnx-mlir uses (default: those of the"
        " vector model -march selects, else 16); the Simd report gives the"
        " unrolled vector length instead.",
    )
    common.add_common_args(p)
    args = p.parse_args()
    names = models.select(args.op, [n for n, q in models.PATTERNS.items() if q.gop])
    names = ["add"] + [n for n in names if n != "add"]  # Add prices MemGop.
    out, cpus = common.out_dir(args, "cost"), common.cpus(args)

    target, vector, _ = common.target(args.march, out)
    vector_bytes = args.vector_bytes or VECTOR_BYTES.get(vector, 16)
    k = common.run_kernels(common.build_kernels(out), 1, cpus, out)
    unit = k["unit"][0]
    lines = [
        common.describe_target(args.march, out) + f", {vector_bytes}-byte SIMD",
        f"work unit: one simple SIMD instruction = {unit:.4f} ns",
        f"CallGop: one memcpy call = {call_ns(k['memcpy_call']) / unit:.1f} units",
    ]

    text, values = models.build(names, S, COPIES)
    model = os.path.join(out, "model.mlir")
    with open(model, "w") as f:
        f.write(text)
    logs = common.run_model(
        model,
        values,
        os.path.join(out, "run"),
        f"-O3 -march={args.march} -opt-report=Simd",
        1,
        cpus,
    )
    if not logs:
        common.fail("the model run failed")
    times = common.pattern_times(logs[1], COPIES)
    simd = {r[0] for r in common.report(logs[0], "simd") if r[3] > 1}

    def per_instruction(name):
        """(vector length, units per instruction with its loads and store)."""
        q = models.PATTERNS[name]
        vl = max(vector_bytes // q.bytes, 1) if name in simd else 1
        return vl, times[name] * 1e3 / (64 * S) / unit * vl

    vl, add = per_instruction("add")
    mem = (add - 1) / 3  # Two loads, the add and a store.
    lines.append(f"MemGop: one load or store = {mem:.1f} units (from add, VL {vl})")
    lines.append(
        f"\nprices, from one op per value over {64 * S} values; a scalar load or"
        "\nstore (VL 1) is taken to cost what a vector one does"
    )
    lines.append(f"  {'pattern':8s} {'generic op':18s}  VL  units/instr  price")
    prices = {"MemGop": price(mem), "CallGop": price(call_ns(k["memcpy_call"]) / unit)}
    for name in names:
        q = models.PATTERNS[name]
        if name not in times:
            lines.append(f"  {name:8s} {q.gop:18s}  (no time in the profile)")
            continue
        vl, work = per_instruction(name)
        op = work - (q.loads + 1) * mem
        lines.append(f"  {name:8s} {q.gop:18s} {vl:3d} {op:12.1f} {price(op):6d}")
        prices[q.gop] = price(op)
    lines += price_function(target, prices, unit)
    common.write_summary(out, lines)


if __name__ == "__main__":
    main()
