#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

##################### cost.py ##################################################
#
# Copyright 2026 The IBM Research Authors.
#
################################################################################
#
# The op prices of a target (the workPerInstruction function of its
# kMachineTargets entry, src/Dialect/Mlir/MachineModel.hpp): the work of one
# instruction of each generic op, in work units, a unit being one simple
# instruction on this machine. On one pinned core:
#
# - kernels.c: the work unit, and the cost of a memcpy call (CallGop).
# - One model with every price pattern (models.py), compiled without -parallel
#   and on the CPU only (with -maccel=NNPA many of these ops would run on the
#   NNPA). A pattern applies one op to each value. Its time per value, times
#   the vector length if onnx-mlir vectorized it (-opt-report=Simd), is the
#   work of one instruction of the op plus its loads and store. A load or
#   store (MemGop) is priced from Add, whose op costs 1 unit by definition.
#
#   python3 cost.py [--op LIST] [--march native] [--vector-bytes 16]
#
################################################################################

import argparse
import os
import sys

sys.dont_write_bytecode = True  # No __pycache__ next to the scripts.
import common  # noqa: E402
import models  # noqa: E402

S, COPIES = 4096, 8  # 1 MB per tensor: well above the profile's 1 us, in L2.


def price(x):
    """One significant digit, as the model keeps its prices; at least 1."""
    return 1 if x < 1.5 else int(round(x, 1 - len(str(int(x)))))


def call_ns(calls):
    """The cost of a call alone: the intercept of a line fit of ns over floats."""
    mx, my = sum(calls) / len(calls), sum(calls.values()) / len(calls)
    slope = sum((f - mx) * (t - my) for f, t in calls.items())
    slope /= sum((f - mx) ** 2 for f in calls)
    return my - slope * mx


def main():
    """Measure the anchors and price patterns; print the price table."""
    p = argparse.ArgumentParser(description="Measure a target's op prices.")
    p.add_argument(
        "--op", help="Price patterns (default: all; python3 models.py lists them)."
    )
    p.add_argument(
        "--vector-bytes",
        type=int,
        default=16,
        help="Bytes of the SIMD registers onnx-mlir uses (default 16: z, Neon, SSE);"
        " the Simd report gives the unrolled vector length instead.",
    )
    common.add_common_args(p)
    args = p.parse_args()
    names = models.select(args.op, [n for n, q in models.PATTERNS.items() if q.gop])
    names = ["add"] + [n for n in names if n != "add"]  # Add prices MemGop.
    out, cpus = common.out_dir(args, "cost"), common.cpus(args)

    k = common.run_kernels(common.build_kernels(out), 1, cpus, out)
    unit = k["unit"][0]
    lines = [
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
        vl = args.vector_bytes // q.bytes if name in simd else 1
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
    if "RemGop" in prices:  # The same integer divide.
        prices["CeilDivGop"] = prices["FloorDivGop"] = prices["RemGop"]

    # The cases of a price function (like z17WorkPerInstruction), equal prices
    # grouped. ArithmeticGop is 1 by definition; ops not listed keep the values
    # of the function copied.
    lines.append(
        f"\nprice function cases for {common.target(args.march, out)[0] or 'this target'}"
        " (one price per op; MemGop: the vector load or store, also used for a"
        " scalar one):"
    )
    prices["ArithmeticGop"] = 1
    for value in sorted(set(prices.values()), reverse=True):
        ops = sorted(g for g, v in prices.items() if v == value)
        lines += [f"  case GenericOps::{g}:" for g in ops] + [f"    return {value};"]
    common.write_summary(out, lines)


if __name__ == "__main__":
    main()
