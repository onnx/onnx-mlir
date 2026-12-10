# SPDX-License-Identifier: Apache-2.0

##################### common.py ################################################
#
# Copyright 2026 The IBM Research Authors.
#
################################################################################
#
# Shared by cost.py and parallel.py: options, pinning one thread per core,
# building and running kernels.c, compiling and running a model with
# RunONNXModel.py, and reading the logs it writes.
#
################################################################################

import collections
import datetime
import os
import platform
import re
import shutil
import subprocess
import sys

import models

HERE = os.path.dirname(os.path.abspath(__file__))
ITERATIONS = 30  # Measured runs of each model, after one warmup run.
COPIES = 8  # Copies of each pattern in a model.


def fail(msg):
    sys.exit(f"error: {msg}")


def add_common_args(parser):
    """Add the options cost.py and parallel.py share."""
    parser.add_argument(
        "--march",
        default="native",
        help="onnx-mlir -march, which selects the target whose model is used"
        " (default: native).",
    )
    parser.add_argument(
        "--cpus",
        help="CPUs for the threads, in fill order, e.g. 0,2,4,6 (default: the"
        " first CPU of each core, from lscpu; none on macOS).",
    )
    parser.add_argument(
        "--out", help="Results directory (default: results/<tool>-<date>)."
    )


def out_dir(args, tool):
    """Create and return the results directory (--out, or a dated default)."""
    d = args.out or f"results/{tool}-{datetime.datetime.now():%Y%m%d-%H%M}"
    os.makedirs(d, exist_ok=True)
    return os.path.abspath(d)


def write_summary(out, lines):
    text = "\n".join(lines)
    with open(os.path.join(out, "summary.txt"), "w") as f:
        f.write(text + "\n")
    print(text)


def run(cmd, log, env=None):
    """Run cmd with its output in `log`; return whether it succeeded."""
    with open(log, "w") as f:
        ok = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    return ok.returncode == 0


################################################################################
# Pinning: thread i on cpus[i], one per core.


def cpus(args):
    """CPUs to pin threads to, one per core (--cpus, else lscpu); prints them."""
    if args.cpus:
        cpu_list, source = [int(c) for c in args.cpus.split(",")], "--cpus"
    elif shutil.which("lscpu"):
        first = {}  # core -> its first CPU
        out = subprocess.run(["lscpu", "-p=CPU,CORE"], capture_output=True, text=True)
        for line in out.stdout.splitlines():
            if not line.startswith("#"):
                cpu, core = line.split(",")[:2]
                first.setdefault(int(core or cpu), int(cpu))
        cpu_list, source = [first[c] for c in sorted(first)], "first CPU of each core"
    else:
        print("threads: not pinned (no lscpu)")
        return []
    print(f"threads 0, 1, ... on CPUs {' '.join(map(str, cpu_list))} ({source})")
    return cpu_list


def pinned(cmd, n, cpu_list):
    """Return (cmd, env) that run cmd on n threads, thread i on cpu_list[i]."""
    env = dict(os.environ, OMP_NUM_THREADS=str(n))
    if n > len(cpu_list):
        if cpu_list:
            fail(f"{n} threads but {len(cpu_list)} cores (see --cpus)")
        return cmd, env
    use = cpu_list[:n]
    env["OMP_PLACES"] = ",".join(f"{{{c}}}" for c in use)
    env["OMP_PROC_BIND"] = "close"
    # OMP_PLACES binds OpenMP's threads; taskset also binds a model built
    # without -parallel, which has no OpenMP runtime.
    if shutil.which("taskset"):
        cmd = ["taskset", "-c", ",".join(map(str, use))] + cmd
    return cmd, env


################################################################################
# kernels.c


def onnx_mlir_home():
    """The onnx-mlir build, $ONNX_MLIR_HOME, which RunONNXModel.py needs too."""
    home = os.environ.get("ONNX_MLIR_HOME")
    if not home:
        fail("set ONNX_MLIR_HOME to the onnx-mlir build (e.g. build/Release)")
    return home


def build_kernels(out):
    """Build kernels.c in `out`, linked with onnx-mlir's OpenMP runtime."""
    cc = os.environ.get("CC") or shutil.which("clang") or shutil.which("gcc")
    lib = os.path.join(onnx_mlir_home(), "lib", "libompruntime.a")
    if not cc or not os.path.exists(lib):
        fail(f"need a C compiler ($CC, clang or gcc) and {lib}")
    exe, log = os.path.join(out, "kernels"), os.path.join(out, "kernels.build.log")
    src = os.path.join(HERE, "kernels.c")
    # For this machine's SIMD: without it, IBM Z compilers default to an arch
    # without vector registers, and the work unit comes out ~50x too slow.
    # Apple clang's default CPU already has Neon.
    native = {"s390x": ["-march=native"], "x86_64": ["-march=native"]}.get(
        platform.machine(), [] if platform.system() == "Darwin" else ["-mcpu=native"]
    )
    # Compiled with OpenMP, linked without it: libompruntime is the runtime (it
    # also has the GOMP_* entry points of gcc's code). Apple clang accepts
    # OpenMP only through -Xclang.
    for omp in (["-fopenmp"], ["-Xclang", "-fopenmp"]):
        if run([cc, "-O2", *native, *omp, "-c", src, "-o", exe + ".o"], log):
            break
    else:
        fail(f"cannot compile kernels.c, see {log}")
    libs = [lib, "-lpthread", "-lm"] + (
        ["-ldl"] if platform.system() == "Linux" else []
    )
    if not run([cc, exe + ".o", *libs, "-o", exe], log):
        fail(f"cannot link kernels.c, see {log}")
    return exe


def run_kernels(exe, n, cpu_list, out):
    """Run kernels.c on n threads; return its results as name -> {param: ns}."""
    log = os.path.join(out, f"kernels-{n}.txt")
    cmd, env = pinned([exe], n, cpu_list)
    if not run(cmd, log, env):
        fail(f"kernels failed, see {log}")
    res = collections.defaultdict(dict)
    for line in open(log):
        name, param, ns = line.split(",")
        res[name][int(param)] = float(ns)
    return res


################################################################################
# Models.


def run_model(model, input_values, run_dir, opts, n, cpu_list):
    """Compile a .mlir model unpinned, then run and profile it on n pinned threads."""
    # Returns (compile log, run log), or None if a step fails. The compiled
    # model is cached in run_dir/cache, so a rerun only runs it.
    script = shutil.which("RunONNXModel.py") or os.path.join(
        HERE, "..", "RunONNXModel.py"
    )
    cache = os.path.join(run_dir, "cache")
    compile_log = os.path.join(run_dir, "compile.log")
    run_log = os.path.join(run_dir, "run.log")
    os.makedirs(run_dir, exist_ok=True)
    profile = "ZHigh" if "-maccel=NNPA" in opts else "Onnx"
    base = [sys.executable, script, "-m", model, "-c", f"{opts} -profile-ir={profile}"]
    base += ["--cache-model", cache]
    env = dict(os.environ, ONNX_MLIR_HOME=onnx_mlir_home())
    # Compiled first and unpinned: on every core, and away from the timed runs.
    if not os.path.exists(os.path.join(cache, "model.so")):
        cmd = base + ["-C", "--write-compile-log", compile_log]
        if not run(cmd, os.path.join(run_dir, "compile.out"), env):
            print(f"  FAILED to compile, see {run_dir}")
            return None
    # --report: make-report.py's average time of each node (-l 3), after the
    # warmup run and without its small-op cutoff (-m 0), in the run log.
    cmd, env = pinned(
        base + [
            "--input-value", input_values,
            "--write-runtime-log", os.path.join(run_dir, "runtime.log"),
            "--report=-l 3 -u us -m 0",
            "-w", "1", "-n", str(ITERATIONS),
        ],
        n,
        cpu_list,
    )  # fmt: skip
    env["ONNX_MLIR_HOME"] = onnx_mlir_home()
    if not run(cmd, run_log, env):
        print(f"  FAILED, see {run_log}")
        return None
    return compile_log, run_log


def target(march, out):
    """The machine model -march selects: its name, vector model and parallel values."""
    # From the line MachineModel::create prints with --debug-only=dialect_builder,
    # "machine model <name> for triple ...: vector <vector model>, <field> <value>,
    # ...". Returns (name, vector model, {field: value}), or (None, None, {}) for
    # a build without --debug-only (Release without assertions).
    model = os.path.join(out, "target.mlir")
    with open(model, "w") as f:
        f.write(models.build(["abs"], 1, 1)[0])
    exe = os.path.join(onnx_mlir_home(), "bin", "onnx-mlir")
    cmd = [exe, f"-march={march}", "--EmitONNXIR", "--debug-only=dialect_builder"]
    r = subprocess.run(cmd + [model, "-o", model[:-5]], capture_output=True, text=True)
    m = re.search(r"machine model (\S+) for (.*)", r.stdout + r.stderr)
    if not m:
        return None, None, {}
    vector = re.search(r": vector ([^,]+),", m.group(2))
    fields = dict(re.findall(r"(\S+) (\d+|on|off)(?:,|$)", m.group(2)))
    return m.group(1), vector.group(1) if vector else None, fields


# The classes MachineModel::create picks for each target, by prefix: z14 to
# z16 use z17's prices. A target missing here has no class of its own yet
# (DefaultCostModel, GenericParallelModel), so a new one gets a placeholder.
COST_CLASS = {"z17/arch15": "Z17", "z16/arch14": "Z17", "z15/arch13": "Z17"}
COST_CLASS.update({"z14/arch12": "Z17", "apple-m*": "AppleM"})
PARALLEL_CLASS = {"z17/arch15": "Z17", "z16/arch14": "Z16", "apple-m*": "AppleM"}


def class_prefix(name, classes):
    """The class prefix of a target in COST_CLASS or PARALLEL_CLASS (Z17, ...)."""
    return classes.get(name, "NewTarget")


def describe_target(march, name, vector):
    """A line naming the machine model of -march (from target()), for a summary."""
    if not name:
        return f"machine model of -march={march}: unknown (needs a Debug build)"
    return f"machine model of -march={march}: {name}, vector model {vector}"


def pattern_of(node):
    """The pattern of a node name, <pattern>_<copy>_<i> (fused: joined by '-')."""
    return re.sub(r"(_\d+)+$", "", node.split("-")[0])


def report(compile_log, kind):
    """The -opt-report lines ("simd" or "par") as (pattern, op, message, n1, n2)."""
    tag = f"={kind.upper()}-REPORT==,"
    out = []
    for line in open(compile_log, errors="replace"):
        # The compile progress can print into a line: skip it, the other
        # copies of its pattern report the same.
        f = [x.strip() for x in line.partition(tag)[2].split(",")]
        if len(f) == 5 and all(re.fullmatch(r"-?\d+", x) for x in f[3:]):
            out.append((pattern_of(f[1]), f[0], f[2], int(f[3]), int(f[4])))
    return out


# A node line of make-report.py -l 3: count, average us, total, percent, node.
NODE_LINE = re.compile(r"^\s+\d+, ([\d.]+), [\d.]+, [\d.]+%, ([^,]+), after,")


def pattern_times(run_log, copies):
    """Pattern -> us per copy, from the make-report.py output in the run log."""
    times = collections.Counter()
    for line in open(run_log, errors="replace"):
        m = NODE_LINE.match(line)
        if m:
            times[pattern_of(m.group(2))] += float(m.group(1)) / copies
    return times
