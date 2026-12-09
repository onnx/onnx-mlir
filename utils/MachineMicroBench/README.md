<!--- SPDX-License-Identifier: Apache-2.0 -->

# Machine micro-benchmarks

These scripts measure, on the machine they run on, the numbers of a target's machine model (`src/MachineModel/`), so that a target can be added or recalibrated, and then check the parallel decisions onnx-mlir makes with them. A target's model has three parts, each a subclass picked by `MachineModel::create` (`MachineModel.cpp`) from `-march` / `-mcpu`: a `VectorModel` (which ops vectorize, at what length), a `CostModel` (the price of each generic op) and a `ParallelModel` (what a parallel region costs). These scripts measure the last two.

| Script | Measures | Goes into |
|---|---|---|
| `cost.py` | the work of one instruction of each generic op, in work units | the price function its `CostModel` subclass returns (`CostModel.cpp`, e.g. `z17WorkPerInstruction` for `Z17CostModel`) |
| `parallel.py fork` | the cost of entering a parallel region; which whole-buffer copies a parallel copy speeds up | the constructor of its `ParallelModel` subclass (`ParallelModel.cpp`, e.g. `Z17ParallelModel`): `forkCost`, `memcpyMinParallelBytes`, `memcpyChunkBytes` |
| `parallel.py check` | the time of each parallel-plan site with and without the fork-cost test, and sequentially | (a check of the above) |

A work unit is one simple instruction on the target, the throughput of a 128-bit vector add, measured by every run. `forkCost` is compared with prices, so both must be in the same unit: pass the unit `cost.py` prints to `fork --unit`. The unit assumes that the target's SIMD instructions, at the width onnx-mlir uses, issue at the rate of a 128-bit one; on a target with wider SIMD (e.g. AVX2, or wider still), check that assumption when calibrating it, as very wide vectors may not.

Files: `models.py` generates the benchmark models as ONNX-dialect MLIR, from patterns of a few lines each (`python3 models.py` lists them); `kernels.c` measures in C the few numbers no model isolates (the work unit, a `memcpy` call, an empty parallel region, a chunked parallel copy); `common.py` has what the scripts share. Models are compiled, run and profiled with `RunONNXModel.py`, with random inputs: the benchmark times the code, onnx-mlir's tests check its results.

## Requirements

- onnx-mlir built with OpenMP, and `ONNX_MLIR_HOME` set to the build (e.g. `build/Release`). `kernels.c` is linked with its `lib/libompruntime.a`, the runtime compiled models use.
- `RunONNXModel.py` on `PATH` (or in `utils/`, next to this directory), and a C compiler (`$CC`, `clang` or `gcc`).
- Linux: `lscpu` and `taskset`, to pin one thread per core (the first CPU of each core, or `--cpus`); each run prints the CPUs it uses. macOS runs unpinned.

## Measuring a target

On an idle machine, from any directory, e.g. the build directory: each run writes its logs and `summary.txt` into `--out` (default `results/<script>-<date>` under the current directory), and nothing next to the scripts. `--march` defaults to `native`; give it where onnx-mlir's LLVM does not know the CPU (e.g. `--march=apple-m4` on a newer Mac).

```bash
python3 cost.py                        # a few minutes; prints the work unit
python3 parallel.py fork --threads 1,2,4,8 --unit <ns from cost.py>
# paste the printed code into src/MachineModel/, rebuild onnx-mlir
python3 parallel.py check [--maccel=NNPA]
```

**cost.py** compiles one model holding 8 copies of every price pattern (one op per value over 4096 x 64 values), without `-parallel` and on the CPU only, and runs it on one core. The time of an op per value, times its vector length if onnx-mlir vectorized it (`-opt-report=Simd`; `--vector-bytes` gives the register width, 16 by default), is the work of one instruction plus its loads and store. A load or store (`MemGop`) is priced from `add`, whose op costs 1 by definition; the other cheap ops should then price at about 1. Prices are printed at one digit, as the table keeps them.

**parallel.py fork** prints the empty-region time per thread count, in ns and work units, the parallel over sequential time of a copy by size and chunk, and the `ParallelModel` constructor at `--expected-threads` (default 4). The copy gate is the smallest size from which a parallel copy takes at most 80% of the sequential time at every larger size.

**parallel.py check** compiles the site patterns (plus `abs` and `erf`) at S x 64 values, S = 4 to 1024, three ways from the same onnx-mlir: `on` (`--parallel=<n>`), `off` (also `--parallel-fork-cost-static=false`: a static region is placed by its trip counts only) and `seq` (no `-parallel`, on one core). It prints the time of each pattern in each build, with `*` where `on` and `off` place a region differently (`-opt-report=Parallel`). Good tuning makes `on` no slower than `off` at a `*`, and about as fast as `seq` or faster elsewhere. On z, pass `--maccel=NNPA`, as models are built; it adds the NNPA stick and unstick sites. The default thread count is `--expected-threads`; `--threads` sets others.

The times come from `-profile-ir`, averaged by `make-report.py` (through `RunONNXModel.py --report`). The profile has a resolution of 1 us and adds a call before and after each node: at the smallest sizes, a node takes about as long as that call.

## Filling in a target's model

Each script ends its summary with code to paste, which compiles as printed: `fork` prints the constructor of the target's `ParallelModel` subclass, each field commented with where its value comes from and the target's current value; `cost.py` prints its whole price function, every `GenericOps` enumerator listed as `CostModel.cpp` requires, equal prices grouped. Both are named for the target `--march` selects (`Z17ParallelModel`, `z17WorkPerInstruction`, ...; `NewTarget...` for a target without classes of its own yet), and every summary starts with that target and its vector model. They come from the line `MachineModel::create` prints with `--debug-only=dialect_builder`, so a Release build without assertions prints neither the target nor the current values: check that the target is the one being calibrated.

| Field or function | Value |
|---|---|
| price function (`CostModel.cpp`) | the one `cost.py` prints. Ops no pattern measures get the values every table gives them (simple ops 1, across-vector reductions 4, `CeilDivGop` and `FloorDivGop` at `RemGop`'s price), and a scalar `MemGop` is not measured: check those against the function it replaces. If the measured prices are within a step of an existing function's, use that one instead (z16 uses z17's, `Z17CostModel`). |
| `forkCost` | `fork --unit <cost.py's unit>`, at `expectedThreads`. Always in this machine's work units, even when the target uses another target's prices. |
| `expectedThreads` | the thread count deployments usually run with; `--expected-threads` makes `fork` measure `forkCost` at it. |
| `memcpyMinParallelBytes`, `memcpyChunkBytes` | `fork`. |
| `forkCostStatic` | `true` on a measured target (`false` only in `GenericParallelModel`, which is not measured). |
| `minParTripCountFloor`, `minAmortWork`, `maxForkCount` | not measured: 0, 32 and 2, as on every target. |

A new target, in `src/MachineModel/`: a `ParallelModel` subclass with the printed constructor (`ParallelModel.hpp` and `.cpp`); if it has prices of its own, a `CostModel` subclass whose `getWorkPerInstruction` returns the printed function, which also goes into the `isWorkUnit` `static_assert` of `CostModel.cpp`; a `VectorModel` subclass if no existing one fits; and a branch in `MachineModel::create` that picks these parts for its `-march` / `-mcpu`. Then rebuild onnx-mlir and run `parallel.py check`. Targets that `create` knows but that have no measured parts of their own (e.g. `x86-avx2`, `x86-sse4.2`, `arm64`, z14 and z15) use `GenericParallelModel` and `DefaultCostModel`: measuring one is this procedure, with new classes.

Reading `check`, and what to change:

- At a `*`, `on` is slower than `off`: `on` kept a region sequential that was worth one, so `forkCost` is too high, or the site underestimates its work.
- At the first size where `on` goes parallel, `on` is clearly slower than `seq`: the region went parallel too early, so `forkCost` is too low, or the site overestimates its work.
- Only one pattern is off: the work estimate of its site (its `WorkMix` in the lowering), not the target's values.

## Adding a pattern

Patterns are in `models.py`. There are two kinds:

- **Price patterns** (`gop` set) measure one generic op of `GenericOps.hpp`, so there is at most one per generic op: `cost.py` prints one price per pattern, for its `gop`. A price pattern applies the op once to each of the S x 64 values, with nothing else in the model's code but its loads and store: `loads` gives its loads per value, `bytes` the size of the element it loads (4 for f32, 8 for i64), for the vector length. 18 generic ops have one. `MemGop` is priced from `add` and `CallGop` by `kernels.c`. The other 12 are not measured and keep their estimates: `CompareGop`, `CopySignGop`, `FmaGop`, `LogicalGop`, `SelectGop`, `ShiftGop`, `ShuffleGop` and `ScalarOnlyGop` (simple ops), `CeilDivGop` and `FloorDivGop` (the integer divide that `RemGop` measures), and `MinMaxAcrossGop` and `SumAcrossGop` (across-vector reductions, which no single ONNX op isolates).
- **Site patterns** (no `gop`) exercise a site of the parallel plan, for `parallel.py check`; `nnpa=True` adds one only with `--maccel=NNPA`.

A one-op elementwise pattern is one line of the table in `models.py`: its name, ONNX op, generic op and the value range of each input (`NORMAL`: -3 to 3, `POSITIVE`: 0.5 to 3). For example, a price for an ONNX `Sign` op as `CopySignGop` would be:

```python
("sign", "Sign", "CopySignGop", [NORMAL]),
```

Any other pattern is a function registered with `@pattern`, which builds one copy of the pattern with the `Model` methods: `m.x()` for the copy's shared S x 64 input, `m.arg(shape, range, elem)` for an input of its own, `m.const(values, shape, elem)` for a constant, `m.op(op, *inputs, attrs=...)` for a node (result types are left to shape inference), and `m.out(value)` for an output. For example, the `mod` price pattern:

```python
@pattern("mod", gop="RemGop", loads=2, bytes=8)
def _(m):  # Integer remainder, and its sign fix-up.
    a = m.arg(f"{m.S}x{ROW}", "min-1000max1000", "i64")
    d = m.arg(f"{m.S}x{ROW}", "min1max50", "i64")
    m.out(m.op("Mod", a, d, attrs="fmod = 0 : si64", elem="i64"))
```

Choose input ranges for which the op takes its common path (e.g. positive values for `Log`), as the inputs are random and the results are not checked. `python3 models.py <name> 4` prints the MLIR of a pattern, to check it before running it.
