<!--- SPDX-License-Identifier: Apache-2.0 -->

# RunONNXModelJava

Runs a model compiled to a jar (`onnx-mlir --EmitJNI model.onnx`) with random inputs and times it, the way [`utils/RunONNXModel.py`](../RunONNXModel.py) runs a compiled `.so`. It takes the same option names and input rules, and prints the same lines.

**It uses neither numpy nor Python, for broad applicability.** It needs only a JVM and the model's own Java runtime (`com.ibm.onnxmlir`: `OMModel`, `OMTensor`, `OMTensorList`), so it runs wherever the model's jar runs, including systems where numpy or a matching Python build is not available. The price is the subset of `RunONNXModel.py` described below.

## Build

It's built with the Java runtime when onnx-mlir is configured with Java (`ONNX_MLIR_ENABLE_JAVA`, on by default, and a JDK found by CMake). The jar is `RunONNXModelJava.jar`, next to `javaruntime.jar` in `build/<Debug|Release>/lib`. With a JDK, it can also run straight from its source, without building (see below).

## Run

```sh
# The jar, with the model given as with RunONNXModel.py (a .jar, or a
# directory and -o NAME for NAME.jar):
java -jar RunONNXModelJava.jar --load-model model.jar --shape-info 0:1x128 -n 10

# Or with the model on the class path:
java -cp model.jar:RunONNXModelJava.jar RunONNXModelJava --shape-info 0:1x128

# Or from source, with the model on the class path (needed to compile):
java -cp model.jar utils/RunONNXModelJava/RunONNXModelJava.java --shape-info 0:1x128
```

With `--load-model`, the tool runs itself again in a JVM whose class path holds the model's jar, with `OM_CONSTANT_PATH` set to the jar's directory unless it is set already (as `RunONNXModel.py` does for the constants file of large models). JVM options such as `-Xmx` are passed on. Use `-cp` instead to control the JVM yourself.

## Options

| Option | As in `RunONNXModel.py` |
|---|---|
| `--load-model PATH` | a `.jar`, or a directory with `NAME.jar` |
| `-o`, `--default-model-name NAME` | jar name in the `--load-model` directory (default `model`) |
| `--print-signatures`, `--print-compilation-info` | yes |
| `--print-input`, `--print-output` | yes; arrays are laid out as numpy prints them, but values use Java's shortest representation |
| `--shape-info STR` | yes, same grammar: `ID:D1xD2x...`, entries separated by `,`; `ID` is an input index, a range `N-M`, or `-1` for all inputs; a dim of `-1` keeps the signature's value |
| `--lower-bound STR`, `--upper-bound STR` | yes, per numpy type name, e.g. `int64:0,float32:-0.5`; same defaults (`[-0.1, 0.1]` for floats, `[-10, 10]` for integers, `[0, 1]` for bool) |
| `--seed N` | yes (default 42; negative: a different seed every run) |
| `-w`, `--warmup N`; `-n`, `--n-iteration N` | yes, with the same `Statistics 1/2` lines |
| `--pool N` | **only here:** run the model's parallel regions on `N` threads lent by this JVM (see below). Default: no pool |

Not available: compiling (`-m`, `-c`, `-C`, `--save-model`, `--cache-model`, `--write-compile-log`), reference data and verification (`--load-ref`, `--save-ref`, `--use-npy`, `--verify*`, `--rtol`, `--atol`, `--cosine-threshold`, `--save-onnx`, `--load-ref-from-numpy`, `--inputs-from-arrays`), `--input-value`, `--config-file`, `--report`, `--write-runtime-log`. They stop the tool with an error.

### Random inputs

Inputs follow the same rules as `RunONNXModel.py`: shapes from the signature and `--shape-info`, values in `[lower, upper]` per type, a fixed seed by default. The values themselves differ from those of `RunONNXModel.py` for the same seed: the tool uses Java's `Random`, the same on every platform, not the C++ runtime's generator.

The tool creates the input types that `OMTensor` constructs: `float32`, `float64`, `int8`, `int16`, `int32`, `int64` and `bool`. A model with another input type stops with an error. Outputs of those types and of `uint8` to `uint64` are printed.

### `--pool`

A model compiled with `--parallel` runs its parallel loops through the OpenMP runtime linked into its library. When onnx-mlir is built with `-DONNX_MLIR_USE_POMP=ON`, that runtime is pomp, which runs parallel regions on threads lent by the host, and the model's jar contains `com.ibm.onnxmlir.OMPool` to lend them from Java. `--pool N` calls `OMPool.start(N)` before the runs and `OMPool.stop()` after them, and prints the thread limit and the number of lent threads:

```
pomp pool started, limit 4 (requested 4), 3 lent threads in
```

- `OMP_THREAD_LIMIT` or `OMP_NUM_THREADS` in the environment set the limit instead of `N`; the tool then prints a warning, and the limit it got.
- Without `--pool` the regions run on one thread, unless pomp opens its own pool (onnx-mlir built with `ONNX_MLIR_POMP_AUTO_OPEN`).
- For a model without pomp (no `--parallel`, or a build without pomp), `--pool` prints that it is ignored, and the model runs as usual.
- The tool finds `OMPool` at run time, so the same `RunONNXModelJava.jar` works with builds with and without pomp.
