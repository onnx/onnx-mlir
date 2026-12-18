<!--- SPDX-License-Identifier: Apache-2.0 -->

# The OpenMP runtime of compiled models

Models compiled with `--parallel` run their parallel loops with OpenMP. So do the zDNNx kernels of NNPA models when onnx-mlir is built with `-DZDNNX_WITH_OMP=ON`, with or without `--parallel`. onnx-mlir builds its own OpenMP runtime for them: LLVM's libomp, at the llvm-project commit onnx-mlir builds against. Its shared form keeps libomp's own name, `libomp.so` (`libomp.dylib` on macOS), so that one copy can be shared by all the models of a process and by the other libraries in it that use libomp (see [Sharing the runtime with other libraries](#sharing-the-runtime-with-other-libraries)).

## Building it

The runtime is built from llvm-project's libomp sources, at the commit in `utils/clone-mlir.sh`. It is built in two forms: `lib/libompruntime.a`, a static form private to each model that embeds it, and `lib/onnx-mlir/libomp.so` (`.dylib` on macOS). The shared form is in its own `onnx-mlir/` subdirectory, in the build and install trees alike, because its name is libomp's own: installed into a shared prefix such as `/usr/local`, it does not overwrite another package's `libomp.so` in `lib/`, and `lib/` on `LD_LIBRARY_PATH` does not hand it to other programs. It is built without OMPT, the tools interface. How LLVM itself was built (with or without its own OpenMP runtime) does not matter. The sources come from, in this order:

* `-DONNX_MLIR_LLVM_PROJECT_DIR=<llvm-project checkout>`, if set;
* the llvm-project source tree that LLVM was built from (the usual full build);
* otherwise, for example in the light om_pyrt build (see [BuildPyRuntimeLight.md](BuildPyRuntimeLight.md)), a fetch into the build directory: a shallow, sparse git checkout of only the directories libomp's build reads (`openmp`, `runtimes`, `cmake`, `llvm/cmake`, `llvm/utils/llvm-lit`, `third-party/unittest`: about 1,100 of llvm-project's 180,000 files, 0.5% of its size, a few seconds). It needs git 2.25 or later and access to `https://github.com/llvm/llvm-project.git` (another repository can be set with `-DONNX_MLIR_LLVM_PROJECT_URL`).

No copy of libomp's sources is kept in onnx-mlir, and nothing needs to be done for it when the llvm-project commit changes.

The cmake option `ONNX_MLIR_ENABLE_OPENMP` turns it on or off. It is on by default, except on Windows and z/OS. `ZDNNX_WITH_OMP=ON` needs it, and a C compiler that accepts `-fopenmp`: clang emits `__kmpc_*` calls and gcc emits `GOMP_*` calls, and libomp implements both. libgomp is never linked.

The cmake variable `ONNX_MLIR_OMP_RUNTIME_NAME` (default `libomp`) sets the base name of the shared form: its file name and soname are that name plus `.so` (`.dylib`). Change it only for a system whose libomp goes by another name; everything that names the runtime (the compiler, the runtimes, the Java loader, the lit tests) takes it from there. `utils/build-run-onnx-lib.sh`, which is not built by cmake, reads it from the environment variable of the same name.

## Shared or static: `--omp-runtime`

| | `--omp-runtime=shared` (default on Linux and macOS) | `--omp-runtime=static` |
|---|---|---|
| The model | depends on `libomp.so` | embeds `libompruntime.a`, its symbols hidden |
| Models in one process | share one OpenMP runtime: one thread pool, one set of places, one read of the `OMP_*`/`KMP_*` environment | each has its own runtime |
| Self-contained model | no: `libomp.so` must be loaded first, or findable (see below) | yes |

With static models, a second runtime in the process makes libomp abort with `OMP: Error #15` unless `KMP_DUPLICATE_LIB_OK=TRUE` is set, and the runtimes compete for threads and placement. Shared models avoid both. **Do not mix** static models with shared ones, or with another library's libomp, in one process: the static model's copy is a second libomp.

If `libomp.so` is missing from the library directory at compile time (for example with a package that ships only the `.a`), onnx-mlir warns and links the model as with `--omp-runtime=static`.

## Running shared models

The model only names its dependency (soname `libomp.so`, or `@rpath/libomp.dylib` on macOS); it carries no path to it. The onnx-mlir runtimes load the runtime before the model, unless a library of that name is already loaded, and the model then binds to that copy:

* **C++ `ExecutionSession`, PyRuntime and om_pyrt:** from the directory of the binary that contains `ExecutionSession` (om_pyrt's package has the runtime next to `PyRuntimeC*.so`, in `om_pyrt/libs`), then its `onnx-mlir/` subdirectory (for `PyRuntimeC` in the build or install `lib/`), then its `../lib/onnx-mlir` (for an executable in `bin/`).
* **`run-onnx-lib`** (`utils/build-run-onnx-lib.sh`) and **`inspect-so`:** from the `lib/onnx-mlir` next to their `bin/`.
* **Java (`--EmitJNI`):** the jar carries `libomp.so` and a small loader library; `OMModel` loads the runtime before the model, unless a copy is already loaded (by another model jar, for example).

**Other programs** that link or `dlopen` a model directly (for example `g++ main.cpp ./model.so`, as in the [mnist example](mnist_example/README.md)) do not load the runtime first. For them, either:

* compile the model with `--omp-runtime=static`, which makes it self-contained, as before; or
* make `libomp.so` findable by the system loader: add onnx-mlir's `lib/onnx-mlir` to `LD_LIBRARY_PATH` (`DYLD_LIBRARY_PATH` on macOS), or link the program itself with `<onnx-mlir>/lib/onnx-mlir/libomp.so` and an rpath to that directory (on Linux, put `-Wl,--no-as-needed` before it: the program does not call libomp itself, so a linker that defaults to `--as-needed`, such as gcc on Ubuntu or Debian, would drop it, and the program's rpath does not apply to the model's own dependencies). A libomp installed by the system (for example the `libomp` package of RHEL, SLES or Fedora, whose library is `libomp.so`) also satisfies the model, if it is recent enough (see [Binding at load time](#binding-at-load-time-linux)).

Otherwise loading the model fails with an error naming `libomp.so`.

## Sharing the runtime with other libraries

A process may already have a libomp, loaded by another library: one built with `clang -fopenmp`, or a conda environment's `llvm-openmp`, for example. Two libomp copies in one process make libomp abort with `OMP: Error #15` at the first OpenMP call of the second one, unless `KMP_DUPLICATE_LIB_OK=TRUE` is set (which libomp itself calls unsafe). That check is per process and does not look at file names: renaming a copy does not avoid it. Hence the name `libomp.so`:

* **A libomp loaded before the models** is reused, if its soname is `libomp.so`: the onnx-mlir runtimes find it by that name and load no copy of their own, and the models bind to it. Models call only a few OpenMP entry points that have long been in libomp, so any recent libomp serves.
* **A library loaded after the runtime** that depends on `libomp.so` binds to ours.

Not covered:

* A libomp of another name: `libomp.so.5`, the name in Debian and Ubuntu packages, or a copy that a Python wheel renamed (`libomp-<hash>.so`). It is not found by name, and the two copies abort with `OMP: Error #15`, whichever is loaded first.
* On macOS, a libomp whose install name is an absolute path, such as the `libomp.dylib` that PyTorch, scikit-learn, XGBoost or LightGBM wheels bundle: it is not found by name either, so a model run in the same process as one of them aborts with `OMP: Error #15`. For testing on macOS, set `KMP_DUPLICATE_LIB_OK=TRUE`.
* Intel's `libiomp5` (for example with MKL in Anaconda's NumPy) takes part in the same check, and aborts with ours.

libgomp, gcc's OpenMP runtime, is a different runtime that does not take part in that check. It is what PyTorch and scikit-learn wheels bring on Linux (`libgomp-<hash>.so.1`), and NumPy wheels use no OpenMP at all. With libgomp, the process runs both runtimes, each with its own thread pool.

**Settings.** When the models reuse a libomp that another library started, its settings decide: the thread count, `KMP_BLOCKTIME`, and the placement of its threads, read from the environment when it started, or set by that library. In particular, zDNNx's default placement (`KMP_AFFINITY=granularity=socket,scatter,reset`, set when none of `OMP_PLACES`, `OMP_PROC_BIND`, `GOMP_CPU_AFFINITY` and `KMP_AFFINITY` is set) takes effect only if the runtime has not set up its places yet; when it applies, it applies to all the users of that runtime. zDNNx also sets `KMP_AFFINITY` to that value in the environment, so that the next model, which shares the runtime, does not set it again, and child processes inherit it. zDNNx warns when its threads are not bound to distinct CPUs; set `KMP_AFFINITY` yourself then.

**Which runtime is in use.** `OMP_DISPLAY_ENV=TRUE` (or `VERBOSE`, which adds the `KMP_*` settings) prints the OpenMP settings in effect when the runtime starts, and `KMP_VERSION=1` prints the build compiler and time of the libomp in use, which tells ours from another. For the file itself, on Linux: `LD_DEBUG=libs` when the process starts, or `grep omp /proc/<pid>/maps` while it runs.

**Packaging.** A Python wheel repaired with `auditwheel repair` renames the libraries it bundles (to `libomp-<hash>.so`), which breaks both the models' dependency on `libomp.so` and its reuse: exclude it (`auditwheel repair --exclude libomp.so`) and ship it as plain package data. And `lib/onnx-mlir` on `LD_LIBRARY_PATH` gives our libomp to every program started with that environment that wants one: set it for the program that runs the models only.

## How the runtime is found and loaded

**What the system loader does, and does not do.** When the system loader resolves a dependency by name, such as the model's `libomp.so`, it first looks for a library of that name already in the process, and uses it. So once one copy is loaded, every later model shares it. What it cannot do is find the file the first time: the model carries no path, and the loader only searches `LD_LIBRARY_PATH`, rpaths and the system directories. And when a program loads a library *by path*, the loader loads that file even if a library of the same name is already in the process: it cannot know that the two files are interchangeable.

**The onnx-mlir loader.** `src/Runtime/OMOMPRuntimeLoader.c` fills that gap. It provides one service, "make sure one `libomp.so` is loaded": if a library of that name is already in the process (found by name with `dlopen(..., RTLD_NOLOAD)`), whoever loaded it, it keeps it; otherwise it loads ours by path, with `RTLD_LOCAL | RTLD_NODELETE`, and never unloads it. `RTLD_LOCAL` keeps its symbols out of the process-wide scope: libomp also exports libgomp's `GOMP_*` entry points and the `omp_*` API, which would otherwise take over the OpenMP calls of code built for libgomp, such as PyTorch on Linux. The loader has two entry points:

* `omLoadOMPRuntime(dir)`, when the caller knows the directory (Java);
* `omLoadOMPRuntimeNextTo()`, which looks next to the binary the loader is built into, then in its `onnx-mlir/` subdirectory, then in its `../lib/onnx-mlir`. It finds that binary with `dladdr` on its own code, made absolute with `realpath` (for the main executable, through its own path: `/proc/self/exe` on Linux, `_NSGetExecutablePath` on macOS). ExecutionSession, `run-onnx-lib` and `inspect-so` use it.

The file is compiled into each user (the `OMExecutionSession` library, `run-onnx-lib`, `inspect-so`, and the Java loader library), not built as a shared library of its own: `dladdr` must report the binary that uses it (for example `PyRuntimeC*.so`), not the loader's own file.

**Java.** A model jar built with `--EmitJNI` carries, next to `libmodel.so`, the `libomp.so` of the onnx-mlir build that compiled it, and `libompruntimeloader.so`, the loader above with a JNI entry point. When `OMModel` is first used, it extracts the jar's libraries into a temporary directory next to the jar (the system loader can only load files), loads `libompruntimeloader`, calls it with that directory, then loads the model, whose dependency binds to the loaded runtime. The temporary files are deleted once loaded. The loader library is needed because Java alone cannot do it:

* Java cannot ask whether a library is already loaded.
* `System.load` loads by path, and the JVM does not load one library file in two class loaders, so each model jar extracts its own copy: without the loader, each jar would load its own runtime.
* The model's own JNI code runs only once the model, and so its dependency on the runtime, is loaded: too late.

With several model jars in one JVM, each loads its own small loader library, and all of them find and use the one runtime already loaded. In static mode, the jar carries neither: the model embeds its own runtime.

A jar is therefore self-contained: it can be moved to another directory or machine, with the same OS, architecture and C library as the build, as long as the directory holding it is writable (for the temporary directory).

## Binding at load time (Linux)

On Linux, a model linked with the shared runtime is linked with `-Wl,-z,now`: all its symbols are bound when it is loaded, not at their first call. A runtime that lacks an entry point the model needs (an old libomp loaded by another library, say) then fails at load time with a message naming the symbol, instead of stopping the process at the first parallel region. This applies to every library the model links, including those added with `-l`: a model that relies on lazy binding of a symbol that is not available fails to load.
