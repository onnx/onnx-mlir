<!--- SPDX-License-Identifier: Apache-2.0 -->

# The OpenMP runtime of compiled models

Models compiled with `--parallel` run their parallel loops with OpenMP. So do the zDNNx kernels of NNPA models when onnx-mlir is built with `-DZDNNX_WITH_OMP=ON`, with or without `--parallel`. onnx-mlir builds its own OpenMP runtime for them, `libompruntime`: LLVM's libomp under a name of its own, so that a model never binds to a system or PyTorch `libomp.so` of unknown version.

## Building it

`libompruntime` is built from llvm-project's libomp sources, at the commit in `utils/clone-mlir.sh`. It is built in two forms, both installed in `lib/`: `libompruntime.a` and `libompruntime.so` (`libompruntime.dylib` on macOS). It is built without OMPT, the tools interface. How LLVM itself was built (with or without its own OpenMP runtime) does not matter. The sources come from, in this order:

* `-DONNX_MLIR_LLVM_PROJECT_DIR=<llvm-project checkout>`, if set;
* the llvm-project source tree that LLVM was built from (the usual full build);
* otherwise, for example in the light om_pyrt build (see [BuildPyRuntimeLight.md](BuildPyRuntimeLight.md)), a fetch into the build directory: a shallow, sparse git checkout of only the directories libomp's build reads (`openmp`, `runtimes`, `cmake`, `llvm/cmake`, `llvm/utils/llvm-lit`, `third-party/unittest`: about 1,100 of llvm-project's 180,000 files, 0.5% of its size, a few seconds). It needs git 2.25 or later and access to `https://github.com/llvm/llvm-project.git` (another repository can be set with `-DONNX_MLIR_LLVM_PROJECT_URL`).

No copy of libomp's sources is kept in onnx-mlir, and nothing needs to be done for it when the llvm-project commit changes.

The cmake option `ONNX_MLIR_ENABLE_OPENMP` turns it on or off. It is on by default, except on Windows and z/OS. `ZDNNX_WITH_OMP=ON` needs it, and a C compiler that accepts `-fopenmp`: clang emits `__kmpc_*` calls and gcc emits `GOMP_*` calls, and libomp implements both. libgomp is never linked.

## Shared or static: `--omp-runtime`

| | `--omp-runtime=shared` (default on Linux and macOS) | `--omp-runtime=static` |
|---|---|---|
| The model | depends on `libompruntime.so` | embeds `libompruntime.a`, its symbols hidden |
| Models in one process | share one OpenMP runtime: one thread pool, one set of places, one read of the `OMP_*`/`KMP_*` environment | each has its own runtime |
| Self-contained model | no: `libompruntime.so` must be loaded first (see below) | yes |

With static models, a second runtime in the process makes libomp abort with `OMP: Error #15` unless `KMP_DUPLICATE_LIB_OK=TRUE` is set, and the runtimes compete for threads and placement. Shared models avoid both.

If `libompruntime.so` is missing from the library directory at compile time (for example with a package that ships only the `.a`), onnx-mlir warns and links the model as with `--omp-runtime=static`.

## Running shared models

The model only names its dependency (soname `libompruntime.so`, or `@rpath/libompruntime.dylib` on macOS); it carries no path to it. The onnx-mlir runtimes load `libompruntime` before the model, unless a copy is already loaded, and the model then binds to that copy:

* **C++ `ExecutionSession`, PyRuntime and om_pyrt:** from the directory of the binary that contains `ExecutionSession` (for example `PyRuntimeC*.so` in `om_pyrt/libs`), then its `../lib`.
* **`run-onnx-lib`** (`utils/build-run-onnx-lib.sh`): from the `lib/` next to its `bin/`.
* **Java (`--EmitJNI`):** the jar carries `libompruntime` and a small loader library; `OMModel` loads it before the model, unless another model jar already loaded a copy.

**Other programs** that link or `dlopen` a model directly (for example `g++ main.cpp ./model.so`, as in the [mnist example](mnist_example/README.md)) do not load `libompruntime` first. For them, either:

* compile the model with `--omp-runtime=static`, which makes it self-contained, as before; or
* make `libompruntime.so` findable by the system loader: add onnx-mlir's `lib/` to `LD_LIBRARY_PATH` (`DYLD_LIBRARY_PATH` on macOS), or link the program itself with `-L<onnx-mlir>/lib -lompruntime` and an rpath to that directory.

Otherwise loading the model fails with an error naming `libompruntime.so`.

## How the runtime is found and loaded

**What the system loader does, and does not do.** When the system loader resolves a dependency by name, such as the model's `libompruntime.so`, it first looks for a library of that name already in the process, and uses it. So once one copy is loaded, every later model shares it. What it cannot do is find the file the first time: the model carries no path, and the loader only searches `LD_LIBRARY_PATH`, rpaths and the system directories. And when a program loads a library *by path*, the loader loads that file even if a library of the same name is already in the process: it cannot know that the two files are interchangeable.

**The onnx-mlir loader.** `src/Runtime/OMOMPRuntimeLoader.c` fills that gap. It provides one service, "make sure one `libompruntime` is loaded": if a copy is already in the process (found by name with `dlopen(..., RTLD_NOLOAD)`), it keeps it; otherwise it loads `libompruntime` by path, with `RTLD_LOCAL | RTLD_NODELETE`, and never unloads it. It has two entry points:

* `omLoadOMPRuntime(dir)`, when the caller knows the directory (Java);
* `omLoadOMPRuntimeNextTo()`, which looks next to the binary the loader is built into, then in its `../lib`. It finds that binary with `dladdr` on its own code, made absolute with `realpath` (for the main executable, through its own path: `/proc/self/exe` on Linux, `_NSGetExecutablePath` on macOS). ExecutionSession and `run-onnx-lib` use it.

The file is compiled into each user (the `OMExecutionSession` library, `run-onnx-lib`, and the Java loader library), not built as a shared library of its own: `dladdr` must report the binary that uses it (for example `PyRuntimeC*.so`), not the loader's own file.

**Java.** A model jar built with `--EmitJNI` carries, next to `libmodel.so`, the `libompruntime.so` of the onnx-mlir build that compiled it, and `libompruntimeloader.so`, the loader above with a JNI entry point. When `OMModel` is first used, it extracts the jar's libraries into a temporary directory next to the jar (the system loader can only load files), loads `libompruntimeloader`, calls it with that directory, then loads the model, whose dependency binds to the loaded runtime. The temporary files are deleted once loaded. The loader library is needed because Java alone cannot do it:

* Java cannot ask whether a library is already loaded.
* `System.load` loads by path, and the JVM does not load one library file in two class loaders, so each model jar extracts its own copy: without the loader, each jar would load its own runtime.
* The model's own JNI code runs only once the model, and so its dependency on `libompruntime`, is loaded: too late.

With several model jars in one JVM, each loads its own small loader library, and all of them find and use the one `libompruntime` already loaded. In static mode, the jar carries neither: the model embeds its own runtime.

A jar is therefore self-contained: it can be moved to another directory or machine, with the same OS, architecture and C library as the build, as long as the directory holding it is writable (for the temporary directory).

## Binding at load time (Linux)

On Linux, a model linked with the shared runtime is linked with `-Wl,-z,now`: all its symbols are bound when it is loaded, not at their first call. A runtime that lacks an entry point the model needs then fails at load time with a message, instead of stopping the process at the first parallel region. This applies to every library the model links, including those added with `-l`: a model that relies on lazy binding of a symbol that is not available fails to load.
