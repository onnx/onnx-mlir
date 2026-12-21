/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===------- OMOMPRuntimeLoader.h - Load the shared OpenMP runtime --------===//
//
// Copyright 2026 The IBM Research Authors.
//
// =============================================================================
//
// Models compiled with --parallel (and --omp-runtime=shared, the default on
// Linux and macOS) need the shared OpenMP runtime, libomp.so (.dylib on
// macOS). The runtimes load it before loading a model, so that every model in
// the process binds to the same copy: one OpenMP runtime, one thread pool.
//
//===----------------------------------------------------------------------===//

#ifndef ONNX_MLIR_OM_OMP_RUNTIME_LOADER_H
#define ONNX_MLIR_OM_OMP_RUNTIME_LOADER_H

/* File name of the shared runtime, as built by src/Runtime/omp/CMakeLists.txt
 * and as the model names it (its soname on Linux, the last part of its
 * install name on macOS). The base name is libomp's own, so that the runtime
 * is shared with other libraries in the process. CMake sets it from
 * ONNX_MLIR_OMP_RUNTIME_NAME (src/Runtime/omp/OMOpenMP.cmake); the default
 * here is for code built without CMake (utils/build-run-onnx-lib.sh). */
#ifndef OM_OMP_RUNTIME_BASE_NAME
#define OM_OMP_RUNTIME_BASE_NAME "libomp"
#endif
#if defined(__APPLE__)
#define OM_SHARED_LIB_EXT ".dylib"
#else
#define OM_SHARED_LIB_EXT ".so"
#endif
#define OM_OMP_RUNTIME_NAME OM_OMP_RUNTIME_BASE_NAME OM_SHARED_LIB_EXT

/* Subdirectory of onnx-mlir's library dir (build and install) that holds the
 * shared runtime: lib/onnx-mlir/libomp.so, kept apart so that it does not
 * overwrite another package's libomp.so in a shared prefix. CMake sets it
 * from OMP_SHARED_SUBDIR (src/Runtime/omp/OMOpenMP.cmake). */
#ifndef OM_OMP_RUNTIME_SUBDIR
#define OM_OMP_RUNTIME_SUBDIR "onnx-mlir"
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Make sure the shared OpenMP runtime is loaded, preferring the copy in `dir`.
 *
 * Linux and macOS: if a library of that name is already loaded (by any
 * runtime or other library, from any directory), keep it; otherwise load
 * `dir`/libomp.so (.dylib) by path. A later model's dependency on the runtime
 * binds to the loaded copy.
 * The library stays loaded for the life of the process.
 *
 * Returns 0 when a copy is loaded after the call, 1 when none was found (not
 * an error: a model linked with --omp-runtime=static does not need it, and
 * the model's own load reports a missing library). Thread safe; only the first
 * successful call loads.
 */
int omLoadOMPRuntime(const char *dir);

/* Same as omLoadOMPRuntime, looking in turn, with `dir` the directory of the
 * binary (shared library or executable) this loader is built into:
 *   `dir`, for om_pyrt, whose package has the runtime next to PyRuntimeC
 *     (om_pyrt/libs);
 *   `dir`/onnx-mlir, for a binary in the build or install lib/ (PyRuntimeC);
 *   `dir`/../lib/onnx-mlir, for an executable in bin/ (run-onnx-lib,
 *     inspect-so).
 */
int omLoadOMPRuntimeNextTo(void);

#ifdef __cplusplus
}
#endif

#endif
