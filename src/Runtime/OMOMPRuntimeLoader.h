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
// Linux and macOS) need libompruntime.so (.dylib on macOS). The runtimes load
// it before loading a model, so that every model in the process binds to the
// same copy: one OpenMP runtime, one thread pool.
//
//===----------------------------------------------------------------------===//

#ifndef ONNX_MLIR_OM_OMP_RUNTIME_LOADER_H
#define ONNX_MLIR_OM_OMP_RUNTIME_LOADER_H

/* File name of the shared runtime, as built by src/Runtime/omp/CMakeLists.txt
 * and as the model names it. */
#if defined(__APPLE__)
#define OM_SHARED_LIB_EXT ".dylib"
#else
#define OM_SHARED_LIB_EXT ".so"
#endif
#define OM_OMP_RUNTIME_NAME "libompruntime" OM_SHARED_LIB_EXT

#ifdef __cplusplus
extern "C" {
#endif

/* Make sure libompruntime is loaded, preferring the copy in `dir`.
 *
 * Linux and macOS: if a copy is already loaded (by any runtime, from any
 * directory), keep it; otherwise load `dir`/libompruntime.so (.dylib) by path.
 * A later model's dependency on libompruntime binds to the loaded copy.
 * The library stays loaded for the life of the process.
 *
 * Returns 0 when a copy is loaded after the call, 1 when none was found (not
 * an error: a model linked with --omp-runtime=static does not need it, and
 * the model's own load reports a missing library). Thread safe; only the first
 * successful call loads.
 */
int omLoadOMPRuntime(const char *dir);

/* Same as omLoadOMPRuntime, with `dir` the directory of the binary (shared
 * library or executable) this loader is built into, then its ../lib
 * directory: for ExecutionSession, the copy installed next to PyRuntimeC
 * (om_pyrt/libs, build or install lib/).
 */
int omLoadOMPRuntimeNextTo(void);

#ifdef __cplusplus
}
#endif

#endif
