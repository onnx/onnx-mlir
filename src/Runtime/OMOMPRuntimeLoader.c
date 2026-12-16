/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===------- OMOMPRuntimeLoader.c - Load the shared OpenMP runtime --------===//
//
// Copyright 2026 The IBM Research Authors.
//
// =============================================================================
//
// Loads the shared OpenMP runtime, libompruntime.so (.dylib on macOS), before
// a model is loaded. See also OMOMPRuntimeLoader.h.
//
// Why. A model compiled with --parallel calls the OpenMP runtime (__kmpc_*).
// With --omp-runtime=static, each model embeds its own copy, so N models in a
// process run N OpenMP runtimes: N thread pools, N place lists, and runtimes
// that disturb each other's thread placement (the first one to bind the
// caller thread misleads the others). libomp also aborts when it finds a
// second copy initialized ("OMP: Error #15") unless KMP_DUPLICATE_LIB_OK is
// set. With --omp-runtime=shared (the default on Linux and macOS), the model
// instead depends on libompruntime.so, and all models bind to one copy.
//
// Which copy. The model only names its dependency (soname libompruntime.so on
// Linux, install name @rpath/libompruntime.dylib on macOS); it carries no
// path to it. If nothing loaded it before, the system loader would search
// LD_LIBRARY_PATH and the system directories, and fail. So the runtimes
// (ExecutionSession for PyRuntime, om_pyrt and C++ users; RunONNXLib; and
// OMModel.java through jniompruntime.c) call this loader before each model:
//   1. If a copy is already loaded in the process, keep it. Another runtime,
//      or another model jar in the same JVM, may have loaded one from its own
//      directory; loading ours too would mean two copies again.
//   2. Otherwise load the copy shipped with the runtime, by full path: next to
//      PyRuntimeC (om_pyrt/libs/, or the build or install lib/), or in the
//      directory where OMModel.java extracted the model jar.
// The model's dlopen then binds its dependency to that loaded copy: a loaded
// library satisfies a dependency on its soname (Linux) or install name
// (macOS) whatever directory it came from. Every later model binds to the
// same copy. The name libompruntime keeps it apart from a system or PyTorch
// libomp.so, so a model never uses an OpenMP runtime we did not build.
//
// Platforms. Linux and macOS only. On other systems models embed the static
// runtime, and these functions do nothing. z/OS (POMP, later) needs a
// different step 2: a DLL loaded by path is not reused for a later import by
// name, so the z/OS version would put the directory first in LIBPATH, load
// the library by bare name, and restore LIBPATH.
//
// Thread safety. Calls are serialized by a mutex; once a copy is loaded,
// later calls return at once. The handle is never closed, and the library is
// loaded with RTLD_NODELETE: unloading an OpenMP runtime whose worker threads
// may still exist is unsafe, and keeping it avoids reinitializing it for each
// model.
//
// This file is plain C with no dependency beyond libc, libdl and pthreads, so
// that it can be built into the small JNI loader library
// (libompruntimeloader) as well as into ExecutionSession.
//
//===----------------------------------------------------------------------===//

#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE /* dladdr */
#endif
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE /* dladdr, RTLD_NOLOAD, RTLD_NODELETE */
#endif

#include "OMOMPRuntimeLoader.h"

#if defined(__linux__) || defined(__APPLE__)

#include <dlfcn.h>
#include <limits.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

// Serializes the loads, so that two threads creating sessions at the same
// time cannot load two copies.
static pthread_mutex_t loadMutex = PTHREAD_MUTEX_INITIALIZER;

// Handle of the loaded copy, once found or loaded. Never closed (see above).
// Each binary that contains this file has its own; findLoaded() is what
// makes them agree on one copy.
static void *loadedHandle = NULL;

// Step 1: is a copy already loaded in the process? RTLD_NOLOAD loads
// nothing; it only returns a handle if the library is already there. A bare
// name (no '/') matches a loaded library by its soname (Linux) or install
// name (macOS), whatever directory it was loaded from. Returns NULL if no
// copy is loaded.
static void *findLoaded(void) {
  return dlopen(OM_OMP_RUNTIME_NAME, RTLD_LAZY | RTLD_NOLOAD);
}

// Step 2: load dir/libompruntime by full path. Returns NULL if dir is NULL or
// empty, if the path does not fit, or if the library is not there (dlopen
// fails; that is not an error for the caller, see load).
//   RTLD_LOCAL: our runtime's symbols do not go into the process-wide scope,
//     so other code in the process (e.g. a PyTorch extension that wants its
//     own OpenMP runtime) does not bind to them. The models still find it,
//     because their dependency is matched by name, not looked up globally.
//   RTLD_NODELETE: keep it loaded even if every handle is closed.
//   RTLD_LAZY: has no effect on libompruntime, which resolves only libc
//     symbols; dlopen requires RTLD_LAZY or RTLD_NOW.
static void *loadFrom(const char *dir) {
  char path[PATH_MAX];
  if (!dir || !*dir)
    return NULL;
  if (snprintf(path, sizeof(path), "%s/%s", dir, OM_OMP_RUNTIME_NAME) >=
      (int)sizeof(path))
    return NULL;
  return dlopen(path, RTLD_LAZY | RTLD_LOCAL | RTLD_NODELETE);
}

// Steps 1 and 2, trying up to two candidate directories in order (either may
// be NULL or empty). Returns 0 if a copy is loaded after the call, 1 if none
// was found. 1 is not an error: a model without --parallel, or linked with
// --omp-runtime=static, does not need the shared runtime, and for a model
// that does, its own dlopen fails with a message naming libompruntime.
static int load(const char *dir1, const char *dir2) {
  pthread_mutex_lock(&loadMutex);
  if (!loadedHandle)
    loadedHandle = findLoaded();
  if (!loadedHandle)
    loadedHandle = loadFrom(dir1);
  if (!loadedHandle)
    loadedHandle = loadFrom(dir2);
  int rc = loadedHandle ? 0 : 1;
  pthread_mutex_unlock(&loadMutex);
  return rc;
}

// Used by OMModel.java (via jniompruntime.c), with the directory where it
// extracted the libraries of the model jar.
int omLoadOMPRuntime(const char *dir) { return load(dir, NULL); }

// Absolute path of the running executable in path (PATH_MAX bytes). Returns
// 0 if it cannot be found.
static int executablePath(char *path) {
#if defined(__APPLE__)
  char exe[PATH_MAX];
  uint32_t size = sizeof(exe);
  return _NSGetExecutablePath(exe, &size) == 0 && realpath(exe, path) != NULL;
#else
  ssize_t n = readlink("/proc/self/exe", path, PATH_MAX - 1);
  if (n <= 0)
    return 0;
  path[n] = '\0';
  return 1;
#endif
}

// Used by ExecutionSession and RunONNXLib. dladdr on one of this file's own
// functions gives the file of the binary this loader is built into:
// PyRuntimeC*.so for PyRuntime and om_pyrt (the library is installed next to
// it), or the executable or shared library a C++ user linked ExecutionSession
// into. Candidate directories: that file's directory, then its ../lib, for an
// executable in bin/ (e.g. build/Debug/bin/run-onnx-lib with the library in
// build/Debug/lib). The file is made absolute with realpath (it may be
// relative, or a symlink into bin/). For the main executable, dli_fname is
// the name it was started with (argv[0]): a bare name when found through
// PATH, or a relative path that no longer resolves once the process changed
// directory; then the executable's own path is used.
int omLoadOMPRuntimeNextTo(void) {
  // Once a copy is loaded, skip the path work below.
  pthread_mutex_lock(&loadMutex);
  int loaded = loadedHandle != NULL;
  pthread_mutex_unlock(&loadMutex);
  if (loaded)
    return 0;

  char file[PATH_MAX], libDir[PATH_MAX];
  file[0] = libDir[0] = '\0';
  Dl_info info;
  int found = dladdr((const void *)&omLoadOMPRuntimeNextTo, &info) &&
              info.dli_fname && strchr(info.dli_fname, '/') &&
              realpath(info.dli_fname, file) != NULL;
  if (!found)
    found = executablePath(file);
  char *slash = found ? strrchr(file, '/') : NULL;
  if (slash) {
    // Strip the file name, keep its directory.
    *slash = '\0';
    if (snprintf(libDir, sizeof(libDir), "%s/../lib", file) >=
        (int)sizeof(libDir))
      libDir[0] = '\0';
  } else {
    file[0] = '\0';
  }
  return load(file, libDir);
}

#else // Other systems: models embed the static runtime (--omp-runtime).

int omLoadOMPRuntime(const char *dir) {
  (void)dir;
  return 1;
}

int omLoadOMPRuntimeNextTo(void) { return 1; }

#endif
