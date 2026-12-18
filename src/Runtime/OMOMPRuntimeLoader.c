/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===------- OMOMPRuntimeLoader.c - Load the shared OpenMP runtime --------===//
//
// Copyright 2026 The IBM Research Authors.
//
// =============================================================================
//
// Loads the shared OpenMP runtime, libomp.so (.dylib on macOS;
// OM_OMP_RUNTIME_NAME), before a model is loaded, so that all models in a
// process bind to one copy. Details: docs/OpenMPRuntime.md.
//
// Why one copy. N copies mean N thread pools that disturb each other's thread
// placement, and libomp aborts on a second copy ("OMP: Error #15") unless
// KMP_DUPLICATE_LIB_OK is set. That check is per process and ignores file
// names.
//
// How. The model names only its dependency (soname libomp.so, or install name
// @rpath/libomp.dylib), with no path. The runtimes (ExecutionSession,
// RunONNXLib, OMModel.java via jniompruntime.c) call this loader before each
// model:
//   1. If a library of that name is already loaded (by another model, jar or
//      library), keep it.
//   2. Otherwise load ours by full path, from the runtime's directory or the
//      directory where OMModel.java extracted the jar.
// The model's dependency then binds to that copy, matched by name whatever
// its directory; so does any library loaded later that depends on libomp.so.
// Not found by name, and so still aborting with Error #15: a libomp of
// another name (Debian's libomp.so.5, a wheel's libomp-<hash>.so) or, on
// macOS, one with an absolute install name (PyTorch's). libgomp is another
// runtime: it coexists with ours, with its own thread pool.
//
// Platforms. Linux and macOS; elsewhere these functions do nothing and models
// embed the static runtime. z/OS would need another step 2: a DLL loaded by
// path is not reused for a later import by name, so set LIBPATH, load by
// name, restore LIBPATH.
//
// The library is never unloaded (RTLD_NODELETE; unloading a runtime whose
// workers may still run is unsafe). Calls are serialized by a mutex. Plain C
// (libc, libdl, pthreads), so it also builds into libompruntimeloader.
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

// So that two threads creating sessions at once cannot load two copies.
static pthread_mutex_t loadMutex = PTHREAD_MUTEX_INITIALIZER;

// The loaded copy; never closed. Each binary built with this file has its
// own; findLoaded() makes them agree on one copy.
static void *loadedHandle = NULL;

// Step 1: a loaded library of that name, or NULL. RTLD_NOLOAD loads nothing;
// a bare name matches by soname (Linux) or install name (macOS).
static void *findLoaded(void) {
  return dlopen(OM_OMP_RUNTIME_NAME, RTLD_LAZY | RTLD_NOLOAD);
}

// Step 2: load dir/libomp.so by path, or NULL (no dir, path too long, or not
// there). RTLD_LOCAL: libomp also exports GOMP_* and omp_*, which globally
// would take over the calls of code built for libgomp (PyTorch on Linux);
// dependencies still bind to it by name. RTLD_LAZY is required, and has no
// effect here.
static void *loadFrom(const char *dir) {
  char path[PATH_MAX];
  if (!dir || !*dir)
    return NULL;
  if (snprintf(path, sizeof(path), "%s/%s", dir, OM_OMP_RUNTIME_NAME) >=
      (int)sizeof(path))
    return NULL;
  return dlopen(path, RTLD_LAZY | RTLD_LOCAL | RTLD_NODELETE);
}

// Steps 1 and 2, with up to three directories, tried in order (any may be
// NULL). Returns 0 if a copy is loaded, else 1, which is not an error: a model
// that needs the runtime then fails in its own dlopen, with a message naming
// libomp.so.
static int load(const char *dir1, const char *dir2, const char *dir3) {
  pthread_mutex_lock(&loadMutex);
  if (!loadedHandle)
    loadedHandle = findLoaded();
  if (!loadedHandle)
    loadedHandle = loadFrom(dir1);
  if (!loadedHandle)
    loadedHandle = loadFrom(dir2);
  if (!loadedHandle)
    loadedHandle = loadFrom(dir3);
  int rc = loadedHandle ? 0 : 1;
  pthread_mutex_unlock(&loadMutex);
  return rc;
}

// For OMModel.java (via jniompruntime.c): dir is where it extracted the jar.
int omLoadOMPRuntime(const char *dir) { return load(dir, NULL, NULL); }

// Absolute path of the running executable into path (PATH_MAX); 0 if unknown.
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

// For ExecutionSession, RunONNXLib and inspect-so: looks in the directory of
// the binary this file is built into (e.g. PyRuntimeC*.so), found with dladdr
// on our own code, as om_pyrt's package has it (om_pyrt/libs); then in its
// onnx-mlir/ subdirectory, as the build and install lib/ have it (for
// PyRuntimeC in lib/); then in its ../lib/onnx-mlir (for an executable in
// bin/). realpath makes it absolute. For the main executable, dli_fname is
// argv[0], which may be a bare name or a stale relative path, so its own path
// is used instead.
int omLoadOMPRuntimeNextTo(void) {
  // Once a copy is loaded, skip the path work below.
  pthread_mutex_lock(&loadMutex);
  int loaded = loadedHandle != NULL;
  pthread_mutex_unlock(&loadMutex);
  if (loaded)
    return 0;

  char file[PATH_MAX], subDir[PATH_MAX], libDir[PATH_MAX];
  Dl_info info;
  int found = dladdr((const void *)&omLoadOMPRuntimeNextTo, &info) &&
              info.dli_fname && strchr(info.dli_fname, '/') &&
              realpath(info.dli_fname, file) != NULL;
  if (!found)
    found = executablePath(file);
  char *slash = found ? strrchr(file, '/') : NULL;
  if (!slash)
    return load(NULL, NULL, NULL);
  // Strip the file name, keep its directory.
  *slash = '\0';
  if (snprintf(subDir, sizeof(subDir), "%s/" OM_OMP_RUNTIME_SUBDIR, file) >=
      (int)sizeof(subDir))
    subDir[0] = '\0';
  if (snprintf(libDir, sizeof(libDir), "%s/../lib/" OM_OMP_RUNTIME_SUBDIR,
          file) >= (int)sizeof(libDir))
    libDir[0] = '\0';
  return load(file, subDir, libDir);
}

#else // Other systems: models embed the static runtime (--omp-runtime).

int omLoadOMPRuntime(const char *dir) {
  (void)dir;
  return 1;
}

int omLoadOMPRuntimeNextTo(void) { return 1; }

#endif
