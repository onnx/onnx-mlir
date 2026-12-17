/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===----- jniompruntime.c - JNI entry to load the shared OpenMP runtime -===//
//
// Copyright 2026 The IBM Research Authors.
//
// =============================================================================
//
// Built into libompruntimeloader.so (.dylib on macOS), which a model jar
// carries next to libompruntime.so when the model links the shared OpenMP
// runtime. OMModel.java loads this small library first and calls
// loadOMPRuntime with the directory where it extracted the jar's libraries,
// then loads the model. Java cannot do it itself: it cannot ask whether a copy
// is already loaded (another model jar in the same JVM may have loaded one),
// and loading libompruntime by path from each jar would load several copies.
// The model's own JNI code cannot do it either: it runs only once the model,
// and with it its dependency on libompruntime, is loaded.
//
// This library has no dependencies and holds no state that matters across
// copies: each model jar loads its own copy (from its own temporary
// directory), and they all find the same loaded libompruntime.
//
//===----------------------------------------------------------------------===//

#include <jni.h>

#include "src/Runtime/OMOMPRuntimeLoader.h"

/*
 * Class:     com_ibm_onnxmlir_OMModel
 * Method:    load_omp_runtime
 * Signature: (Ljava/lang/String;)I
 */
JNIEXPORT jint JNICALL Java_com_ibm_onnxmlir_OMModel_load_1omp_1runtime(
    JNIEnv *env, jclass cls, jstring dir) {
  (void)cls;
  if (!dir)
    return omLoadOMPRuntime(NULL);
  const char *cdir = (*env)->GetStringUTFChars(env, dir, NULL);
  if (!cdir)
    return 1;
  int rc = omLoadOMPRuntime(cdir);
  (*env)->ReleaseStringUTFChars(env, dir, cdir);
  return rc;
}
