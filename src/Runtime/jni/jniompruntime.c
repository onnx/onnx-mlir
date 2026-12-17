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
// carries next to the shared OpenMP runtime (libomp.so, OM_OMP_RUNTIME_NAME)
// when the model links it. OMModel.java loads this small library first, asks
// it for the runtime's file name (omp_runtime_name), and calls
// load_omp_runtime with the directory where it extracted the jar's libraries,
// then loads the model. Java cannot do it itself: it cannot ask whether a copy
// is already loaded (another model jar in the same JVM, or another library,
// may have loaded one), and loading the runtime by path from each jar would
// load several copies. The model's own JNI code cannot do it either: it runs
// only once the model, and with it its dependency on the runtime, is loaded.
//
// This library has no dependencies and holds no state that matters across
// copies: each model jar loads its own copy (from its own temporary
// directory), and they all find the same loaded runtime.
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

/*
 * Class:     com_ibm_onnxmlir_OMModel
 * Method:    omp_runtime_name
 * Signature: ()Ljava/lang/String;
 *
 * File name of the shared OpenMP runtime that the jar carries, which
 * OMModel.java must not load itself.
 */
JNIEXPORT jstring JNICALL Java_com_ibm_onnxmlir_OMModel_omp_1runtime_1name(
    JNIEnv *env, jclass cls) {
  (void)cls;
  return (*env)->NewStringUTF(env, OM_OMP_RUNTIME_NAME);
}
