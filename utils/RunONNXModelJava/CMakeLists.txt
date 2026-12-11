# SPDX-License-Identifier: Apache-2.0

# RunONNXModelJava: runs a model compiled to a jar (--EmitJNI) as
# utils/RunONNXModel.py runs a compiled .so (see README.md).
#
# Included from src/Runtime/jni/CMakeLists.txt, once the javaruntime target
# exists (utils/ is processed before src/), and so only when
# ONNX_MLIR_ENABLE_JNI is set.

add_jar(RunONNXModelJava
  RunONNXModelJava.java

  INCLUDE_JARS javaruntime
  ENTRY_POINT RunONNXModelJava
  )
install_jar(RunONNXModelJava DESTINATION lib)

# As for javaruntime.jar: add_jar cannot write to ONNX_MLIR_LIBRARY_PATH, a
# generator expression, so copy the jar there once it is built.
add_custom_command(
  TARGET RunONNXModelJava
  POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy_if_different
          $<TARGET_PROPERTY:RunONNXModelJava,JAR_FILE>
          ${ONNX_MLIR_LIBRARY_PATH}/RunONNXModelJava.jar
  )
