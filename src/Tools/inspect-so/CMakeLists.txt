# SPDX-License-Identifier: Apache-2.0

add_onnx_mlir_executable(inspect-so
  InspectSo.cpp
  ${ONNX_MLIR_SRC_ROOT}/src/Runtime/OMOMPRuntimeLoader.c

  INCLUDE_DIRS PRIVATE
  ${ONNX_MLIR_SRC_ROOT}

  LINK_LIBS PRIVATE
  ${CMAKE_DL_LIBS}
  pthread
  )
# For OMOMPRuntimeLoader.c: the name and directory of the shared OpenMP
# runtime, loaded before the model (see src/Runtime/omp/OMOpenMP.cmake).
target_compile_definitions(inspect-so PRIVATE ${OMP_RUNTIME_NAME_DEFINITION})
