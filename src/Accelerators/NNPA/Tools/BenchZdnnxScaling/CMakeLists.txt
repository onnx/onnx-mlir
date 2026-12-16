# SPDX-License-Identifier: Apache-2.0

# Multi-zAIU scaling benchmark and cost model calibration of zdnnx. It needs
# NNPA hardware to run. It links the static libomp that models link, so that
# zdnnx runs as in a model.
if (ZDNNX_WITH_OMP AND OMP_SUPPORTED AND
    ${CMAKE_SYSTEM_PROCESSOR} STREQUAL "s390x")
  add_onnx_mlir_executable(BenchZdnnxScaling NO_INSTALL
    BenchZdnnxScaling.c

    INCLUDE_DIRS PRIVATE
    ${NNPA_INCLUDE_PATH}
    ${NNPA_SRC_ROOT}/Runtime/zdnnx

    DEPENDS
    libzdnn
    ompruntime

    LINK_LIBS PRIVATE
    RuntimeNNPA
    ${NNPA_LIBRARY_PATH}/libzdnn.a
    ${NNPA_LIBRARY_PATH}/libompruntime.a
    pthread
    dl
    m
    )
  target_compile_options(BenchZdnnxScaling PRIVATE -O2 -fopenmp)
endif()
