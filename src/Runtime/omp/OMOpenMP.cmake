# SPDX-License-Identifier: Apache-2.0

# Whether onnx-mlir builds its OpenMP runtime, libompruntime (.a and shared),
# which models compiled with --parallel and zDNNx with ZDNNX_WITH_OMP use. It
# is built from the libomp sources in third_party/llvm-openmp (see
# src/Runtime/omp/CMakeLists.txt), so it does not depend on LLVM having been
# built with OpenMP. Included by both the full and the light (OMPyRt) build,
# before the directories that use OMP_SUPPORTED.

if (WIN32 OR CMAKE_SYSTEM_NAME STREQUAL "OS390")
  # libomp does not build there with this setup (z/OS uses POMP, later).
  set(ONNX_MLIR_ENABLE_OPENMP_DEFAULT OFF)
else()
  set(ONNX_MLIR_ENABLE_OPENMP_DEFAULT ON)
endif()
option(ONNX_MLIR_ENABLE_OPENMP
  "Build the OpenMP runtime (libompruntime) from third_party/llvm-openmp"
  ${ONNX_MLIR_ENABLE_OPENMP_DEFAULT})
set(OMP_SUPPORTED ${ONNX_MLIR_ENABLE_OPENMP})

# File name of the shared runtime, and the libomp build dir that produces it
# (see add_libomp_build in src/Runtime/omp/CMakeLists.txt).
set(OMP_SHARED_NAME libompruntime${CMAKE_SHARED_LIBRARY_SUFFIX})
set(OMP_SHARED_BUILD_SRC_DIR
  ${ONNX_MLIR_BIN_ROOT}/src/Runtime/omp/libomp-shared/openmp/runtime/src)

# The omp.h that the libomp build generates, for C code compiled with
# -fopenmp (zDNNx). It exists once the ompruntime target is built.
set(ONNX_MLIR_OMP_INCLUDE_DIR ${OMP_SHARED_BUILD_SRC_DIR})
