# SPDX-License-Identifier: Apache-2.0

# Whether onnx-mlir builds its OpenMP runtime, which models compiled with
# --parallel and zDNNx with ZDNNX_WITH_OMP use, in two forms: libompruntime.a
# and the shared libomp.so (.dylib on macOS; name set below). It is built from
# llvm-project's libomp sources (see src/Runtime/omp/CMakeLists.txt), so it
# does not depend on how LLVM itself was built.
# Included by both the full and the light (OMPyRt) build, before the
# directories that use OMP_SUPPORTED.

if (WIN32 OR CMAKE_SYSTEM_NAME STREQUAL "OS390")
  # libomp does not build there with this setup (z/OS uses POMP, later).
  set(ONNX_MLIR_ENABLE_OPENMP_DEFAULT OFF)
else()
  set(ONNX_MLIR_ENABLE_OPENMP_DEFAULT ON)
endif()
option(ONNX_MLIR_ENABLE_OPENMP
  "Build the OpenMP runtime from llvm-project's libomp"
  ${ONNX_MLIR_ENABLE_OPENMP_DEFAULT})
set(OMP_SUPPORTED ${ONNX_MLIR_ENABLE_OPENMP})

# Base name of the shared runtime: its file name and soname (Linux) or
# install name (macOS) are this name plus .so (.dylib). It is libomp's own
# name, so that models and other libraries in a process share one copy: the
# runtimes reuse a libomp of this name that is already loaded (another
# library's), and a library loaded later that depends on it binds to ours.
# Two different libomp copies in a process abort with "OMP: Error #15",
# whatever their names. Change it only for a system whose libomp has another
# name. lit gets it as %omp_runtime_name, and the C and C++ code as
# OM_OMP_RUNTIME_BASE_NAME (see src/Runtime/OMOMPRuntimeLoader.h), through
# OMP_RUNTIME_NAME_DEFINITION, which each target that compiles
# OMOMPRuntimeLoader.c or uses the name adds (only those targets, so that a
# new name rebuilds only them):
#   target_compile_definitions(<target> PRIVATE ${OMP_RUNTIME_NAME_DEFINITION})
set(ONNX_MLIR_OMP_RUNTIME_NAME "libomp" CACHE STRING
  "Base name of the shared OpenMP runtime (default: libomp)")

# Subdirectory of the library dir (build and install) that holds the shared
# runtime: lib/onnx-mlir/libomp.so. Its name is libomp's own, so a private
# directory keeps it from overwriting, or being picked up as, another
# package's libomp.so in a shared prefix such as /usr/local/lib. The C and
# C++ code gets it with the name, as OM_OMP_RUNTIME_SUBDIR.
set(OMP_SHARED_SUBDIR onnx-mlir)
set(OMP_RUNTIME_NAME_DEFINITION
  OM_OMP_RUNTIME_BASE_NAME="${ONNX_MLIR_OMP_RUNTIME_NAME}"
  OM_OMP_RUNTIME_SUBDIR="${OMP_SHARED_SUBDIR}")

# File name of the shared runtime.
set(OMP_SHARED_NAME ${ONNX_MLIR_OMP_RUNTIME_NAME}${CMAKE_SHARED_LIBRARY_SUFFIX})

# Build dir of src/Runtime/omp. Each libomp build (add_libomp_build in
# src/Runtime/omp/CMakeLists.txt) puts its products, the library and omp.h,
# in ${OMP_TOPDIR}/libomp-<kind>/${OMP_PRODUCT_SUBDIR}, kind shared or static.
set(OMP_TOPDIR ${ONNX_MLIR_BIN_ROOT}/src/Runtime/omp)
set(OMP_PRODUCT_SUBDIR openmp/runtime/src)

# The omp.h that the libomp build generates, for C code compiled with
# -fopenmp (zDNNx). It exists once the ompruntime target is built.
set(ONNX_MLIR_OMP_INCLUDE_DIR ${OMP_TOPDIR}/libomp-shared/${OMP_PRODUCT_SUBDIR})
