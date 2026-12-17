# SPDX-License-Identifier: Apache-2.0

# TODO: statically link to libcruntime.a

# The memory cache, or its pass-through (option in the parent directory).
if (ONNX_MLIR_NNPA_MEMORY_CACHE)
  set(NNPA_MEMORY_CACHE_SRC OMMemoryCache.c)
else()
  set(NNPA_MEMORY_CACHE_SRC OMMemoryCachePassThrough.c)
endif()

add_onnx_mlir_library(RuntimeNNPA STATIC
  ${NNPA_MEMORY_CACHE_SRC}
  OMRuntimeNNPA.c
  zdnnx/zdnnx.c
  zdnnx/zdnnx_ops.c
  zdnnx/zdnnx_ops_private.c
  zdnnx/seq_ops.c
  zdnnx/omp_ops.c
  zdnnx/cost_model.c
  zdnnx/utils.c

  EXCLUDE_FROM_OM_LIBS

  DEPENDS
  libzdnn

  INCLUDE_DIRS PRIVATE
  ${NNPA_INCLUDE_PATH}
  )


if (ZDNNX_WITH_OMP)
  set(C_COMPILE_OPTIONS "-O3;-fopenmp")
  add_dependencies(RuntimeNNPA OMompShared)
  # clang's omp.h comes from onnx-mlir's libomp build (see src/Runtime/omp),
  # so that no LLVM built with OpenMP is needed; gcc uses its own omp.h.
  if (CMAKE_C_COMPILER_ID MATCHES "Clang")
    target_include_directories(RuntimeNNPA PRIVATE ${ONNX_MLIR_OMP_INCLUDE_DIR})
  endif()
else()
  set(C_COMPILE_OPTIONS "-O3")
endif()

set_target_properties(RuntimeNNPA
  PROPERTIES
  LANGUAGE C
  POSITION_INDEPENDENT_CODE TRUE
  COMPILE_OPTIONS "${C_COMPILE_OPTIONS}"
  )

