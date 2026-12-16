# SPDX-License-Identifier: Apache-2.0

# The OpenMP runtime, libompruntime, used by models compiled with --parallel
# and by zDNNx with ZDNNX_WITH_OMP: LLVM's libomp, built from the copy of its
# sources in third_party/llvm-openmp (refreshed by utils/sync-openmp-runtime.sh
# at each llvm-project update). Built in two forms, both in the library dir:
#   libompruntime.a: embedded in models compiled with --omp-runtime=static.
#   libompruntime.so (.dylib on macOS): linked by models compiled with
#     --omp-runtime=shared, and loaded by the runtimes before the models, so
#     that all models in a process share one OpenMP runtime (one thread pool,
#     one place list). The name keeps it apart from any system or PyTorch
#     libomp.so: a model never binds to an OpenMP runtime we did not build.
# The light (OMPyRt) build, which only runs models, builds only the shared one.
# OMP_SUPPORTED comes from OMOpenMP.cmake.

if(NOT OMP_SUPPORTED)
  message(STATUS "OpenMP support           : OFF")
  return()
endif()

set(OMP_TOPDIR ${CMAKE_CURRENT_BINARY_DIR})
set_directory_properties(PROPERTIES EP_BASE ${OMP_TOPDIR})
set(OMP_SRC_ROOT ${ONNX_MLIR_SRC_ROOT}/third_party/llvm-openmp)

# The copy must match the llvm-project commit onnx-mlir builds against.
file(STRINGS ${OMP_SRC_ROOT}/LLVM_COMMIT OMP_SRC_COMMIT LIMIT_COUNT 1)
file(STRINGS ${ONNX_MLIR_SRC_ROOT}/utils/clone-mlir.sh OMP_LLVM_COMMIT
  REGEX "git checkout [0-9a-f]+" LIMIT_COUNT 1)
string(REGEX REPLACE ".*git checkout ([0-9a-f]+).*" "\\1"
  OMP_LLVM_COMMIT "${OMP_LLVM_COMMIT}")
if (NOT OMP_SRC_COMMIT STREQUAL OMP_LLVM_COMMIT)
  message(WARNING "third_party/llvm-openmp is from llvm-project "
    "${OMP_SRC_COMMIT}, but utils/clone-mlir.sh uses ${OMP_LLVM_COMMIT}: "
    "run utils/sync-openmp-runtime.sh.")
endif()

# The OpenMP runtime is configured as a separate project, so it does not see
# the -w that ONNX_MLIR_SUPPRESS_THIRD_PARTY_WARNINGS adds for third_party
# code. Pass it explicitly.
set(OMP_EXTRA_CMAKE_ARGS "")
if (ONNX_MLIR_SUPPRESS_THIRD_PARTY_WARNINGS AND
    CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  set(OMP_EXTRA_CMAKE_ARGS "-DCMAKE_C_FLAGS=-w -DCMAKE_CXX_FLAGS=-w")
endif()
cmake_host_system_information(RESULT OMP_BUILD_JOBS
  QUERY NUMBER_OF_LOGICAL_CORES)

# Configure and build libomp in ${OMP_TOPDIR}/libomp-<kind>, with the same
# generator and compilers as onnx-mlir. Only its omp target is built (no
# tests, tools or docs; libomp's Python tools write no __pycache__ into
# third_party), without OMPT (the tools interface; also turns off
# libompd, which needs it). utils/sync-openmp-runtime.sh rewrites LLVM_COMMIT
# at each refresh, which makes the build step rerun; the libomp build itself
# is incremental.
include(ExternalProject)
function(add_libomp_build name kind extra_args)
  set(bin ${OMP_TOPDIR}/libomp-${kind})
  ExternalProject_Add(${name}
    DOWNLOAD_DIR "."
    BINARY_DIR ${bin}
    STAMP_DIR ${OMP_TOPDIR}/stamp-${kind}
    TMP_DIR ${OMP_TOPDIR}/tmp-${kind}
    DOWNLOAD_COMMAND ""
    CONFIGURE_COMMAND sh -c "CC=${CMAKE_C_COMPILER} CXX=${CMAKE_CXX_COMPILER} \
                             PYTHONDONTWRITEBYTECODE=1 \
                             cmake -G '${CMAKE_GENERATOR}' \
                                -S ${OMP_SRC_ROOT}/runtimes -B ${bin} \
                                -DCMAKE_BUILD_TYPE=Release \
                                -DLLVM_ENABLE_RUNTIMES=openmp \
                                -DLIBOMP_OMPT_SUPPORT=OFF \
                                -DOPENMP_ENABLE_OMPT_TOOLS=OFF \
                                ${extra_args} ${OMP_EXTRA_CMAKE_ARGS}"
    BUILD_COMMAND sh -c "PYTHONDONTWRITEBYTECODE=1 cmake --build ${bin} --target omp --parallel ${OMP_BUILD_JOBS}"
    INSTALL_COMMAND ""
  )
  ExternalProject_Add_StepDependencies(${name} build ${OMP_SRC_ROOT}/LLVM_COMMIT)
endfunction()

set(OMP_SHARED_LIB ${OMP_SHARED_BUILD_SRC_DIR}/${OMP_SHARED_NAME})
# On Linux, libomp's version script (exports_so.txt) exports only its C API.
# On macOS nothing limits the exports, and libomp's weak C++ template
# instances (e.g. __kmp_suspend_32<...>) would be exported: dyld merges weak
# definitions across images, so another libomp in the process (PyTorch's)
# could take them over, the crash that #3736 fixed for the static copy.
set(OMP_SHARED_ARGS "-DLIBOMP_ENABLE_SHARED=ON -DLIBOMP_LIB_NAME=libompruntime")
if (APPLE)
  string(APPEND OMP_SHARED_ARGS
    " '-DCMAKE_SHARED_LINKER_FLAGS=-Wl,-unexported_symbol,__Z*'")
endif()
add_libomp_build(OMompShared shared "${OMP_SHARED_ARGS}")
set(OMP_COPY_COMMANDS
  COMMAND ${CMAKE_COMMAND} -E copy_if_different
          ${OMP_SHARED_LIB} ${ONNX_MLIR_LIBRARY_PATH}/${OMP_SHARED_NAME})
set(OMP_DEPENDS OMompShared)
set(OMP_BYPRODUCTS ${OMP_SHARED_LIB})

if (NOT ONNX_MLIR_ENABLE_PYRUNTIME_LIGHT)
  set(OMP_STATIC_LIB ${OMP_TOPDIR}/libomp-static/openmp/runtime/src/libomp.a)
  add_libomp_build(OMomp static "-DLIBOMP_ENABLE_SHARED=OFF")
  list(APPEND OMP_COPY_COMMANDS
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${OMP_STATIC_LIB} ${ONNX_MLIR_LIBRARY_PATH}/libompruntime.a)
  list(APPEND OMP_DEPENDS OMomp)
  list(APPEND OMP_BYPRODUCTS ${OMP_STATIC_LIB})
  install(FILES ${ONNX_MLIR_LIBRARY_PATH}/libompruntime.a DESTINATION lib)
endif()

add_custom_target(ompruntime
  ${OMP_COPY_COMMANDS}
  DEPENDS ${OMP_DEPENDS}
  BYPRODUCTS ${OMP_BYPRODUCTS}
  )
install(FILES ${ONNX_MLIR_LIBRARY_PATH}/${OMP_SHARED_NAME} DESTINATION lib)

message(STATUS "OpenMP support           : ON (third_party/llvm-openmp)")
