# SPDX-License-Identifier: Apache-2.0

# The OpenMP runtime used by models compiled with --parallel and by zDNNx
# with ZDNNX_WITH_OMP: LLVM's libomp, built from llvm-project's sources at the
# commit in utils/clone-mlir.sh. Built in two forms:
#   lib/libompruntime.a: embedded, hidden, in models compiled with
#     --omp-runtime=static. Its own name: it is private to each model.
#   lib/onnx-mlir/libomp.so (.dylib on macOS; ONNX_MLIR_OMP_RUNTIME_NAME, see
#     OMOpenMP.cmake): linked by models compiled with --omp-runtime=shared,
#     and loaded by the runtimes before the models, so that all models in a
#     process share one OpenMP runtime (one thread pool, one place list).
#     libomp's own name, so that a libomp another library already loaded is
#     reused instead, and a library loaded later shares ours: two copies in
#     a process abort with "OMP: Error #15", whatever their names.
# The light (OMPyRt) build, which only runs models, builds only the shared one.
# OMP_SUPPORTED comes from OMOpenMP.cmake; how LLVM itself was built (with or
# without its OpenMP runtime) does not matter.

if(NOT OMP_SUPPORTED)
  message(STATUS "OpenMP support           : OFF")
  return()
endif()

# OMP_TOPDIR (this build dir) and OMP_PRODUCT_SUBDIR come from OMOpenMP.cmake.
set_directory_properties(PROPERTIES EP_BASE ${OMP_TOPDIR})
include(ExternalProject)

# The llvm-project commit onnx-mlir builds against.
file(STRINGS ${ONNX_MLIR_SRC_ROOT}/utils/clone-mlir.sh OMP_LLVM_COMMIT
  REGEX "git checkout [0-9a-f]+" LIMIT_COUNT 1)
string(REGEX REPLACE ".*git checkout ([0-9a-f]+).*" "\\1"
  OMP_LLVM_COMMIT "${OMP_LLVM_COMMIT}")

# Where libomp's sources come from, in this order:
#   1. ONNX_MLIR_LLVM_PROJECT_DIR, if set: any llvm-project checkout.
#   2. The llvm-project source tree that LLVM was built from (full build).
#   3. Otherwise (the light build, or an installed LLVM): fetched at
#      OMP_LLVM_COMMIT into the build dir by fetch-libomp-sources.sh, a
#      shallow, sparse checkout of the few directories libomp's build reads.
set(ONNX_MLIR_LLVM_PROJECT_DIR "" CACHE PATH
  "llvm-project checkout to build the OpenMP runtime from (default: the one \
LLVM was built from, else fetched)")
set(ONNX_MLIR_LLVM_PROJECT_URL "https://github.com/llvm/llvm-project.git"
  CACHE STRING "Repository to fetch libomp's sources from, when needed")
set(OMP_SOURCE_DEPENDS "")
if (ONNX_MLIR_LLVM_PROJECT_DIR)
  set(OMP_LLVM_SRC ${ONNX_MLIR_LLVM_PROJECT_DIR})
  if (NOT EXISTS ${OMP_LLVM_SRC}/openmp/runtime/src/kmp.h)
    message(FATAL_ERROR "ONNX_MLIR_LLVM_PROJECT_DIR=${OMP_LLVM_SRC} is not an "
      "llvm-project checkout (no openmp/runtime/src/kmp.h).")
  endif()
  set(OMP_SOURCE_NOTE "${OMP_LLVM_SRC}")
elseif (LLVM_BUILD_MAIN_SRC_DIR AND
        EXISTS ${LLVM_BUILD_MAIN_SRC_DIR}/../openmp/runtime/src/kmp.h)
  get_filename_component(OMP_LLVM_SRC ${LLVM_BUILD_MAIN_SRC_DIR}/.. ABSOLUTE)
  set(OMP_SOURCE_NOTE "${OMP_LLVM_SRC}")
else()
  find_package(Git)
  if (NOT GIT_FOUND OR GIT_VERSION_STRING VERSION_LESS 2.25)
    message(FATAL_ERROR "The OpenMP runtime is built from llvm-project's "
      "sources, fetched with git 2.25 or later, which was not found. Install "
      "git, or point -DONNX_MLIR_LLVM_PROJECT_DIR to an llvm-project "
      "checkout, or build without it with -DONNX_MLIR_ENABLE_OPENMP=OFF.")
  endif()
  set(OMP_LLVM_SRC ${OMP_TOPDIR}/llvm-project)
  ExternalProject_Add(OMompSource
    DOWNLOAD_DIR "."
    STAMP_DIR ${OMP_TOPDIR}/stamp-source
    TMP_DIR ${OMP_TOPDIR}/tmp-source
    DOWNLOAD_COMMAND sh ${CMAKE_CURRENT_SOURCE_DIR}/fetch-libomp-sources.sh
                     ${OMP_LLVM_COMMIT} ${OMP_LLVM_SRC}
                     ${ONNX_MLIR_LLVM_PROJECT_URL}
    CONFIGURE_COMMAND ""
    BUILD_COMMAND ""
    INSTALL_COMMAND ""
  )
  set(OMP_SOURCE_DEPENDS OMompSource)
  set(OMP_SOURCE_NOTE "fetched llvm-project ${OMP_LLVM_COMMIT}")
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
# tests, tools or docs; libomp's Python tools write no __pycache__ into the
# sources), without OMPT (the tools interface; also turns off libompd, which
# needs it). A new commit in utils/clone-mlir.sh makes the build step rerun;
# the libomp build itself is incremental.
function(add_libomp_build name kind extra_args)
  set(bin ${OMP_TOPDIR}/libomp-${kind})
  ExternalProject_Add(${name}
    DEPENDS ${OMP_SOURCE_DEPENDS}
    DOWNLOAD_DIR "."
    BINARY_DIR ${bin}
    STAMP_DIR ${OMP_TOPDIR}/stamp-${kind}
    TMP_DIR ${OMP_TOPDIR}/tmp-${kind}
    DOWNLOAD_COMMAND ""
    # The configure step runs again only when its command changes (e.g. a
    # new source dir); start from a fresh cache, since cmake refuses to reuse
    # one made for another source dir.
    CONFIGURE_COMMAND sh -c "rm -rf ${bin}/CMakeCache.txt ${bin}/CMakeFiles && \
                             CC=${CMAKE_C_COMPILER} CXX=${CMAKE_CXX_COMPILER} \
                             PYTHONDONTWRITEBYTECODE=1 \
                             cmake -G '${CMAKE_GENERATOR}' \
                                -S ${OMP_LLVM_SRC}/runtimes -B ${bin} \
                                -DCMAKE_BUILD_TYPE=Release \
                                -DLLVM_ENABLE_RUNTIMES=openmp \
                                -DLIBOMP_OMPT_SUPPORT=OFF \
                                -DOPENMP_ENABLE_OMPT_TOOLS=OFF \
                                ${extra_args} ${OMP_EXTRA_CMAKE_ARGS}"
    BUILD_COMMAND sh -c "PYTHONDONTWRITEBYTECODE=1 cmake --build ${bin} --target omp --parallel ${OMP_BUILD_JOBS}"
    INSTALL_COMMAND ""
  )
  ExternalProject_Add_StepDependencies(${name} build
    ${ONNX_MLIR_SRC_ROOT}/utils/clone-mlir.sh)
endfunction()

set(OMP_SHARED_LIB
  ${OMP_TOPDIR}/libomp-shared/${OMP_PRODUCT_SUBDIR}/${OMP_SHARED_NAME})
# On Linux, libomp's version script (exports_so.txt) exports only its C API.
# On macOS nothing limits the exports, and libomp's weak C++ template
# instances (e.g. __kmp_suspend_32<...>) would be exported: dyld merges weak
# definitions across images, so another libomp in the process (PyTorch's)
# could take them over, the crash that #3736 fixed for the static copy.
set(OMP_SHARED_ARGS
  "-DLIBOMP_ENABLE_SHARED=ON -DLIBOMP_LIB_NAME=${ONNX_MLIR_OMP_RUNTIME_NAME}")
if (APPLE)
  string(APPEND OMP_SHARED_ARGS
    " '-DCMAKE_SHARED_LINKER_FLAGS=-Wl,-unexported_symbol,__Z*'")
endif()
add_libomp_build(OMompShared shared "${OMP_SHARED_ARGS}")
# The shared one goes in its own subdirectory, lib/onnx-mlir (OMP_SHARED_SUBDIR,
# see OMOpenMP.cmake), in the build and install trees alike, so that it does
# not overwrite another package's libomp.so in a shared prefix. The rm drops
# the copy that earlier builds put in lib/ itself.
set(OMP_SHARED_DIR ${ONNX_MLIR_LIBRARY_PATH}/${OMP_SHARED_SUBDIR})
set(OMP_COPY_COMMANDS
  COMMAND ${CMAKE_COMMAND} -E make_directory ${OMP_SHARED_DIR}
  COMMAND ${CMAKE_COMMAND} -E copy_if_different
          ${OMP_SHARED_LIB} ${OMP_SHARED_DIR}/${OMP_SHARED_NAME}
  COMMAND ${CMAKE_COMMAND} -E rm -f
          ${ONNX_MLIR_LIBRARY_PATH}/${OMP_SHARED_NAME})
set(OMP_DEPENDS OMompShared)
set(OMP_BYPRODUCTS ${OMP_SHARED_LIB})

if (NOT ONNX_MLIR_ENABLE_PYRUNTIME_LIGHT)
  set(OMP_STATIC_LIB ${OMP_TOPDIR}/libomp-static/${OMP_PRODUCT_SUBDIR}/libomp.a)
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
install(FILES ${OMP_SHARED_DIR}/${OMP_SHARED_NAME}
  DESTINATION lib/${OMP_SHARED_SUBDIR})

message(STATUS "OpenMP support           : ON (libomp from ${OMP_SOURCE_NOTE})")
