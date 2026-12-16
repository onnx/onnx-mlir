# SPDX-License-Identifier: Apache-2.0

if(OMP_SUPPORTED)
  set(OMP_TOPDIR ${CMAKE_CURRENT_BINARY_DIR})
  set_directory_properties(PROPERTIES EP_BASE ${OMP_TOPDIR})
  set(OPENMP_SOURCE_DIR ${LLVM_BUILD_MAIN_SRC_DIR}/../runtimes)

  # The OpenMP runtime is configured as a separate project, so it does not see
  # the -w that ONNX_MLIR_SUPPRESS_THIRD_PARTY_WARNINGS adds for third_party
  # code. Pass it explicitly.
  set(OMP_EXTRA_CMAKE_ARGS "")
  if (ONNX_MLIR_SUPPRESS_THIRD_PARTY_WARNINGS AND
      CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set(OMP_EXTRA_CMAKE_ARGS "-DCMAKE_C_FLAGS=-w -DCMAKE_CXX_FLAGS=-w")
  endif()

  include(ExternalProject)
  ExternalProject_Add(OMomp
    DOWNLOAD_DIR "."
    BINARY_DIR ${OMP_TOPDIR}/openmp-build
    INSTALL_DIR ${OMP_TOPDIR}/install
    STAMP_DIR ${OMP_TOPDIR}/stamp
    TMP_DIR ${OMP_TOPDIR}/tmp

    DOWNLOAD_COMMAND ""
    # Build with LIBOMP_ENABLE_SHARED=OFF so that libomp.a can be embedded into model.so
    # Since OpenMP is not exposed in the LLVM build directory, it must be configured
    # and built separately in its own build directory
    CONFIGURE_COMMAND sh -c "CC=${CMAKE_C_COMPILER} CXX=${CMAKE_CXX_COMPILER} \
                             cmake -G Ninja -S ${OPENMP_SOURCE_DIR} \
                                -B ${OMP_TOPDIR}/openmp-build \
                                -DCMAKE_BUILD_TYPE=Release \
                                -DLIBOMP_ENABLE_SHARED=OFF \
                                -DLLVM_ENABLE_RUNTIMES=openmp \
                                ${OMP_EXTRA_CMAKE_ARGS}"

    BUILD_COMMAND sh -c "cmake --build ${OMP_TOPDIR}/openmp-build --target omp"
    INSTALL_COMMAND ""
  )

  # Shared build of the same runtime, named libompruntime.so (.dylib on macOS),
  # so that all models in a process share one OpenMP runtime (one thread pool,
  # one place list) instead of each embedding its own copy. The name keeps it
  # apart from any system or PyTorch libomp.so: a model never binds to an
  # OpenMP runtime we did not build. libomp's own version script and exports
  # are kept. Models link it unless compiled with --omp-runtime=static.
  set(OMP_SHARED_NAME
      libompruntime${CMAKE_SHARED_LIBRARY_SUFFIX})
  # On Linux, libomp's version script (exports_so.txt) exports only its C API.
  # On macOS nothing limits the exports, and libomp's weak C++ template
  # instances (e.g. __kmp_suspend_32<...>) would be exported: dyld merges weak
  # definitions across images, so another libomp in the process (PyTorch's)
  # could take them over, the crash that #3736 fixed for the static copy.
  set(OMP_SHARED_EXTRA_CMAKE_ARGS "")
  if (APPLE)
    set(OMP_SHARED_EXTRA_CMAKE_ARGS
        "'-DCMAKE_SHARED_LINKER_FLAGS=-Wl,-unexported_symbol,__Z*'")
  endif()
  ExternalProject_Add(OMompShared
    DOWNLOAD_DIR "."
    BINARY_DIR ${OMP_TOPDIR}/openmp-build-shared
    INSTALL_DIR ${OMP_TOPDIR}/install-shared
    STAMP_DIR ${OMP_TOPDIR}/stamp-shared
    TMP_DIR ${OMP_TOPDIR}/tmp-shared

    DOWNLOAD_COMMAND ""
    CONFIGURE_COMMAND sh -c "CC=${CMAKE_C_COMPILER} CXX=${CMAKE_CXX_COMPILER} \
                             cmake -G Ninja -S ${OPENMP_SOURCE_DIR} \
                                -B ${OMP_TOPDIR}/openmp-build-shared \
                                -DCMAKE_BUILD_TYPE=Release \
                                -DLIBOMP_ENABLE_SHARED=ON \
                                -DLIBOMP_LIB_NAME=libompruntime \
                                -DLLVM_ENABLE_RUNTIMES=openmp \
                                ${OMP_SHARED_EXTRA_CMAKE_ARGS} \
                                ${OMP_EXTRA_CMAKE_ARGS}"

    BUILD_COMMAND sh -c "cmake --build ${OMP_TOPDIR}/openmp-build-shared --target omp"
    INSTALL_COMMAND ""
  )

  add_custom_target(ompruntime
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${OMP_TOPDIR}/openmp-build/openmp/runtime/src/libomp.a ${ONNX_MLIR_LIBRARY_PATH}/libompruntime.a
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${OMP_TOPDIR}/openmp-build-shared/openmp/runtime/src/${OMP_SHARED_NAME} ${ONNX_MLIR_LIBRARY_PATH}/${OMP_SHARED_NAME}
    DEPENDS OMomp OMompShared
    BYPRODUCTS ${OMP_TOPDIR}/openmp-build/openmp/runtime/src/libomp.a
               ${OMP_TOPDIR}/openmp-build-shared/openmp/runtime/src/${OMP_SHARED_NAME}
  )

  install(FILES ${ONNX_MLIR_LIBRARY_PATH}/libompruntime.a DESTINATION lib)
  install(FILES ${ONNX_MLIR_LIBRARY_PATH}/${OMP_SHARED_NAME} DESTINATION lib)

  message(STATUS "OpenMP support           : ON")
else()
  message(STATUS "OpenMP support           : OFF")
endif()
