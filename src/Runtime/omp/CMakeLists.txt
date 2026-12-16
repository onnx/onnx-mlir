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

  add_custom_target(ompruntime
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${OMP_TOPDIR}/openmp-build/openmp/runtime/src/libomp.a ${ONNX_MLIR_LIBRARY_PATH}/libompruntime.a
    DEPENDS OMomp
    BYPRODUCTS ${OMP_TOPDIR}/openmp-build/openmp/runtime/src/libomp.a
  )

  install(FILES ${ONNX_MLIR_LIBRARY_PATH}/libompruntime.a DESTINATION lib)

  message(STATUS "OpenMP support           : ON")
else()
  message(STATUS "OpenMP support           : OFF")
endif()
