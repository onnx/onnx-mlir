# SPDX-License-Identifier: Apache-2.0

file(GENERATE
  OUTPUT ${CMAKE_LIBRARY_OUTPUT_DIRECTORY}/PyRuntime.py
  INPUT ${CMAKE_CURRENT_SOURCE_DIR}/PyRuntime.py
  )

file(GENERATE
  OUTPUT ${CMAKE_LIBRARY_OUTPUT_DIRECTORY}/PyOMCompile.py
  INPUT ${CMAKE_CURRENT_SOURCE_DIR}/PyOMCompile.py
  )

# TODO: Remove after we can build all systems using the new approach.
if (0)
# TODO: Remove pybind11::python_link_helper after cmake version bumped to 3.16+
if(NOT ONNX_MLIR_ENABLE_PYRUNTIME_LIGHT)
  add_onnx_mlir_library(OMPyExecutionSessionBase
    PyExecutionSessionBase.cpp

    EXCLUDE_FROM_OM_LIBS

    LINK_LIBS PUBLIC
    OMExecutionSession
    OMMlirUtilities
    pybind11::embed
    pybind11::python_link_helper
    )
else()
  add_compile_definitions(ENABLE_PYRUNTIME_LIGHT)
  add_onnx_mlir_library(OMPyExecutionSessionBase
    PyExecutionSessionBase.cpp

    EXCLUDE_FROM_OM_LIBS

    LINK_LIBS PUBLIC
    OMExecutionSession
    # ToFix: OMMlirUtilities used for float16 is temporarily excluded because
    # it need some support from LLVM.
    #OMMlirUtilities
    pybind11::embed
    pybind11::python_link_helper
  )
endif()


if(MSVC)
  target_link_libraries(OMPyExecutionSessionBase
    PRIVATE pybind11::windows_extras
  )
endif()
set_target_properties(OMPyExecutionSessionBase
  PROPERTIES
  POSITION_INDEPENDENT_CODE TRUE
  )
endif()

# When running on ubi8 image, shared lib backend tests fail with
# the following error:
#
#    [libprotobuf ERROR google/protobuf/descriptor_database.cc:641] File already exists in database: onnx/onnx-ml.proto
#    [libprotobuf FATAL google/protobuf/descriptor.cc:1371] CHECK failed: GeneratedDatabase()->Add(encoded_file_descriptor, size):
#    terminate called after throwing an instance of 'google::protobuf::FatalException'
#      what():  CHECK failed: GeneratedDatabase()->Add(encoded_file_descriptor, size):
#    Aborted (core dumped)
#
# This is because test.py loads (among others) the following
# two .so shared libs:
#
#   - onnx_cpp2py_export.cpython-39-s390x-linux-gnu.so
#     (import onnx)
#   - PyRuntimeC.cpython-39-s390x-linux-gnu.so
#     (from PyRuntimeC import OMExecutionSession)
#
# Both libs share the same libprotobuf.so when loaded by test.py.
# However, they were both built with the same onnx-ml.pb.cc generated
# from onnx-ml.proto and the protobuf runtime requires all compiled-in
# .proto files have unique names. Hence the error.
#
# PyRuntimeC doesn't really need onnx beyond the onnx::TensorProto::*
# types so we remove onnx from its target_link_libraries. But that
# also removes some of the compile definitions and include directories
# which we add back through target_compile_definitions and
# target_include_directories.


pybind11_add_module(PyRuntimeC PyExecutionSession.cpp)
target_compile_options(PyRuntimeC
  PRIVATE
  $<$<OR:$<CXX_COMPILER_ID:Clang>,$<CXX_COMPILER_ID:AppleClang>,$<CXX_COMPILER_ID:GNU>>:-frtti -fexceptions>
  $<$<CXX_COMPILER_ID:MSVC>:/EHsc /GR>
  )

# Link OMSmallFPConversion for float16 support.
# This library contains only C code (SmallFPConversion.c) and has no LLVM dependencies,
# so float16 support is now available in both full and light modes.
target_link_libraries(PyRuntimeC
  PRIVATE
  OMExecutionSession
  OMSmallFPConversion
  )

llvm_update_compile_flags(PyRuntimeC)
# The shared OpenMP runtime goes next to PyRuntimeC (installed below), which
# loads it before any model.
if (OMP_SUPPORTED)
  add_dependencies(PyRuntimeC ompruntime)
endif()

install(TARGETS PyRuntimeC
  DESTINATION lib
  )

# Install targets for pip/scikit-build-core: place compiled extensions and
# Python wrappers into the om_pyrt package layout so that "pip install ."
# from the repo root produces a working wheel.
if (SKBUILD)
  install(TARGETS PyRuntimeC
    LIBRARY DESTINATION om_pyrt/libs
    COMPONENT om_pyrt
  )
  install(FILES
    ${CMAKE_CURRENT_SOURCE_DIR}/PyRuntime.py
    ${CMAKE_CURRENT_SOURCE_DIR}/PyOMCompile.py
    DESTINATION om_pyrt
    COMPONENT om_pyrt
  )
  # Shared OpenMP runtime, loaded by PyRuntimeC before any model. In the
  # package it sits next to PyRuntimeC, not in an onnx-mlir/ subdirectory:
  # om_pyrt/libs is private already.
  if (OMP_SUPPORTED)
    install(FILES
      ${ONNX_MLIR_LIBRARY_PATH}/${OMP_SHARED_SUBDIR}/${OMP_SHARED_NAME}
      DESTINATION om_pyrt/libs
      COMPONENT om_pyrt
    )
  endif()
endif()

# Target to prepare om_pyrt package
add_custom_target(OMCreateOMPyRtPackage
        COMMAND rm -rf ${CMAKE_CURRENT_BINARY_DIR}/om_pyrt
        COMMAND cp -r ${CMAKE_CURRENT_SOURCE_DIR}/om_pyrt ${CMAKE_CURRENT_BINARY_DIR}
	COMMAND cp ${CMAKE_CURRENT_SOURCE_DIR}/PyRuntime.py ${CMAKE_CURRENT_BINARY_DIR}/om_pyrt/src/om_pyrt
	COMMAND cp ${CMAKE_CURRENT_SOURCE_DIR}/PyOMCompile.py ${CMAKE_CURRENT_BINARY_DIR}/om_pyrt/src/om_pyrt
        COMMAND mkdir -p ${CMAKE_CURRENT_BINARY_DIR}/om_pyrt/src/om_pyrt/libs
        COMMAND cp ${ONNX_MLIR_BIN_ROOT}/${CMAKE_BUILD_TYPE}/lib/PyRuntimeC.*.so ${CMAKE_CURRENT_BINARY_DIR}/om_pyrt/src/om_pyrt/libs
        COMMAND cp ${ONNX_MLIR_BIN_ROOT}/${CMAKE_BUILD_TYPE}/lib/PyOMCompileC.*.so ${CMAKE_CURRENT_BINARY_DIR}/om_pyrt/src/om_pyrt/libs
        DEPENDS PyRuntimeC PyOMCompileC
     )
# Shared OpenMP runtime, loaded by PyRuntimeC before any model.
if (OMP_SUPPORTED)
  add_custom_command(TARGET OMCreateOMPyRtPackage POST_BUILD
    COMMAND cp ${ONNX_MLIR_BIN_ROOT}/${CMAKE_BUILD_TYPE}/lib/${OMP_SHARED_SUBDIR}/${OMP_SHARED_NAME} ${CMAKE_CURRENT_BINARY_DIR}/om_pyrt/src/om_pyrt/libs
  )
endif()

# Target to run om_pyrt package with newly built PyRuntimeC, not the new
# model.so yet.
add_custom_target(OMTestOMPyRtPackage
        COMMAND pip uninstall -y om_pyrt
        COMMAND pip install -e ${CMAKE_CURRENT_BINARY_DIR}/om_pyrt
        COMMAND python ${CMAKE_CURRENT_BINARY_DIR}/om_pyrt/tests/helloworld.py
        DEPENDS OMCreateOMPyRtPackage
     )

# Target to prepare OMPyCompile package
if (ONNX_MLIR_STANDALONE_DIR)
    add_custom_target(OMCreateOMPyCompilePackage
        COMMAND rm -rf ${CMAKE_CURRENT_BINARY_DIR}/OMPyCompile
        COMMAND cp -r ${CMAKE_CURRENT_SOURCE_DIR}/OMPyCompile ${CMAKE_CURRENT_BINARY_DIR}
	COMMAND mkdir -p ${CMAKE_CURRENT_BINARY_DIR}/OMPyCompile/src/OMPyCompile/lib
	COMMAND mkdir -p ${CMAKE_CURRENT_BINARY_DIR}/OMPyCompile/src/OMPyCompile/bin
	COMMAND cp ${ONNX_MLIR_STANDALONE_DIR}/bin/onnx-mlir ${CMAKE_CURRENT_BINARY_DIR}/OMPyCompile/src/OMPyCompile/bin
	COMMAND cp ${ONNX_MLIR_STANDALONE_DIR}/bin/llc ${CMAKE_CURRENT_BINARY_DIR}/OMPyCompile/src/OMPyCompile/bin
	COMMAND cp ${ONNX_MLIR_STANDALONE_DIR}/bin/opt ${CMAKE_CURRENT_BINARY_DIR}/OMPyCompile/src/OMPyCompile/bin
	COMMAND cp ${ONNX_MLIR_STANDALONE_DIR}/lib/libcruntime.a ${CMAKE_CURRENT_BINARY_DIR}/OMPyCompile/src/OMPyCompile/lib
	COMMAND cp ${ONNX_MLIR_STANDALONE_DIR}/lib/libompruntime.a ${CMAKE_CURRENT_BINARY_DIR}/OMPyCompile/src/OMPyCompile/lib
	# Both forms: models link the shared one by default (--omp-runtime). The
	# compiler looks for it in lib/onnx-mlir, as in an install.
	COMMAND mkdir -p ${CMAKE_CURRENT_BINARY_DIR}/OMPyCompile/src/OMPyCompile/lib/${OMP_SHARED_SUBDIR}
	COMMAND cp ${ONNX_MLIR_STANDALONE_DIR}/lib/${OMP_SHARED_SUBDIR}/${OMP_SHARED_NAME} ${CMAKE_CURRENT_BINARY_DIR}/OMPyCompile/src/OMPyCompile/lib/${OMP_SHARED_SUBDIR}
	COMMAND cp ${ONNX_MLIR_STANDALONE_DIR}/lib/libzdnn.a ${CMAKE_CURRENT_BINARY_DIR}/OMPyCompile/src/OMPyCompile/lib
	COMMAND cp ${ONNX_MLIR_STANDALONE_DIR}/lib/libRuntimeNNPA.a ${CMAKE_CURRENT_BINARY_DIR}/OMPyCompile/src/OMPyCompile/lib
     )
endif()

pybind11_add_module(PyOMCompileC PyOMCompile.cpp)
target_compile_options(PyOMCompileC
  PRIVATE
  $<$<OR:$<CXX_COMPILER_ID:Clang>,$<CXX_COMPILER_ID:AppleClang>,$<CXX_COMPILER_ID:GNU>>:-frtti -fexceptions>
  $<$<CXX_COMPILER_ID:MSVC>:/EHsc /GR>
  )
target_link_libraries(PyOMCompileC
  PRIVATE
  OMCompile
  )
llvm_update_compile_flags(PyOMCompileC)

install(TARGETS PyOMCompileC
  DESTINATION lib
  )

if (SKBUILD)
  install(TARGETS PyOMCompileC
    LIBRARY DESTINATION om_pyrt/libs
    COMPONENT om_pyrt
  )
endif()

