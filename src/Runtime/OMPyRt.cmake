# SPDX-License-Identifier: Apache-2.0

# The shared OpenMP runtime (libomp.so), for models compiled with
# --parallel; libomp's sources are fetched at the llvm-project commit in
# utils/clone-mlir.sh (see omp/CMakeLists.txt), no llvm-project needed.
add_subdirectory(omp)

# There is subdirectory python for om_pyrt or not is the same
add_subdirectory(python)

# Assumption here is that CRuntime is included in the .so. We may want to revisit this.
add_onnx_mlir_library(OMTensorUtils
  OMTensor.cpp
  OMTensorList.cpp
  OnnxDataType.cpp
  ${ONNX_MLIR_SRC_ROOT}/src/Support/SmallFPConversion.c

  DEPENDS 
  AcceleratorsInc

  LINK_LIBS PUBLIC

  EXCLUDE_FROM_OM_LIBS

  INCLUDE_DIRS PUBLIC
  ${ONNX_MLIR_SRC_ROOT}/include
  )
set_target_properties(OMTensorUtils
  PROPERTIES
  POSITION_INDEPENDENT_CODE TRUE
  )

add_onnx_mlir_library(OMDebugRuntime
  OMTensorHelper.cpp
  OMTensorListHelper.cpp

  EXCLUDE_FROM_OM_LIBS

  LINK_LIBS PUBLIC
  OMTensorUtils
  OMSmallFPConversion

  INCLUDE_DIRS PUBLIC
  OMTensorUtils
  ${ONNX_MLIR_SRC_ROOT}/include
  )
set_target_properties(OMDebugRuntime
  PROPERTIES
  POSITION_INDEPENDENT_CODE TRUE
  )

add_onnx_mlir_library(OMExecutionSession
  ExecutionSession.cpp
  OMOMPRuntimeLoader.c

  EXCLUDE_FROM_OM_LIBS

  LINK_LIBS PUBLIC
  OMTensorUtils
  OMDebugRuntime
  # Needed?
  OMSmallFPConversion
  )
set_target_properties(OMExecutionSession
  PROPERTIES
  POSITION_INDEPENDENT_CODE TRUE
  )

# The shared OpenMP runtime's name (see src/Runtime/omp/OMOpenMP.cmake).
target_compile_definitions(OMExecutionSession PRIVATE ${OMP_RUNTIME_NAME_DEFINITION})

# For linux, the dynamic library (dl) is used directly, while for Windows,
# LLVMSupport is used for locks when dynamic library is loaded. 
if(WIN32)
  target_link_libraries(OMEexecutionSession PRIVATE 
    LLVMSupport
  )
else()
  target_link_libraries(OMExecutionSession PRIVATE dl pthread)
endif()
