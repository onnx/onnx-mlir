# SPDX-License-Identifier: Apache-2.0

# The model of the target machine: its vector, cost and parallel parts
# (MachineModel.hpp), set once from -march / -mcpu.
add_onnx_mlir_library(OMMachineModel
  CostModel.cpp
  GenericOps.cpp
  MachineModel.cpp
  ParallelModel.cpp
  VectorModel.cpp

  LINK_LIBS PUBLIC
  OMCompilerOptions
  MLIRIR
  LLVMTargetParser
  )
