# SPDX-License-Identifier: Apache-2.0

set(LLVM_TARGET_DEFINITIONS Passes.td)
mlir_tablegen(Passes.h.inc -gen-pass-decls -name ONNXToLinalg)
add_public_tablegen_target(OMONNXToLinalgPassIncGen)

add_onnx_mlir_library(OMONNXToLinalg
  ConvertONNXToLinalg.cpp
  DialectBuilder.cpp
  Math/MatMul.cpp
  NN/Conv.cpp
  Tensor/Concat.cpp
  Tensor/Constant.cpp
  Tensor/ConstantOfShape.cpp
  Tensor/Identity.cpp
  Tensor/Reshape.cpp
  Tensor/Shape.cpp
  Tensor/Transpose.cpp
  ONNXBufferizableOpInterface.cpp

  DEPENDS
  OMONNXToLinalgPassIncGen

  LINK_LIBS PUBLIC
  MLIRLinalgDialect
  MLIRTensorDialect
  MLIRArithDialect
  MLIRFuncDialect
  MLIRTransforms
  MLIRBufferizationDialect
  MLIRBufferizationTransforms
  OMONNXOps
  OMShapeInferenceOpInterface
  OMOptionUtils
  )

