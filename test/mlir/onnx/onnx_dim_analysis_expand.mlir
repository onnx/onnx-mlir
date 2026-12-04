// RUN: onnx-mlir-opt --onnx-dim-analysis %s -verify-diagnostics -o /dev/null

func.func @expand_dynamic_shape_length(
    %input: tensor<3xf32>, %shape: tensor<?xi64>) -> tensor<?x3xf32> {
  %result = "onnx.Expand"(%input, %shape) :
      (tensor<3xf32>, tensor<?xi64>) -> tensor<?x3xf32>
  return %result : tensor<?x3xf32>
}
