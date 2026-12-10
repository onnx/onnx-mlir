// RUN: onnx-mlir-opt --convert-onnx-to-stablehlo %s --canonicalize -split-input-file | FileCheck %s

func.func @test_pad_constant(%arg0: tensor<1x3x5x5xf32>) -> tensor<1x3x7x7xf32> {
  %0 = onnx.Constant dense<[0, 0, 1, 1, 0, 0, 1, 1]> : tensor<8xi64>
  %1 = onnx.Constant dense<2.000000e+00> : tensor<f32>
  %2 = "onnx.NoValue"() {value} : () -> none
  %3 = "onnx.Pad"(%arg0, %0, %1, %2) {mode = "constant"} : (tensor<1x3x5x5xf32>, tensor<8xi64>, tensor<f32>, none) -> tensor<1x3x7x7xf32>
  return %3 : tensor<1x3x7x7xf32>
// CHECK-LABEL:  func.func @test_pad_constant(%arg0: tensor<1x3x5x5xf32>) -> tensor<1x3x7x7xf32> {
// CHECK-NEXT:  [[CST_:%.+]] = stablehlo.constant dense<2.000000e+00> : tensor<f32>
// CHECK-NEXT:  [[PAD_:%.+]] = stablehlo.pad %arg0, [[CST_]], low = [0, 0, 1, 1], high = [0, 0, 1, 1], interior = [0, 0, 0, 0] : (tensor<1x3x5x5xf32>, tensor<f32>) -> tensor<1x3x7x7xf32>
// CHECK-NEXT:  return [[PAD_]] : tensor<1x3x7x7xf32>
}

// -----

func.func @test_pad_constant_negative(%arg0: tensor<1x3x5x5xf32>) -> tensor<1x3x5x4xf32> {
  %0 = onnx.Constant dense<[0, 0, -1, 1, 0, 0, 1, -2]> : tensor<8xi64>
  %1 = onnx.Constant dense<2.000000e+00> : tensor<f32>
  %2 = "onnx.NoValue"() {value} : () -> none
  %3 = "onnx.Pad"(%arg0, %0, %1, %2) {mode = "constant"} : (tensor<1x3x5x5xf32>, tensor<8xi64>, tensor<f32>, none) -> tensor<1x3x5x4xf32>
  return %3 : tensor<1x3x5x4xf32>
// CHECK-LABEL:  func.func @test_pad_constant_negative(%arg0: tensor<1x3x5x5xf32>) -> tensor<1x3x5x4xf32> {
// CHECK-NEXT:  [[CST_:%.+]] = stablehlo.constant dense<2.000000e+00> : tensor<f32>
// CHECK-NEXT:  [[PAD_:%.+]] = stablehlo.pad %arg0, [[CST_]], low = [0, 0, -1, 1], high = [0, 0, 1, -2], interior = [0, 0, 0, 0] : (tensor<1x3x5x5xf32>, tensor<f32>) -> tensor<1x3x5x4xf32>
// CHECK-NEXT:  return [[PAD_]] : tensor<1x3x5x4xf32>
}

// -----

// A negative pad on a dynamic axis is not lowered.
func.func @test_pad_negative_dynamic_axis(%arg0: tensor<?x5xf32>) -> tensor<?x4xf32> {
  %0 = onnx.Constant dense<[-1, 0, 0, -1]> : tensor<4xi64>
  %1 = "onnx.NoValue"() {value} : () -> none
  %2 = "onnx.Pad"(%arg0, %0, %1, %1) {mode = "constant"} : (tensor<?x5xf32>, tensor<4xi64>, none, none) -> tensor<?x4xf32>
  return %2 : tensor<?x4xf32>
// CHECK-LABEL:  func.func @test_pad_negative_dynamic_axis
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<?x5xf32>) -> tensor<?x4xf32> {
// CHECK-DAG:       [[VAR_c_:%.+]] = stablehlo.constant dense<[-1, 0, 0, -1]> : tensor<4xi64>
// CHECK-DAG:       [[VAR_0_:%.+]] = "onnx.NoValue"() <{value}> : () -> none
// CHECK:           [[VAR_1_:%.+]] = "onnx.Pad"([[PARAM_0_]], [[VAR_c_]], [[VAR_0_]], [[VAR_0_]]) <{mode = "constant"}> : (tensor<?x5xf32>, tensor<4xi64>, none, none) -> tensor<?x4xf32>
// CHECK:           return [[VAR_1_]] : tensor<?x4xf32>
// CHECK:         }
}

// -----

// Negative pads that remove every element of an axis give an empty result.
func.func @test_pad_negative_whole_axis(%arg0: tensor<3xf32>) -> tensor<0xf32> {
  %0 = onnx.Constant dense<[-2, -1]> : tensor<2xi64>
  %1 = "onnx.NoValue"() {value} : () -> none
  %2 = "onnx.Pad"(%arg0, %0, %1, %1) {mode = "constant"} : (tensor<3xf32>, tensor<2xi64>, none, none) -> tensor<0xf32>
  return %2 : tensor<0xf32>
// CHECK-LABEL:  func.func @test_pad_negative_whole_axis(%arg0: tensor<3xf32>) -> tensor<0xf32> {
// CHECK-NEXT:  [[CST_:%.+]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
// CHECK-NEXT:  [[PAD_:%.+]] = stablehlo.pad %arg0, [[CST_]], low = [-2], high = [-1], interior = [0] : (tensor<3xf32>, tensor<f32>) -> tensor<0xf32>
// CHECK-NEXT:  return [[PAD_]] : tensor<0xf32>
}

// -----

// Pads that are known only at runtime are not lowered.
func.func @test_pad_runtime_pads(%arg0: tensor<3x3xf32>, %arg1: tensor<4xi64>) -> tensor<?x?xf32> {
  %0 = "onnx.NoValue"() {value} : () -> none
  %1 = "onnx.Pad"(%arg0, %arg1, %0, %0) {mode = "constant"} : (tensor<3x3xf32>, tensor<4xi64>, none, none) -> tensor<?x?xf32>
  return %1 : tensor<?x?xf32>
// CHECK-LABEL:  func.func @test_pad_runtime_pads
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<3x3xf32>, [[PARAM_1_:%.+]]: tensor<4xi64>) -> tensor<?x?xf32> {
// CHECK:           [[VAR_0_:%.+]] = "onnx.NoValue"() <{value}> : () -> none
// CHECK:           [[VAR_1_:%.+]] = "onnx.Pad"([[PARAM_0_]], [[PARAM_1_]], [[VAR_0_]], [[VAR_0_]]) <{mode = "constant"}> : (tensor<3x3xf32>, tensor<4xi64>, none, none) -> tensor<?x?xf32>
// CHECK:           return [[VAR_1_]] : tensor<?x?xf32>
// CHECK:         }
}
