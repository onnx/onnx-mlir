// RUN: onnx-mlir-opt --march=z16 --maccel=NNPA --shape-inference --rewrite-onnx-for-zhigh %s -split-input-file | FileCheck %s
// RUN: onnx-mlir-opt --march=z16 --maccel=NNPA --shape-inference --rewrite-onnx-for-zhigh --canonicalize %s -split-input-file | FileCheck --check-prefix=CANON %s
// RUN: onnx-mlir-opt --march=z16 --maccel=NNPA --rewrite-onnx-for-zhigh --shape-inference --canonicalize --constprop-onnx  --shape-inference %s --split-input-file | FileCheck --check-prefix=CONSTPROP %s

// Ground on z17: CPU reference vs NNPA.
// GROUND-ALL: --compile-args=--march=z17 --additional-test-compile-args=--maccel=NNPA

// -----

func.func @test_batchnorm_epsilon(%arg0: tensor<2x3x4x5xf32>, %arg1: tensor<3xf32>, %arg2: tensor<3xf32>, %arg3: tensor<3xf32>, %arg4: tensor<3xf32>) -> tensor<2x3x4x5xf32> {
  %0 = "onnx.BatchNormalizationInferenceMode"(%arg0, %arg1, %arg2, %arg3, %arg4) {epsilon = 0.00999999977 : f32} : (tensor<2x3x4x5xf32>, tensor<3xf32>, tensor<3xf32>, tensor<3xf32>, tensor<3xf32>) -> tensor<2x3x4x5xf32>
  return %0 : tensor<2x3x4x5xf32>

// CHECK-LABEL:  func @test_batchnorm_epsilon
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<2x3x4x5xf32>, [[PARAM_1_:%.+]]: tensor<3xf32>, [[PARAM_2_:%.+]]: tensor<3xf32>, [[PARAM_3_:%.+]]: tensor<3xf32>, [[PARAM_4_:%.+]]: tensor<3xf32>) -> tensor<2x3x4x5xf32> {
// CHECK-DAG:       [[VAR_0_:%.+]] = onnx.Constant dense<0.00999999977> : tensor<1xf32>
// CHECK-DAG:       [[VAR_1_:%.+]] = "onnx.Shape"([[PARAM_4_]]) <{start = 0 : si64}> : (tensor<3xf32>) -> tensor<1xi64>
// CHECK:           [[VAR_2_:%.+]] = "onnx.Expand"([[VAR_0_]], [[VAR_1_]]) : (tensor<1xf32>, tensor<1xi64>) -> tensor<3xf32>
// CHECK:           [[VAR_3_:%.+]] = "onnx.Add"([[PARAM_4_]], [[VAR_2_]]) : (tensor<3xf32>, tensor<3xf32>) -> tensor<3xf32>
// CHECK:           [[VAR_4_:%.+]] = "onnx.Sqrt"([[VAR_3_]]) : (tensor<3xf32>) -> tensor<3xf32>
// CHECK:           [[VAR_5_:%.+]] = "onnx.Div"([[PARAM_1_]], [[VAR_4_]]) : (tensor<3xf32>, tensor<3xf32>) -> tensor<3xf32>
// CHECK:           [[VAR_6_:%.+]] = "onnx.Mul"([[PARAM_3_]], [[VAR_5_]]) : (tensor<3xf32>, tensor<3xf32>) -> tensor<3xf32>
// CHECK-DAG:       [[VAR_7_:%.+]] = "onnx.Sub"([[PARAM_2_]], [[VAR_6_]]) : (tensor<3xf32>, tensor<3xf32>) -> tensor<3xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:       [[VAR_9_:%.+]] = "zhigh.Stick"([[PARAM_0_]]) <{layout = "NHWC"}> : (tensor<2x3x4x5xf32>) -> tensor<2x4x5x3xf16, #zhigh.layout<{dataLayout = "NHWC"}>>
// CHECK-DAG:       [[VAR_10_:%.+]] = "zhigh.Stick"([[VAR_5_]]) <{layout = "1D"}> : (tensor<3xf32>) -> tensor<3xf16, #zhigh.layout<{dataLayout = "1D"}>>
// CHECK-DAG:       [[VAR_11_:%.+]] = "zhigh.Stick"([[VAR_7_]]) <{layout = "1D"}> : (tensor<3xf32>) -> tensor<3xf16, #zhigh.layout<{dataLayout = "1D"}>>
// CHECK:           [[VAR_12_:%.+]] = "zhigh.BatchNorm"([[VAR_9_]], [[VAR_10_]], [[VAR_11_]]) : (tensor<2x4x5x3xf16, #zhigh.layout<{dataLayout = "NHWC"}>>, tensor<3xf16, #zhigh.layout<{dataLayout = "1D"}>>, tensor<3xf16, #zhigh.layout<{dataLayout = "1D"}>>) -> tensor<2x4x5x3xf16, #zhigh.layout<{dataLayout = "NHWC"}>>
// CHECK:           [[VAR_13_:%.+]] = "zhigh.Unstick"([[VAR_12_]]) : (tensor<2x4x5x3xf16, #zhigh.layout<{dataLayout = "NHWC"}>>) -> tensor<2x3x4x5xf32>
// CHECK:           return [[VAR_13_]] : tensor<2x3x4x5xf32>
// CHECK:         }
}

// -----

func.func @test_batchnorm_5d_not_lowered(%arg0: tensor<2x3x4x5x6xf32>, %arg1: tensor<3xf32>, %arg2: tensor<3xf32>, %arg3: tensor<3xf32>, %arg4: tensor<3xf32>) -> tensor<2x3x4x5x6xf32> {
  %0 = "onnx.BatchNormalizationInferenceMode"(%arg0, %arg1, %arg2, %arg3, %arg4) {epsilon = 0.00999999977 : f32} : (tensor<2x3x4x5x6xf32>, tensor<3xf32>, tensor<3xf32>, tensor<3xf32>, tensor<3xf32>) -> tensor<2x3x4x5x6xf32>
  return %0 : tensor<2x3x4x5x6xf32>

// CHECK-LABEL: test_batchnorm_5d_not_lowered
// CHECK: "onnx.BatchNormalizationInferenceMode"
}

// -----

func.func @test_add_expand_constant_lhs(%arg0: tensor<128x256xf32>) -> (tensor<128x256xf32>) {
  %cst = onnx.Constant dense<[1.0]> : tensor<1xf32>
  %0 = "onnx.Add"(%cst, %arg0) : (tensor<1xf32>, tensor<128x256xf32>) -> tensor<128x256xf32>
  return %0 : tensor<128x256xf32>

// CHECK-LABEL:  func.func @test_add_expand_constant_lhs
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<128x256xf32>) -> tensor<128x256xf32> {
// CHECK-DAG:       [[VAR_0_:%.+]] = onnx.Constant dense<1.000000e+00> : tensor<1xf32>
// CHECK-DAG:       [[VAR_1_:%.+]] = "onnx.Shape"([[PARAM_0_]]) <{start = 0 : si64}> : (tensor<128x256xf32>) -> tensor<2xi64>
// CHECK:           [[VAR_2_:%.+]] = "onnx.Expand"([[VAR_0_]], [[VAR_1_]]) : (tensor<1xf32>, tensor<2xi64>) -> tensor<128x256xf32>
// CHECK:           [[VAR_3_:%.+]] = "onnx.Add"([[PARAM_0_]], [[VAR_2_]]) : (tensor<128x256xf32>, tensor<128x256xf32>) -> tensor<128x256xf32>
// CHECK:           return [[VAR_3_]] : tensor<128x256xf32>
// CHECK:         }
}

// -----

func.func @test_add_expand_constant_rhs(%arg0: tensor<128x256xf32>) -> (tensor<128x256xf32>) {
  %cst = onnx.Constant dense<[1.0]> : tensor<1xf32>
  %0 = "onnx.Add"(%arg0, %cst) : (tensor<128x256xf32>, tensor<1xf32>) -> tensor<128x256xf32>
  return %0 : tensor<128x256xf32>

// CHECK-LABEL:  func.func @test_add_expand_constant_rhs
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<128x256xf32>) -> tensor<128x256xf32> {
// CHECK-DAG:       [[VAR_0_:%.+]] = onnx.Constant dense<1.000000e+00> : tensor<1xf32>
// CHECK-DAG:       [[VAR_1_:%.+]] = "onnx.Shape"([[PARAM_0_]]) <{start = 0 : si64}> : (tensor<128x256xf32>) -> tensor<2xi64>
// CHECK:           [[VAR_2_:%.+]] = "onnx.Expand"([[VAR_0_]], [[VAR_1_]]) : (tensor<1xf32>, tensor<2xi64>) -> tensor<128x256xf32>
// CHECK:           [[VAR_3_:%.+]] = "onnx.Add"([[PARAM_0_]], [[VAR_2_]]) : (tensor<128x256xf32>, tensor<128x256xf32>) -> tensor<128x256xf32>
// CHECK:           return [[VAR_3_]] : tensor<128x256xf32>
// CHECK:         }
}

// -----

func.func @test_add_expand_constant_scalar(%arg0: tensor<128x256xf32>) -> (tensor<128x256xf32>) {
  %cst = onnx.Constant dense<1.0> : tensor<f32>
  %0 = "onnx.Add"(%arg0, %cst) : (tensor<128x256xf32>, tensor<f32>) -> tensor<128x256xf32>
  return %0 : tensor<128x256xf32>

// CHECK-LABEL:  func.func @test_add_expand_constant_scalar
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<128x256xf32>) -> tensor<128x256xf32> {
// CHECK-DAG:       [[VAR_0_:%.+]] = onnx.Constant dense<1.000000e+00> : tensor<f32>
// CHECK-DAG:       [[VAR_1_:%.+]] = "onnx.Shape"([[PARAM_0_]]) <{start = 0 : si64}> : (tensor<128x256xf32>) -> tensor<2xi64>
// CHECK:           [[VAR_2_:%.+]] = "onnx.Expand"([[VAR_0_]], [[VAR_1_]]) : (tensor<f32>, tensor<2xi64>) -> tensor<128x256xf32>
// CHECK:           [[VAR_3_:%.+]] = "onnx.Add"([[PARAM_0_]], [[VAR_2_]]) : (tensor<128x256xf32>, tensor<128x256xf32>) -> tensor<128x256xf32>
// CHECK:           return [[VAR_3_]] : tensor<128x256xf32>
// CHECK:         }
}

// -----

func.func @test_add_block_arg(%arg0: tensor<128x256xf32>, %arg1: tensor<1xf32>) -> (tensor<128x256xf32>) {
  %0 = "onnx.Add"(%arg0, %arg1) : (tensor<128x256xf32>, tensor<1xf32>) -> tensor<128x256xf32>
  return %0 : tensor<128x256xf32>

// CHECK-LABEL:  func.func @test_add_block_arg
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<128x256xf32>, [[PARAM_1_:%.+]]: tensor<1xf32>) -> tensor<128x256xf32> {
// CHECK:           [[VAR_0_:%.+]] = "onnx.Add"([[PARAM_0_]], [[PARAM_1_]]) : (tensor<128x256xf32>, tensor<1xf32>) -> tensor<128x256xf32>
// CHECK:           return [[VAR_0_]] : tensor<128x256xf32>
// CHECK:         }
}

// -----

// GROUND-THIS: --shape-info=0:128x2
func.func @test_add_dynamic_dims(%arg0: tensor<128x?xf32>) -> (tensor<128x2xf32>) {
  %cst = onnx.Constant dense<1.0> : tensor<2xf32>
  %0 = "onnx.Add"(%arg0, %cst) : (tensor<128x?xf32>, tensor<2xf32>) -> tensor<128x2xf32>
  return %0 : tensor<128x2xf32>

// CHECK-LABEL:  func.func @test_add_dynamic_dims
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<128x?xf32>) -> tensor<128x2xf32> {
// CHECK:           [[VAR_0_:%.+]] = "onnx.Add"({{.*}}, {{.*}}) : (tensor<128x?xf32>, tensor<2xf32>) -> tensor<128x2xf32>
// CHECK:           return [[VAR_0_]] : tensor<128x2xf32>
// CHECK:         }
}

// -----

func.func @test_div_expand_constant_lhs(%arg0: tensor<128x256xf32>) -> (tensor<128x256xf32>) {
  %cst = onnx.Constant dense<[1.0]> : tensor<1xf32>
  %0 = "onnx.Div"(%cst, %arg0) : (tensor<1xf32>, tensor<128x256xf32>) -> tensor<128x256xf32>
  return %0 : tensor<128x256xf32>

// CHECK-LABEL:  func.func @test_div_expand_constant_lhs
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<128x256xf32>) -> tensor<128x256xf32> {
// CHECK-DAG:       [[VAR_0_:%.+]] = onnx.Constant dense<1.000000e+00> : tensor<1xf32>
// CHECK-DAG:       [[VAR_1_:%.+]] = "onnx.Shape"([[PARAM_0_]]) <{start = 0 : si64}> : (tensor<128x256xf32>) -> tensor<2xi64>
// CHECK:           [[VAR_2_:%.+]] = "onnx.Expand"([[VAR_0_]], [[VAR_1_]]) : (tensor<1xf32>, tensor<2xi64>) -> tensor<128x256xf32>
// CHECK:           [[VAR_3_:%.+]] = "onnx.Div"([[VAR_2_]], [[PARAM_0_]]) : (tensor<128x256xf32>, tensor<128x256xf32>) -> tensor<128x256xf32>
// CHECK:           return [[VAR_3_]] : tensor<128x256xf32>
// CHECK:         }
}

// -----

func.func @test_div_expand_constant_rhs(%arg0: tensor<128x256xf32>) -> (tensor<128x256xf32>) {
  %cst = onnx.Constant dense<[1.0]> : tensor<1xf32>
  %0 = "onnx.Div"(%arg0, %cst) : (tensor<128x256xf32>, tensor<1xf32>) -> tensor<128x256xf32>
  return %0 : tensor<128x256xf32>

// CHECK-LABEL:  func.func @test_div_expand_constant_rhs
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<128x256xf32>) -> tensor<128x256xf32> {
// CHECK-DAG:       [[VAR_0_:%.+]] = onnx.Constant dense<1.000000e+00> : tensor<1xf32>
// CHECK-DAG:       [[VAR_1_:%.+]] = "onnx.Shape"([[PARAM_0_]]) <{start = 0 : si64}> : (tensor<128x256xf32>) -> tensor<2xi64>
// CHECK:           [[VAR_2_:%.+]] = "onnx.Expand"([[VAR_0_]], [[VAR_1_]]) : (tensor<1xf32>, tensor<2xi64>) -> tensor<128x256xf32>
// CHECK:           [[VAR_3_:%.+]] = "onnx.Div"([[PARAM_0_]], [[VAR_2_]]) : (tensor<128x256xf32>, tensor<128x256xf32>) -> tensor<128x256xf32>
// CHECK:           return [[VAR_3_]] : tensor<128x256xf32>
// CHECK:         }
}

// -----

func.func @test_div_expand_constant_scalar(%arg0: tensor<128x256xf32>) -> (tensor<128x256xf32>) {
  %cst = onnx.Constant dense<1.0> : tensor<f32>
  %0 = "onnx.Div"(%arg0, %cst) : (tensor<128x256xf32>, tensor<f32>) -> tensor<128x256xf32>
  return %0 : tensor<128x256xf32>

// CHECK-LABEL:  func.func @test_div_expand_constant_scalar
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<128x256xf32>) -> tensor<128x256xf32> {
// CHECK-DAG:       [[VAR_0_:%.+]] = onnx.Constant dense<1.000000e+00> : tensor<f32>
// CHECK-DAG:       [[VAR_1_:%.+]] = "onnx.Shape"([[PARAM_0_]]) <{start = 0 : si64}> : (tensor<128x256xf32>) -> tensor<2xi64>
// CHECK:           [[VAR_2_:%.+]] = "onnx.Expand"([[VAR_0_]], [[VAR_1_]]) : (tensor<f32>, tensor<2xi64>) -> tensor<128x256xf32>
// CHECK:           [[VAR_3_:%.+]] = "onnx.Div"([[PARAM_0_]], [[VAR_2_]]) : (tensor<128x256xf32>, tensor<128x256xf32>) -> tensor<128x256xf32>
// CHECK:           return [[VAR_3_]] : tensor<128x256xf32>
// CHECK:         }
}

// -----

func.func @test_div_block_arg(%arg0: tensor<128x256xf32>, %arg1: tensor<1xf32>) -> (tensor<128x256xf32>) {
  %0 = "onnx.Div"(%arg0, %arg1) : (tensor<128x256xf32>, tensor<1xf32>) -> tensor<128x256xf32>
  return %0 : tensor<128x256xf32>

// CHECK-LABEL:  func.func @test_div_block_arg
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<128x256xf32>, [[PARAM_1_:%.+]]: tensor<1xf32>) -> tensor<128x256xf32> {
// CHECK:           [[VAR_0_:%.+]] = "onnx.Div"([[PARAM_0_]], [[PARAM_1_]]) : (tensor<128x256xf32>, tensor<1xf32>) -> tensor<128x256xf32>
// CHECK:           return [[VAR_0_]] : tensor<128x256xf32>
// CHECK:         }
}

// -----

// GROUND-THIS: --shape-info=0:128x2
func.func @test_div_dynamic_dims(%arg0: tensor<128x?xf32>) -> (tensor<128x2xf32>) {
  %cst = onnx.Constant dense<1.0> : tensor<2xf32>
  %0 = "onnx.Div"(%arg0, %cst) : (tensor<128x?xf32>, tensor<2xf32>) -> tensor<128x2xf32>
  return %0 : tensor<128x2xf32>

// CHECK-LABEL:  func.func @test_div_dynamic_dims
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<128x?xf32>) -> tensor<128x2xf32> {
// CHECK:           [[VAR_0_:%.+]] = "onnx.Div"({{.*}}, {{.*}}) : (tensor<128x?xf32>, tensor<2xf32>) -> tensor<128x2xf32>
// CHECK:           return [[VAR_0_]] : tensor<128x2xf32>
// CHECK:         }
}

// -----

func.func @test_mul_expand_constant_lhs(%arg0: tensor<128x256xf32>) -> (tensor<128x256xf32>) {
  %cst = onnx.Constant dense<[1.0]> : tensor<1xf32>
  %0 = "onnx.Mul"(%cst, %arg0) : (tensor<1xf32>, tensor<128x256xf32>) -> tensor<128x256xf32>
  return %0 : tensor<128x256xf32>

// CHECK-LABEL:  func.func @test_mul_expand_constant_lhs
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<128x256xf32>) -> tensor<128x256xf32> {
// CHECK-DAG:       [[VAR_0_:%.+]] = onnx.Constant dense<1.000000e+00> : tensor<1xf32>
// CHECK-DAG:       [[VAR_1_:%.+]] = "onnx.Shape"([[PARAM_0_]]) <{start = 0 : si64}> : (tensor<128x256xf32>) -> tensor<2xi64>
// CHECK:           [[VAR_2_:%.+]] = "onnx.Expand"([[VAR_0_]], [[VAR_1_]]) : (tensor<1xf32>, tensor<2xi64>) -> tensor<128x256xf32>
// CHECK:           [[VAR_3_:%.+]] = "onnx.Mul"([[PARAM_0_]], [[VAR_2_]]) : (tensor<128x256xf32>, tensor<128x256xf32>) -> tensor<128x256xf32>
// CHECK:           return [[VAR_3_]] : tensor<128x256xf32>
// CHECK:         }
}

// -----

func.func @test_mul_expand_constant_rhs(%arg0: tensor<128x256xf32>) -> (tensor<128x256xf32>) {
  %cst = onnx.Constant dense<[1.0]> : tensor<1xf32>
  %0 = "onnx.Mul"(%arg0, %cst) : (tensor<128x256xf32>, tensor<1xf32>) -> tensor<128x256xf32>
  return %0 : tensor<128x256xf32>

// CHECK-LABEL:  func.func @test_mul_expand_constant_rhs
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<128x256xf32>) -> tensor<128x256xf32> {
// CHECK-DAG:       [[VAR_0_:%.+]] = onnx.Constant dense<1.000000e+00> : tensor<1xf32>
// CHECK-DAG:       [[VAR_1_:%.+]] = "onnx.Shape"([[PARAM_0_]]) <{start = 0 : si64}> : (tensor<128x256xf32>) -> tensor<2xi64>
// CHECK:           [[VAR_2_:%.+]] = "onnx.Expand"([[VAR_0_]], [[VAR_1_]]) : (tensor<1xf32>, tensor<2xi64>) -> tensor<128x256xf32>
// CHECK:           [[VAR_3_:%.+]] = "onnx.Mul"([[PARAM_0_]], [[VAR_2_]]) : (tensor<128x256xf32>, tensor<128x256xf32>) -> tensor<128x256xf32>
// CHECK:           return [[VAR_3_]] : tensor<128x256xf32>
// CHECK:         }
}

// -----

func.func @test_mul_expand_constant_scalar(%arg0: tensor<128x256xf32>) -> (tensor<128x256xf32>) {
  %cst = onnx.Constant dense<1.0> : tensor<f32>
  %0 = "onnx.Mul"(%arg0, %cst) : (tensor<128x256xf32>, tensor<f32>) -> tensor<128x256xf32>
  return %0 : tensor<128x256xf32>

// CHECK-LABEL:  func.func @test_mul_expand_constant_scalar
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<128x256xf32>) -> tensor<128x256xf32> {
// CHECK-DAG:       [[VAR_0_:%.+]] = onnx.Constant dense<1.000000e+00> : tensor<f32>
// CHECK-DAG:       [[VAR_1_:%.+]] = "onnx.Shape"([[PARAM_0_]]) <{start = 0 : si64}> : (tensor<128x256xf32>) -> tensor<2xi64>
// CHECK:           [[VAR_2_:%.+]] = "onnx.Expand"([[VAR_0_]], [[VAR_1_]]) : (tensor<f32>, tensor<2xi64>) -> tensor<128x256xf32>
// CHECK:           [[VAR_3_:%.+]] = "onnx.Mul"([[PARAM_0_]], [[VAR_2_]]) : (tensor<128x256xf32>, tensor<128x256xf32>) -> tensor<128x256xf32>
// CHECK:           return [[VAR_3_]] : tensor<128x256xf32>
// CHECK:         }
}

// -----

func.func @test_mul_block_arg(%arg0: tensor<128x256xf32>, %arg1: tensor<1xf32>) -> (tensor<128x256xf32>) {
  %0 = "onnx.Mul"(%arg0, %arg1) : (tensor<128x256xf32>, tensor<1xf32>) -> tensor<128x256xf32>
  return %0 : tensor<128x256xf32>

// CHECK-LABEL:  func.func @test_mul_block_arg
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<128x256xf32>, [[PARAM_1_:%.+]]: tensor<1xf32>) -> tensor<128x256xf32> {
// CHECK:           [[VAR_0_:%.+]] = "onnx.Mul"([[PARAM_0_]], [[PARAM_1_]]) : (tensor<128x256xf32>, tensor<1xf32>) -> tensor<128x256xf32>
// CHECK:           return [[VAR_0_]] : tensor<128x256xf32>
// CHECK:         }
}

// -----

// GROUND-THIS: --shape-info=0:128x2
func.func @test_mul_dynamic_dims(%arg0: tensor<128x?xf32>) -> (tensor<128x2xf32>) {
  %cst = onnx.Constant dense<1.0> : tensor<2xf32>
  %0 = "onnx.Mul"(%arg0, %cst) : (tensor<128x?xf32>, tensor<2xf32>) -> tensor<128x2xf32>
  return %0 : tensor<128x2xf32>

// CHECK-LABEL:  func.func @test_mul_dynamic_dims
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<128x?xf32>) -> tensor<128x2xf32> {
// CHECK:           [[VAR_0_:%.+]] = "onnx.Mul"({{.*}}, {{.*}}) : (tensor<128x?xf32>, tensor<2xf32>) -> tensor<128x2xf32>
// CHECK:           return [[VAR_0_]] : tensor<128x2xf32>
// CHECK:         }
}

// -----

func.func @test_sub_expand_constant_lhs(%arg0: tensor<128x256xf32>) -> (tensor<128x256xf32>) {
  %cst = onnx.Constant dense<[1.0]> : tensor<1xf32>
  %0 = "onnx.Sub"(%cst, %arg0) : (tensor<1xf32>, tensor<128x256xf32>) -> tensor<128x256xf32>
  return %0 : tensor<128x256xf32>

// CHECK-LABEL:  func.func @test_sub_expand_constant_lhs
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<128x256xf32>) -> tensor<128x256xf32> {
// CHECK-DAG:       [[VAR_0_:%.+]] = onnx.Constant dense<1.000000e+00> : tensor<1xf32>
// CHECK-DAG:       [[VAR_1_:%.+]] = "onnx.Shape"([[PARAM_0_]]) <{start = 0 : si64}> : (tensor<128x256xf32>) -> tensor<2xi64>
// CHECK:           [[VAR_2_:%.+]] = "onnx.Expand"([[VAR_0_]], [[VAR_1_]]) : (tensor<1xf32>, tensor<2xi64>) -> tensor<128x256xf32>
// CHECK:           [[VAR_3_:%.+]] = "onnx.Sub"([[VAR_2_]], [[PARAM_0_]]) : (tensor<128x256xf32>, tensor<128x256xf32>) -> tensor<128x256xf32>
// CHECK:           return [[VAR_3_]] : tensor<128x256xf32>
// CHECK:         }
}

// -----

func.func @test_sub_expand_constant_rhs(%arg0: tensor<128x256xf32>) -> (tensor<128x256xf32>) {
  %cst = onnx.Constant dense<[1.0]> : tensor<1xf32>
  %0 = "onnx.Sub"(%arg0, %cst) : (tensor<128x256xf32>, tensor<1xf32>) -> tensor<128x256xf32>
  return %0 : tensor<128x256xf32>

// CHECK-LABEL:  func.func @test_sub_expand_constant_rhs
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<128x256xf32>) -> tensor<128x256xf32> {
// CHECK-DAG:       [[VAR_0_:%.+]] = onnx.Constant dense<1.000000e+00> : tensor<1xf32>
// CHECK-DAG:       [[VAR_1_:%.+]] = "onnx.Shape"([[PARAM_0_]]) <{start = 0 : si64}> : (tensor<128x256xf32>) -> tensor<2xi64>
// CHECK:           [[VAR_2_:%.+]] = "onnx.Expand"([[VAR_0_]], [[VAR_1_]]) : (tensor<1xf32>, tensor<2xi64>) -> tensor<128x256xf32>
// CHECK:           [[VAR_3_:%.+]] = "onnx.Sub"([[PARAM_0_]], [[VAR_2_]]) : (tensor<128x256xf32>, tensor<128x256xf32>) -> tensor<128x256xf32>
// CHECK:           return [[VAR_3_]] : tensor<128x256xf32>
// CHECK:         }
}

// -----

func.func @test_sub_expand_constant_scalar(%arg0: tensor<128x256xf32>) -> (tensor<128x256xf32>) {
  %cst = onnx.Constant dense<1.0> : tensor<f32>
  %0 = "onnx.Sub"(%arg0, %cst) : (tensor<128x256xf32>, tensor<f32>) -> tensor<128x256xf32>
  return %0 : tensor<128x256xf32>

// CHECK-LABEL:  func.func @test_sub_expand_constant_scalar
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<128x256xf32>) -> tensor<128x256xf32> {
// CHECK-DAG:       [[VAR_0_:%.+]] = onnx.Constant dense<1.000000e+00> : tensor<f32>
// CHECK-DAG:       [[VAR_1_:%.+]] = "onnx.Shape"([[PARAM_0_]]) <{start = 0 : si64}> : (tensor<128x256xf32>) -> tensor<2xi64>
// CHECK:           [[VAR_2_:%.+]] = "onnx.Expand"([[VAR_0_]], [[VAR_1_]]) : (tensor<f32>, tensor<2xi64>) -> tensor<128x256xf32>
// CHECK:           [[VAR_3_:%.+]] = "onnx.Sub"([[PARAM_0_]], [[VAR_2_]]) : (tensor<128x256xf32>, tensor<128x256xf32>) -> tensor<128x256xf32>
// CHECK:           return [[VAR_3_]] : tensor<128x256xf32>
// CHECK:         }
}

// -----

func.func @test_sub_block_arg(%arg0: tensor<128x256xf32>, %arg1: tensor<1xf32>) -> (tensor<128x256xf32>) {
  %0 = "onnx.Sub"(%arg0, %arg1) : (tensor<128x256xf32>, tensor<1xf32>) -> tensor<128x256xf32>
  return %0 : tensor<128x256xf32>

// CHECK-LABEL:  func.func @test_sub_block_arg
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<128x256xf32>, [[PARAM_1_:%.+]]: tensor<1xf32>) -> tensor<128x256xf32> {
// CHECK:           [[VAR_0_:%.+]] = "onnx.Sub"([[PARAM_0_]], [[PARAM_1_]]) : (tensor<128x256xf32>, tensor<1xf32>) -> tensor<128x256xf32>
// CHECK:           return [[VAR_0_]] : tensor<128x256xf32>
// CHECK:         }
}

// -----

// GROUND-THIS: --shape-info=0:128x2
func.func @test_sub_dynamic_dims(%arg0: tensor<128x?xf32>) -> (tensor<128x2xf32>) {
  %cst = onnx.Constant dense<1.0> : tensor<2xf32>
  %0 = "onnx.Sub"(%arg0, %cst) : (tensor<128x?xf32>, tensor<2xf32>) -> tensor<128x2xf32>
  return %0 : tensor<128x2xf32>

// CHECK-LABEL:  func.func @test_sub_dynamic_dims
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<128x?xf32>) -> tensor<128x2xf32> {
// CHECK:           [[VAR_0_:%.+]] = "onnx.Sub"({{.*}}, {{.*}}) : (tensor<128x?xf32>, tensor<2xf32>) -> tensor<128x2xf32>
// CHECK:           return [[VAR_0_]] : tensor<128x2xf32>
// CHECK:         }
}

// -----

func.func @test_matmul(%arg0: tensor<4x12x256x256xf32>, %arg1: tensor<4x12x256x64xf32>) -> (tensor<4x12x256x64xf32>) {
    %0= "onnx.MatMul"(%arg0, %arg1) : (tensor<4x12x256x256xf32>, tensor<4x12x256x64xf32>) -> tensor<4x12x256x64xf32>
    return %0 : tensor<4x12x256x64xf32>

// CONSTPROP-LABEL:  func.func @test_matmul
// CONSTPROP-SAME:   ([[PARAM_0_:%.+]]: tensor<4x12x256x256xf32>, [[PARAM_1_:%.+]]: tensor<4x12x256x64xf32>) -> tensor<4x12x256x64xf32> {
// CONSTPROP-DAG:       [[VAR_0_:%.+]] = onnx.Constant dense<[48, 256, 256]> : tensor<3xi64>
// CONSTPROP-DAG:       [[VAR_1_:%.+]] = onnx.Constant dense<[48, 256, 64]> : tensor<3xi64>
// CONSTPROP-DAG:       [[VAR_2_:%.+]] = onnx.Constant dense<[4, 12, 256, 64]> : tensor<4xi64>
// CONSTPROP-NOT: separator of consecutive DAGs
// CONSTPROP-DAG:       [[VAR_3_:%.+]] = "onnx.Reshape"([[PARAM_0_]], [[VAR_0_]]) <{allowzero = 0 : si64}> : (tensor<4x12x256x256xf32>, tensor<3xi64>) -> tensor<48x256x256xf32>
// CONSTPROP-DAG:       [[VAR_4_:%.+]] = "onnx.Reshape"([[PARAM_1_]], [[VAR_1_]]) <{allowzero = 0 : si64}> : (tensor<4x12x256x64xf32>, tensor<3xi64>) -> tensor<48x256x64xf32>
// CONSTPROP:           [[VAR_5_:%.+]] = "onnx.MatMul"([[VAR_3_]], [[VAR_4_]]) : (tensor<48x256x256xf32>, tensor<48x256x64xf32>) -> tensor<48x256x64xf32>
// CONSTPROP:           [[VAR_6_:%.+]] = "onnx.Reshape"([[VAR_5_]], [[VAR_2_]]) <{allowzero = 0 : si64}> : (tensor<48x256x64xf32>, tensor<4xi64>) -> tensor<4x12x256x64xf32>
// CONSTPROP:           return [[VAR_6_]] : tensor<4x12x256x64xf32>
}

// -----

func.func @test_matmul_broadcast_1(%arg0: tensor<4x12x256x256xf32>, %arg1: tensor<256x64xf32>) -> (tensor<4x12x256x64xf32>) {
    %0= "onnx.MatMul"(%arg0, %arg1) : (tensor<4x12x256x256xf32>, tensor<256x64xf32>) -> tensor<4x12x256x64xf32>
    return %0 : tensor<4x12x256x64xf32>

// CONSTPROP-LABEL:  func.func @test_matmul_broadcast_1
// CONSTPROP-SAME:   ([[PARAM_0_:%.+]]: tensor<4x12x256x256xf32>, [[PARAM_1_:%.+]]: tensor<256x64xf32>) -> tensor<4x12x256x64xf32> {
// CONSTPROP-DAG:       [[VAR_0_:%.+]] = onnx.Constant dense<[48, 256, 256]> : tensor<3xi64>
// CONSTPROP-DAG:       [[VAR_1_:%.+]] = onnx.Constant dense<[4, 12, 256, 64]> : tensor<4xi64>
// CONSTPROP:           [[VAR_2_:%.+]] = "onnx.Reshape"([[PARAM_0_]], [[VAR_0_]]) <{allowzero = 0 : si64}> : (tensor<4x12x256x256xf32>, tensor<3xi64>) -> tensor<48x256x256xf32>
// CONSTPROP:           [[VAR_3_:%.+]] = "onnx.MatMul"([[VAR_2_]], [[PARAM_1_]]) : (tensor<48x256x256xf32>, tensor<256x64xf32>) -> tensor<48x256x64xf32>
// CONSTPROP:           [[VAR_4_:%.+]] = "onnx.Reshape"([[VAR_3_]], [[VAR_1_]]) <{allowzero = 0 : si64}> : (tensor<48x256x64xf32>, tensor<4xi64>) -> tensor<4x12x256x64xf32>
// CONSTPROP:           return [[VAR_4_]] : tensor<4x12x256x64xf32>
}

// -----

func.func @test_matmul_broadcast_2(%arg0: tensor<256x256xf32>, %arg1: tensor<4x12x256x64xf32>) -> (tensor<4x12x256x64xf32>) {
    %0= "onnx.MatMul"(%arg0, %arg1) : (tensor<256x256xf32>, tensor<4x12x256x64xf32>) -> tensor<4x12x256x64xf32>
    return %0 : tensor<4x12x256x64xf32>

// CONSTPROP-LABEL:  func.func @test_matmul_broadcast_2
// CONSTPROP-SAME:   ([[PARAM_0_:%.+]]: tensor<256x256xf32>, [[PARAM_1_:%.+]]: tensor<4x12x256x64xf32>) -> tensor<4x12x256x64xf32> {
// CONSTPROP-DAG:       [[VAR_3_:%.+]] = onnx.Constant dense<[4, 12, 256, 64]> : tensor<4xi64>
// CONSTPROP:           [[VAR_0_:%.+]] = onnx.Constant dense<[48, 256, 64]> : tensor<3xi64>
// CONSTPROP:           [[VAR_1_:%.+]] = "onnx.Reshape"([[PARAM_1_]], [[VAR_0_]]) <{allowzero = 0 : si64}> : (tensor<4x12x256x64xf32>, tensor<3xi64>) -> tensor<48x256x64xf32>
// CONSTPROP-DAG:       [[VAR_2_:%.+]] = "onnx.MatMul"([[PARAM_0_]], [[VAR_1_]]) : (tensor<256x256xf32>, tensor<48x256x64xf32>) -> tensor<48x256x64xf32>
// CONSTPROP:           [[VAR_4_:%.+]] = "onnx.Reshape"([[VAR_2_]], [[VAR_3_]]) <{allowzero = 0 : si64}> : (tensor<48x256x64xf32>, tensor<4xi64>) -> tensor<4x12x256x64xf32>
// CONSTPROP:           return [[VAR_4_]] : tensor<4x12x256x64xf32>
// CONSTPROP:         }
}

// -----

// GROUND-THIS: --shape-info=0:256x32,1:4x12x32x16
func.func @test_matmul_broadcast_dyn_dims(%arg0: tensor<256x?xf32>, %arg1: tensor<4x12x?x?xf32>) -> (tensor<4x12x256x?xf32>) {
    %0= "onnx.MatMul"(%arg0, %arg1) : (tensor<256x?xf32>, tensor<4x12x?x?xf32>) -> tensor<4x12x256x?xf32>
    return %0 : tensor<4x12x256x?xf32>

// CONSTPROP-LABEL:  func.func @test_matmul_broadcast_dyn_dims
// CONSTPROP-SAME:   ([[PARAM_0_:%.+]]: tensor<256x?xf32>, [[PARAM_1_:%.+]]: tensor<4x12x?x?xf32>) -> tensor<4x12x256x?xf32> {
// CONSTPROP-DAG:       [[VAR_0_:%.+]] = onnx.Constant dense<2> : tensor<1xi64>
// CONSTPROP-DAG:       [[VAR_1_:%.+]] = onnx.Constant dense<4> : tensor<1xi64>
// CONSTPROP-DAG:       [[VAR_2_:%.+]] = onnx.Constant dense<3> : tensor<1xi64>
// CONSTPROP-DAG:       [[VAR_3_:%.+]] = onnx.Constant dense<1> : tensor<1xi64>
// CONSTPROP-DAG:       [[VAR_4_:%.+]] = onnx.Constant dense<0> : tensor<1xi64>
// CONSTPROP-DAG:       [[VAR_5_:%.+]] = onnx.Constant dense<48> : tensor<1xi64>
// CONSTPROP-DAG:       [[VAR_6_:%.+]] = "onnx.Dim"([[PARAM_1_]]) <{axis = 2 : si64}> : (tensor<4x12x?x?xf32>) -> tensor<1xi64>
// CONSTPROP-DAG:       [[VAR_7_:%.+]] = "onnx.Dim"([[PARAM_1_]]) <{axis = 3 : si64}> : (tensor<4x12x?x?xf32>) -> tensor<1xi64>
// CONSTPROP:           [[VAR_8_:%.+]] = "onnx.Concat"([[VAR_5_]], [[VAR_6_]], [[VAR_7_]]) <{axis = 0 : si64}> : (tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<3xi64>
// CONSTPROP:           [[VAR_9_:%.+]] = "onnx.Reshape"([[PARAM_1_]], [[VAR_8_]]) <{allowzero = 0 : si64}> : (tensor<4x12x?x?xf32>, tensor<3xi64>) -> tensor<48x?x?xf32>
// CONSTPROP-DAG:       [[VAR_10_:%.+]] = "onnx.MatMul"([[PARAM_0_]], [[VAR_9_]]) : (tensor<256x?xf32>, tensor<48x?x?xf32>) -> tensor<48x256x?xf32>
// CONSTPROP-DAG:       [[VAR_11_:%.+]] = "onnx.Shape"([[PARAM_0_]]) <{start = 0 : si64}> : (tensor<256x?xf32>) -> tensor<2xi64>
// CONSTPROP-DAG:       [[VAR_12_:%.+]] = "onnx.Shape"([[PARAM_1_]]) <{start = 0 : si64}> : (tensor<4x12x?x?xf32>) -> tensor<4xi64>
// CONSTPROP-NOT: separator of consecutive DAGs
// CONSTPROP-DAG:       [[VAR_13_:%.+]] = "onnx.Slice"([[VAR_12_]], [[VAR_2_]], [[VAR_1_]], [[VAR_4_]], [[VAR_3_]]) : (tensor<4xi64>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<1xi64>
// CONSTPROP-DAG:       [[VAR_14_:%.+]] = "onnx.Slice"([[VAR_12_]], [[VAR_4_]], [[VAR_0_]], [[VAR_4_]], [[VAR_3_]]) : (tensor<4xi64>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<2xi64>
// CONSTPROP-DAG:       [[VAR_15_:%.+]] = "onnx.Slice"([[VAR_11_]], [[VAR_4_]], [[VAR_3_]], [[VAR_4_]], [[VAR_3_]]) : (tensor<2xi64>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<1xi64>
// CONSTPROP:           [[VAR_16_:%.+]] = "onnx.Concat"([[VAR_14_]], [[VAR_15_]], [[VAR_13_]]) <{axis = 0 : si64}> : (tensor<2xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<4xi64>
// CONSTPROP:           [[VAR_17_:%.+]] = "onnx.Reshape"([[VAR_10_]], [[VAR_16_]]) <{allowzero = 0 : si64}> : (tensor<48x256x?xf32>, tensor<4xi64>) -> tensor<4x12x256x?xf32>
// CONSTPROP:           return [[VAR_17_]] : tensor<4x12x256x?xf32>
// CONSTPROP:         }
}

// -----

// Not rewrite because we cannot determine whether there is broadcasting or not.
// GROUND-THIS: --shape-info=0:2x3x256x256,1:2x3x256x64
func.func @test_matmul_unknown_batch_dim_no_rewriting(%arg0: tensor<?x?x256x256xf32>, %arg1: tensor<?x?x256x64xf32>) -> (tensor<?x?x256x64xf32>) {
    %0= "onnx.MatMul"(%arg0, %arg1) : (tensor<?x?x256x256xf32>, tensor<?x?x256x64xf32>) -> tensor<?x?x256x64xf32>
    return %0 : tensor<?x?x256x64xf32>
// CHECK-LABEL: test_matmul_unknown_batch_dim_no_rewriting
// CHECK: %0 = "onnx.MatMul"(%arg0, %arg1) : (tensor<?x?x256x256xf32>, tensor<?x?x256x64xf32>) -> tensor<?x?x256x64xf32>
}

// -----

// Rewrite this matmul because we know that there is no broadcasting.
// GROUND-THIS: --shape-info=0:2x3x256x256
func.func @test_matmul_unknown_batch_dim(%arg0: tensor<?x?x256x256xf32>) -> (tensor<?x?x256x256xf32>) {
    %0= "onnx.MatMul"(%arg0, %arg0) : (tensor<?x?x256x256xf32>, tensor<?x?x256x256xf32>) -> tensor<?x?x256x256xf32>
    return %0 : tensor<?x?x256x256xf32>

// CHECK-LABEL:  func.func @test_matmul_unknown_batch_dim
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<?x?x256x256xf32>) -> tensor<?x?x256x256xf32> {
// CHECK-DAG:       [[VAR_0_:%.+]] = onnx.Constant dense<-1> : tensor<1xi64>
// CHECK-DAG:       [[VAR_1_:%.+]] = onnx.Constant dense<256> : tensor<1xi64>
// CHECK-DAG:       [[VAR_2_:%.+]] = onnx.Constant dense<256> : tensor<1xi64>
// CHECK:           [[VAR_3_:%.+]] = "onnx.Concat"([[VAR_0_]], [[VAR_1_]], [[VAR_2_]]) <{axis = 0 : si64}> : (tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<3xi64>
// CHECK-DAG:       [[VAR_4_:%.+]] = "onnx.Reshape"([[PARAM_0_]], [[VAR_3_]]) <{allowzero = 0 : si64}> : (tensor<?x?x256x256xf32>, tensor<3xi64>) -> tensor<?x256x256xf32>
// CHECK-DAG:       [[VAR_5_:%.+]] = onnx.Constant dense<-1> : tensor<1xi64>
// CHECK-DAG:       [[VAR_6_:%.+]] = onnx.Constant dense<256> : tensor<1xi64>
// CHECK-DAG:       [[VAR_7_:%.+]] = onnx.Constant dense<256> : tensor<1xi64>
// CHECK:           [[VAR_8_:%.+]] = "onnx.Concat"([[VAR_5_]], [[VAR_6_]], [[VAR_7_]]) <{axis = 0 : si64}> : (tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<3xi64>
// CHECK:           [[VAR_9_:%.+]] = "onnx.Reshape"([[PARAM_0_]], [[VAR_8_]]) <{allowzero = 0 : si64}> : (tensor<?x?x256x256xf32>, tensor<3xi64>) -> tensor<?x256x256xf32>
// CHECK-DAG:       [[VAR_10_:%.+]] = "onnx.MatMul"([[VAR_4_]], [[VAR_9_]]) : (tensor<?x256x256xf32>, tensor<?x256x256xf32>) -> tensor<?x256x256xf32>
// CHECK-DAG:       [[VAR_11_:%.+]] = "onnx.Shape"([[PARAM_0_]]) <{start = 0 : si64}> : (tensor<?x?x256x256xf32>) -> tensor<4xi64>
// CHECK-DAG:       [[VAR_12_:%.+]] = "onnx.Shape"([[PARAM_0_]]) <{start = 0 : si64}> : (tensor<?x?x256x256xf32>) -> tensor<4xi64>
// CHECK-DAG:       [[VAR_13_:%.+]] = onnx.Constant dense<0> : tensor<1xi64>
// CHECK-DAG:       [[VAR_14_:%.+]] = onnx.Constant dense<1> : tensor<1xi64>
// CHECK-DAG:       [[VAR_15_:%.+]] = onnx.Constant dense<3> : tensor<1xi64>
// CHECK-DAG:       [[VAR_16_:%.+]] = onnx.Constant dense<2> : tensor<1xi64>
// CHECK-DAG:       [[VAR_17_:%.+]] = onnx.Constant dense<3> : tensor<1xi64>
// CHECK-DAG:       [[VAR_18_:%.+]] = onnx.Constant dense<4> : tensor<1xi64>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:       [[VAR_19_:%.+]] = "onnx.Slice"([[VAR_12_]], [[VAR_17_]], [[VAR_18_]], [[VAR_13_]], [[VAR_14_]]) : (tensor<4xi64>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<1xi64>
// CHECK-DAG:       [[VAR_20_:%.+]] = "onnx.Slice"([[VAR_11_]], [[VAR_13_]], [[VAR_15_]], [[VAR_13_]], [[VAR_14_]]) : (tensor<4xi64>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<3xi64>
// CHECK:           [[VAR_21_:%.+]] = "onnx.Concat"([[VAR_20_]], [[VAR_19_]]) <{axis = 0 : si64}> : (tensor<3xi64>, tensor<1xi64>) -> tensor<4xi64>
// CHECK:           [[VAR_22_:%.+]] = "onnx.Reshape"([[VAR_10_]], [[VAR_21_]]) <{allowzero = 0 : si64}> : (tensor<?x256x256xf32>, tensor<4xi64>) -> tensor<?x?x256x256xf32>
// CHECK:           return [[VAR_22_]] : tensor<?x?x256x256xf32>
// CHECK:         }
}

// -----

// Split MatMul because a dimension exceeds NNPAGetMaxForDim = 32768.
func.func @test_matmul_splitting_A(%arg0: tensor<?x50257x768xf32>, %arg1: tensor<768x1024xf32>) -> (tensor<?x50257x1024xf32>) {
  %0 = "onnx.MatMul"(%arg0, %arg1) : (tensor<?x50257x768xf32>, tensor<768x1024xf32>) -> tensor<?x50257x1024xf32>
  return %0 : tensor<?x50257x1024xf32>

// mlir2FileCheck.py -a '["A","B"]'
// CHECK-LABEL:  func.func @test_matmul_splitting_A
// CHECK-SAME:   ([[A_:%.+]]: tensor<?x50257x768xf32>, [[B_:%.+]]: tensor<768x1024xf32>) -> tensor<?x50257x1024xf32> {
// CHECK:           [[VAR_0_:%.+]] = onnx.Constant dense<[32768, 17489]> : tensor<2xi64>
// CHECK:           [[VAR_1_:%.+]]:2 = "onnx.Split"([[A_]], [[VAR_0_]]) <{axis = 1 : si64}> : (tensor<?x50257x768xf32>, tensor<2xi64>) -> (tensor<?x32768x768xf32>, tensor<?x17489x768xf32>)
// CHECK-DAG:       [[VAR_2_:%.+]] = "onnx.MatMul"([[VAR_1_]]#0, [[B_]]) : (tensor<?x32768x768xf32>, tensor<768x1024xf32>) -> tensor<?x32768x1024xf32>
// CHECK-DAG:       [[VAR_3_:%.+]] = "onnx.MatMul"([[VAR_1_]]#1, [[B_]]) : (tensor<?x17489x768xf32>, tensor<768x1024xf32>) -> tensor<?x17489x1024xf32>
// CHECK:           [[VAR_4_:%.+]] = "onnx.Concat"([[VAR_2_]], [[VAR_3_]]) <{axis = 1 : si64}> : (tensor<?x32768x1024xf32>, tensor<?x17489x1024xf32>) -> tensor<?x50257x1024xf32>
// CHECK:           return [[VAR_4_]] : tensor<?x50257x1024xf32>
// CHECK:         }
}

// -----

// Split MatMul because a dimension exceeds NNPAGetMaxForDim = 32768.
func.func @test_matmul_splitting_B(%arg0: tensor<?x?x768xf32>, %arg1: tensor<768x50257xf32>) -> (tensor<?x?x50257xf32>) {
  %0 = "onnx.MatMul"(%arg0, %arg1) : (tensor<?x?x768xf32>, tensor<768x50257xf32>) -> tensor<?x?x50257xf32>
  return %0 : tensor<?x?x50257xf32>

// mlir2FileCheck.py -a '["A","B"]'
// CHECK-LABEL:  func.func @test_matmul_splitting_B
// CHECK-SAME:   ([[A_:%.+]]: tensor<?x?x768xf32>, [[B_:%.+]]: tensor<768x50257xf32>) -> tensor<?x?x50257xf32> {
// CHECK:           [[VAR_0_:%.+]] = onnx.Constant dense<[32768, 17489]> : tensor<2xi64>
// CHECK:           [[VAR_1_:%.+]]:2 = "onnx.Split"([[B_]], [[VAR_0_]]) <{axis = 1 : si64}> : (tensor<768x50257xf32>, tensor<2xi64>) -> (tensor<768x32768xf32>, tensor<768x17489xf32>)
// CHECK-DAG:       [[VAR_2_:%.+]] = "onnx.MatMul"([[A_]], [[VAR_1_]]#0) : (tensor<?x?x768xf32>, tensor<768x32768xf32>) -> tensor<?x?x32768xf32>
// CHECK-DAG:       [[VAR_3_:%.+]] = "onnx.MatMul"([[A_]], [[VAR_1_]]#1) : (tensor<?x?x768xf32>, tensor<768x17489xf32>) -> tensor<?x?x17489xf32>
// CHECK:           [[VAR_4_:%.+]] = "onnx.Concat"([[VAR_2_]], [[VAR_3_]]) <{axis = 2 : si64}> : (tensor<?x?x32768xf32>, tensor<?x?x17489xf32>) -> tensor<?x?x50257xf32>
// CHECK:           return [[VAR_4_]] : tensor<?x?x50257xf32>
// CHECK:         }
}

// -----

// Split MatMul because a dimension exceeds NNPAGetMaxForDim = 32768.
func.func @test_matmul_splitting_A_B(%arg0: tensor<?x50257x768xf32>, %arg1: tensor<768x50258xf32>) -> (tensor<?x50257x50258xf32>) {
  %0 = "onnx.MatMul"(%arg0, %arg1) : (tensor<?x50257x768xf32>, tensor<768x50258xf32>) -> tensor<?x50257x50258xf32>
  return %0 : tensor<?x50257x50258xf32>

// mlir2FileCheck.py -a '["A","B"]'
// CHECK-LABEL:  func.func @test_matmul_splitting_A_B
// CHECK-SAME:   ([[A_:%.+]]: tensor<?x50257x768xf32>, [[B_:%.+]]: tensor<768x50258xf32>) -> tensor<?x50257x50258xf32> {
// CHECK:           [[VAR_0_:%.+]] = onnx.Constant dense<[32768, 17489]> : tensor<2xi64>
// CHECK-DAG:       [[VAR_1_:%.+]]:2 = "onnx.Split"([[A_]], [[VAR_0_]]) <{axis = 1 : si64}> : (tensor<?x50257x768xf32>, tensor<2xi64>) -> (tensor<?x32768x768xf32>, tensor<?x17489x768xf32>)
// CHECK-DAG:       [[VAR_2_:%.+]] = onnx.Constant dense<[32768, 17490]> : tensor<2xi64>
// CHECK:           [[VAR_3_:%.+]]:2 = "onnx.Split"([[B_]], [[VAR_2_]]) <{axis = 1 : si64}> : (tensor<768x50258xf32>, tensor<2xi64>) -> (tensor<768x32768xf32>, tensor<768x17490xf32>)
// CHECK-DAG:       [[VAR_4_:%.+]] = "onnx.MatMul"([[VAR_1_]]#0, [[VAR_3_]]#0) : (tensor<?x32768x768xf32>, tensor<768x32768xf32>) -> tensor<?x32768x32768xf32>
// CHECK-DAG:       [[VAR_5_:%.+]] = "onnx.MatMul"([[VAR_1_]]#0, [[VAR_3_]]#1) : (tensor<?x32768x768xf32>, tensor<768x17490xf32>) -> tensor<?x32768x17490xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:       [[VAR_6_:%.+]] = "onnx.Concat"([[VAR_4_]], [[VAR_5_]]) <{axis = 2 : si64}> : (tensor<?x32768x32768xf32>, tensor<?x32768x17490xf32>) -> tensor<?x32768x50258xf32>
// CHECK-DAG:       [[VAR_7_:%.+]] = "onnx.MatMul"([[VAR_1_]]#1, [[VAR_3_]]#0) : (tensor<?x17489x768xf32>, tensor<768x32768xf32>) -> tensor<?x17489x32768xf32>
// CHECK-DAG:       [[VAR_8_:%.+]] = "onnx.MatMul"([[VAR_1_]]#1, [[VAR_3_]]#1) : (tensor<?x17489x768xf32>, tensor<768x17490xf32>) -> tensor<?x17489x17490xf32>
// CHECK:           [[VAR_9_:%.+]] = "onnx.Concat"([[VAR_7_]], [[VAR_8_]]) <{axis = 2 : si64}> : (tensor<?x17489x32768xf32>, tensor<?x17489x17490xf32>) -> tensor<?x17489x50258xf32>
// CHECK:           [[VAR_10_:%.+]] = "onnx.Concat"([[VAR_6_]], [[VAR_9_]]) <{axis = 1 : si64}> : (tensor<?x32768x50258xf32>, tensor<?x17489x50258xf32>) -> tensor<?x50257x50258xf32>
// CHECK:           return [[VAR_10_]] : tensor<?x50257x50258xf32>
// CHECK:         }
}

// -----

func.func @test_matmul_add_stacked_format_const_to_3D(%arg0: tensor<4x128x256xf32>, %arg1: tensor<4x256x512xf32>) -> tensor<4x128x512xf32> {
  %0 = onnx.Constant dense<1.000000e+00> : tensor<512xf32>
  %1 = "onnx.MatMul"(%arg0, %arg1) {device = "nnpa"} : (tensor<4x128x256xf32>, tensor<4x256x512xf32>) -> tensor<4x128x512xf32>
  %2 = "onnx.Add"(%1, %0) {device = "nnpa"} : (tensor<4x128x512xf32>, tensor<512xf32>) -> tensor<4x128x512xf32>
  return %2 : tensor<4x128x512xf32>
// mlir2FileCheck.py -a '["A","B"]'
// CHECK-LABEL:  func.func @test_matmul_add_stacked_format_const_to_3D
// CHECK-SAME:   ([[A_:%.+]]: tensor<4x128x256xf32>, [[B_:%.+]]: tensor<4x256x512xf32>) -> tensor<4x128x512xf32> {
// CHECK-DAG:       [[VAR_0_:%.+]] = onnx.Constant dense<1.000000e+00> : tensor<512xf32>
// CHECK-DAG:       [[VAR_1_:%.+]] = "onnx.MatMul"([[A_]], [[B_]]) {device = "nnpa"} : (tensor<4x128x256xf32>, tensor<4x256x512xf32>) -> tensor<4x128x512xf32>
// CHECK-DAG:       [[VAR_2_:%.+]] = onnx.Constant dense<[4, 1, 512]> : tensor<3xi64>
// CHECK:           [[VAR_3_:%.+]] = "onnx.Expand"([[VAR_0_]], [[VAR_2_]]) : (tensor<512xf32>, tensor<3xi64>) -> tensor<4x1x512xf32>
// CHECK:           [[VAR_4_:%.+]] = "onnx.Add"([[VAR_1_]], [[VAR_3_]]) : (tensor<4x128x512xf32>, tensor<4x1x512xf32>) -> tensor<4x128x512xf32>
// CHECK:           return [[VAR_4_]] : tensor<4x128x512xf32>
// CHECK:         }
}

// -----

// COM: Rewrite N-D Softmax into 2-D softmax when axis is the last dim.
// COM: Disable this rule for now since we see NNAP Softmax produces NaNs for very small values that are out of range of DLFLoat16.

func.func @softmax_nd_to_2d(%arg0: tensor<4x12x256x256xf32>) -> (tensor<4x12x256x256xf32>) {
    %0 = "onnx.Softmax"(%arg0) {axis = 3 : si64} : (tensor<4x12x256x256xf32>) -> tensor<4x12x256x256xf32>
    return %0: tensor<4x12x256x256xf32>

// CONSTPROP-LABEL:  func.func @softmax_nd_to_2d
// CONSTPROP-SAME:   ([[PARAM_0_:%.+]]: tensor<4x12x256x256xf32>) -> tensor<4x12x256x256xf32> {
// CONSTPROP-DAG:       [[VAR_3_:%.+]] = onnx.Constant dense<[4, 12, 256, 256]> : tensor<4xi64>
// CONSTPROP:           [[VAR_0_:%.+]] = onnx.Constant dense<[48, 256, 256]> : tensor<3xi64>
// CONSTPROP:           [[VAR_1_:%.+]] = "onnx.Reshape"([[PARAM_0_]], [[VAR_0_]]) <{allowzero = 0 : si64}> : (tensor<4x12x256x256xf32>, tensor<3xi64>) -> tensor<48x256x256xf32>
// CONSTPROP-DAG:       [[VAR_2_:%.+]] = "onnx.Softmax"([[VAR_1_]]) <{axis = -1 : si64}> : (tensor<48x256x256xf32>) -> tensor<48x256x256xf32>
// CONSTPROP:           [[VAR_4_:%.+]] = "onnx.Reshape"([[VAR_2_]], [[VAR_3_]]) <{allowzero = 0 : si64}> : (tensor<48x256x256xf32>, tensor<4xi64>) -> tensor<4x12x256x256xf32>
// CONSTPROP:           return [[VAR_4_]] : tensor<4x12x256x256xf32>
// CONSTPROP:         }
}

// -----

func.func @test_onnx_conv2d_notset_with_pads(%arg0: tensor<5x3x32x32xf32>, %arg1 : tensor<1024x3x2x2xf32>) -> tensor<5x1024x33x33xf32> {
    %bias = "onnx.NoValue"() {value} : () -> none
    %1 = "onnx.Conv"(%arg0, %arg1, %bias) {auto_pad = "NOTSET", kernel_shape = [2, 2], pads = [0, 0, 2, 2]} : (tensor<5x3x32x32xf32>, tensor<1024x3x2x2xf32>, none) -> tensor<5x1024x33x33xf32>
    return %1 : tensor<5x1024x33x33xf32>
  // CHECK-LABEL: test_onnx_conv2d_notset_with_pads
  // CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<5x3x32x32xf32>, [[PARAM_1_:%.+]]: tensor<1024x3x2x2xf32>) -> tensor<5x1024x33x33xf32> {
  // CHECK-DAG:       [[VAR_0_:%.+]] = "onnx.NoValue"() <{value}> : () -> none
  // CHECK-DAG:       [[VAR_1_:%.+]] = onnx.Constant dense<[0, 0, 0, 0, 0, 0, 2, 2]> : tensor<8xi64>
  // CHECK-DAG:       [[VAR_2_:%.+]] = onnx.Constant dense<0.000000e+00> : tensor<f32>
  // CHECK-DAG:       [[VAR_3_:%.+]] = "onnx.NoValue"() : () -> none
  // CHECK-DAG:       [[VAR_4_:%.+]] = "onnx.Pad"([[PARAM_0_]], [[VAR_1_]], [[VAR_2_]], [[VAR_3_]]) <{mode = "constant"}> : (tensor<5x3x32x32xf32>, tensor<8xi64>, tensor<f32>, none) -> tensor<5x3x34x34xf32>
  // CHECK-DAG:       [[VAR_5_:%.+]] = "onnx.Conv"([[VAR_4_]], [[PARAM_1_]], [[VAR_0_]]) <{auto_pad = "VALID", group = 1 : si64, kernel_shape = [2, 2], pads = [0, 0, 0, 0]}> : (tensor<5x3x34x34xf32>, tensor<1024x3x2x2xf32>, none) -> tensor<5x1024x33x33xf32>
  // CHECK:           return [[VAR_5_]] : tensor<5x1024x33x33xf32>
  // CHECK:         }
}

// -----

func.func @test_onnx_conv2d_with_bias_and_different_pads(%arg0: tensor<1x3x224x224xf32>, %arg1 : tensor<64x3x7x7xf32>, %arg2 : tensor<64xf32>) -> tensor<1x64x112x112xf32> {
    %0 = "onnx.Conv"(%arg0, %arg1, %arg2) {kernel_shape = [7, 7], onnx_node_name = "", pads = [3, 3, 3, 3], strides = [2, 2]} : (tensor<1x3x224x224xf32>, tensor<64x3x7x7xf32>, tensor<64xf32>) -> tensor<1x64x112x112xf32>
    return %0 : tensor<1x64x112x112xf32>
  // CHECK-LABEL: test_onnx_conv2d_with_bias_and_different_pads
  // CHECK-SAME:   ([[PARAM_0_]]: tensor<1x3x224x224xf32>, [[PARAM_1_]]: tensor<64x3x7x7xf32>, [[PARAM_2_]]: tensor<64xf32>) -> tensor<1x64x112x112xf32> {
  // CHECK-DAG:       [[VAR_0_:%.+]] = onnx.Constant dense<[0, 0, 3, 3, 0, 0, 3, 3]> : tensor<8xi64>
  // CHECK-DAG:       [[VAR_1_:%.+]] = onnx.Constant dense<0.000000e+00> : tensor<f32>
  // CHECK-DAG:       [[VAR_2_:%.+]] = "onnx.NoValue"() : () -> none
  // CHECK-DAG:       [[VAR_3_:%.+]] = "onnx.Pad"([[PARAM_0_]], [[VAR_0_]], [[VAR_1_]], [[VAR_2_]]) <{mode = "constant"}> : (tensor<1x3x224x224xf32>, tensor<8xi64>, tensor<f32>, none) -> tensor<1x3x230x230xf32>
  // CHECK-DAG:       [[VAR_4_:%.+]] = "onnx.Conv"([[VAR_3_]], [[PARAM_1_]], [[PARAM_2_]]) <{auto_pad = "VALID", group = 1 : si64, kernel_shape = [7, 7], pads = [0, 0, 0, 0], strides = [2, 2]}> : (tensor<1x3x230x230xf32>, tensor<64x3x7x7xf32>, tensor<64xf32>) -> tensor<1x64x112x112xf32>
  // CHECK:           return [[VAR_4_]] : tensor<1x64x112x112xf32>
  // CHECK:         }
}

// -----

func.func @test_onnx_conv2d_not_insert_onnxpad_when_not_necessary(%arg0: tensor<1x3x223x223xf32>, %arg1 : tensor<64x3x7x7xf32>, %arg2 : tensor<64xf32>) -> tensor<1x64x112x112xf32> {
    %0 = "onnx.Conv"(%arg0, %arg1, %arg2) {auto_pad = "NOTSET", group = 1 : si64, kernel_shape = [7, 7], pads = [3, 3, 3, 3], strides = [2, 2]} : (tensor<1x3x223x223xf32>, tensor<64x3x7x7xf32>, tensor<64xf32>) -> tensor<1x64x112x112xf32>
    return %0 : tensor<1x64x112x112xf32>
  // CHECK-LABEL: test_onnx_conv2d_not_insert_onnxpad_when_not_necessary
  // CHECK-NOT: "onnx.Pad"
}

// -----

// GROUND-THIS: --shape-info=0:1x3x32x32
func.func @test_onnx_conv2d_not_insert_onnxpad_if_cannot_get_pads(%arg0: tensor<1x3x?x?xf32>, %arg1 : tensor<64x3x7x7xf32>, %arg2 : tensor<64xf32>) -> tensor<1x64x?x?xf32> {
    %0 = "onnx.Conv"(%arg0, %arg1, %arg2) {auto_pad = "NOTSET", group = 1 : si64, kernel_shape = [7, 7], pads = [3, 3, 3, 3], strides = [2, 2]} : (tensor<1x3x?x?xf32>, tensor<64x3x7x7xf32>, tensor<64xf32>) -> tensor<1x64x?x?xf32>
    return %0 : tensor<1x64x?x?xf32>
  // CHECK-LABEL: test_onnx_conv2d_not_insert_onnxpad_if_cannot_get_pads
  // CHECK-NOT: "onnx.Pad"
}

// -----

func.func @test_onnx_conv2d_not_insert_onnxpad_if_auto_pad_is_valid(%arg0: tensor<1x3x224x224xf32>, %arg1 : tensor<64x3x7x7xf32>, %arg2 : tensor<64xf32>) -> tensor<1x64x112x112xf32> {
    %0 = "onnx.Conv"(%arg0, %arg1, %arg2) {auto_pad = "VALID", kernel_shape = [7, 7], onnx_node_name = "", strides = [2, 2]} : (tensor<1x3x224x224xf32>, tensor<64x3x7x7xf32>, tensor<64xf32>) -> tensor<1x64x112x112xf32>
    return %0 : tensor<1x64x112x112xf32>
  // CHECK-LABEL: test_onnx_conv2d_not_insert_onnxpad_if_auto_pad_is_valid
  // CHECK-NOT: "onnx.Pad"
}

// -----

func.func @test_replace_add_zero_expand(%arg0: tensor<2x4xf32>, %arg1: tensor<?xi64>) -> tensor<2x4xf32> {
  %0 = onnx.Constant dense<1> : tensor<1xi64>
  %1 = "onnx.Dim"(%arg1) {axis = 0 : si64} : (tensor<?xi64>) -> tensor<1xi64>
  %2 = "onnx.Concat"(%0, %1) {axis = 0 : si64} : (tensor<1xi64>, tensor<1xi64>) -> tensor<2xi64>
  %3 = onnx.Constant dense<0.000000e+00> : tensor<f32>
  %4 = "onnx.Expand"(%3, %2) : (tensor<f32>, tensor<2xi64>) -> tensor<1x?xf32>
  %5 = "onnx.Add"(%arg0, %4) : (tensor<2x4xf32>, tensor<1x?xf32>) -> tensor<2x4xf32>
  return %5 : tensor<2x4xf32>

// CHECK-LABEL:  func.func @test_replace_add_zero_expand
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<2x4xf32>, [[PARAM_1_:%.+]]: tensor<?xi64>) -> tensor<2x4xf32> {
// CHECK-NOT:       onnx.Add
// CHECK:           return [[PARAM_0_]] : tensor<2x4xf32>
// CHECK:         }
}

// -----

func.func @test_replace_sub_zero_expand(%arg0: tensor<2x4xf32>, %arg1: tensor<?xi64>) -> tensor<2x4xf32> {
  %0 = onnx.Constant dense<1> : tensor<1xi64>
  %1 = "onnx.Dim"(%arg1) {axis = 0 : si64} : (tensor<?xi64>) -> tensor<1xi64>
  %2 = "onnx.Concat"(%0, %1) {axis = 0 : si64} : (tensor<1xi64>, tensor<1xi64>) -> tensor<2xi64>
  %3 = onnx.Constant dense<0.000000e+00> : tensor<f32>
  %4 = "onnx.Expand"(%3, %2) : (tensor<f32>, tensor<2xi64>) -> tensor<1x?xf32>
  %5 = "onnx.Sub"(%arg0, %4) : (tensor<2x4xf32>, tensor<1x?xf32>) -> tensor<2x4xf32>
  return %5 : tensor<2x4xf32>

// CHECK-LABEL:  func.func @test_replace_sub_zero_expand
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<2x4xf32>, [[PARAM_1_:%.+]]: tensor<?xi64>) -> tensor<2x4xf32> {
// CHECK-NOT:       onnx.Sub
// CHECK:           return [[PARAM_0_]] : tensor<2x4xf32>
// CHECK:         }
}

// -----

// COM: Test basic 4D Add to 3D transformation
// COM: Pattern: Reshape(3D->4D) -> Add -> Reshape(4D->3D)
// COM: Should be rewritten to: Add on 3D tensors

func.func @test_rewrite_4d_add_to_3d(%arg0: tensor<2x3x4xf32>, %arg1: tensor<2x3x4xf32>) -> tensor<2x3x4xf32> {
  %shape_4d = "onnx.Constant"() {value = dense<[2, 3, 4, 1]> : tensor<4xi64>} : () -> tensor<4xi64>
  %shape_3d = "onnx.Constant"() {value = dense<[2, 3, 4]> : tensor<3xi64>} : () -> tensor<3xi64>
  
  %0 = "onnx.Reshape"(%arg0, %shape_4d) : (tensor<2x3x4xf32>, tensor<4xi64>) -> tensor<2x3x4x1xf32>
  %1 = "onnx.Reshape"(%arg1, %shape_4d) : (tensor<2x3x4xf32>, tensor<4xi64>) -> tensor<2x3x4x1xf32>
  %2 = "onnx.Add"(%0, %1) : (tensor<2x3x4x1xf32>, tensor<2x3x4x1xf32>) -> tensor<2x3x4x1xf32>
  %3 = "onnx.Reshape"(%2, %shape_3d) : (tensor<2x3x4x1xf32>, tensor<3xi64>) -> tensor<2x3x4xf32>
  
  return %3 : tensor<2x3x4xf32>

// CHECK-LABEL:  func.func @test_rewrite_4d_add_to_3d
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<2x3x4xf32>, [[PARAM_1_:%.+]]: tensor<2x3x4xf32>) -> tensor<2x3x4xf32> {
// CHECK:           [[VAR_0_:%.+]] = "onnx.Add"([[PARAM_0_]], [[PARAM_1_]]) : (tensor<2x3x4xf32>, tensor<2x3x4xf32>) -> tensor<2x3x4xf32>
// CHECK:           return [[VAR_0_]] : tensor<2x3x4xf32>
// CHECK:         }
}

// -----

// COM: Test 4D Add to 3D transformation with fully dynamic dimensions
// COM: Pattern matches real BERT model: Reshape(3D->4D) -> Add -> Reshape(4D->3D)
// COM: Shape tensors are computed dynamically using Dim/Concat operations

// GROUND-THIS: --shape-info=0:24x16x16,1:2x12x16x16
func.func @test_rewrite_4d_add_to_3d_dynamic(%arg0: tensor<?x?x?xf32> {onnx.dim_params = "1:S,2:S"}, %arg1: tensor<?x12x?x?xf32> {onnx.dim_params = "0:B,2:S,3:S"}) -> tensor<?x?x?xf32> {
  %c_1 = onnx.Constant dense<-1> : tensor<1xi64>
  
  // Extract dimensions from arg1 (which is already 4D)
  %dim0 = "onnx.Dim"(%arg1) <{axis = 0 : si64}> : (tensor<?x12x?x?xf32>) -> tensor<1xi64>
  %dim1 = "onnx.Dim"(%arg1) <{axis = 1 : si64}> : (tensor<?x12x?x?xf32>) -> tensor<1xi64>
  %dim2 = "onnx.Dim"(%arg1) <{axis = 2 : si64}> : (tensor<?x12x?x?xf32>) -> tensor<1xi64>
  %dim3 = "onnx.Dim"(%arg1) <{axis = 3 : si64}> : (tensor<?x12x?x?xf32>) -> tensor<1xi64>
  
  // Build 4D shape: [dim0, dim1, dim2, dim3]
  %shape_4d = "onnx.Concat"(%dim0, %dim1, %dim2, %dim3) <{axis = 0 : si64}> : (tensor<1xi64>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<4xi64>
  
  // Reshape 3D -> 4D
  %0 = "onnx.Reshape"(%arg0, %shape_4d) <{allowzero = 0 : si64}> : (tensor<?x?x?xf32>, tensor<4xi64>) -> tensor<?x12x?x?xf32>
  
  // Add operation
  %1 = "onnx.Add"(%0, %arg1) : (tensor<?x12x?x?xf32>, tensor<?x12x?x?xf32>) -> tensor<?x12x?x?xf32>
  
  // Extract dimensions from Add result
  %dim2_out = "onnx.Dim"(%1) <{axis = 2 : si64}> : (tensor<?x12x?x?xf32>) -> tensor<1xi64>
  %dim3_out = "onnx.Dim"(%1) <{axis = 3 : si64}> : (tensor<?x12x?x?xf32>) -> tensor<1xi64>
  
  // Build 3D shape: [-1, dim2, dim3]
  %shape_3d = "onnx.Concat"(%c_1, %dim2_out, %dim3_out) <{axis = 0 : si64}> : (tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<3xi64>
  
  // Reshape 4D -> 3D
  %2 = "onnx.Reshape"(%1, %shape_3d) <{allowzero = 0 : si64}> : (tensor<?x12x?x?xf32>, tensor<3xi64>) -> tensor<?x?x?xf32>
  
  return %2 : tensor<?x?x?xf32>

// CANON-LABEL:  func.func @test_rewrite_4d_add_to_3d_dynamic
// CANON-SAME:   ([[PARAM_0_:%.+]]: tensor<?x?x?xf32> {onnx.dim_params = "1:S,2:S"}, [[PARAM_1_:%.+]]: tensor<?x12x?x?xf32> {onnx.dim_params = "0:B,2:S,3:S"}) -> tensor<?x?x?xf32> {
// CANON-DAG:       [[VAR_0_:%.+]] = onnx.Constant dense<-1> : tensor<1xi64>
// CANON-DAG:       [[VAR_1_:%.+]] = "onnx.Dim"([[PARAM_1_]]) <{axis = 2 : si64}> : (tensor<?x12x?x?xf32>) -> tensor<1xi64>
// CANON-DAG:       [[VAR_2_:%.+]] = "onnx.Dim"([[PARAM_1_]]) <{axis = 3 : si64}> : (tensor<?x12x?x?xf32>) -> tensor<1xi64>
// CANON:           [[VAR_3_:%.+]] = "onnx.Concat"([[VAR_0_]], [[VAR_1_]], [[VAR_2_]]) <{axis = 0 : si64}> : (tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<3xi64>
// CANON:           [[VAR_4_:%.+]] = "onnx.Reshape"([[PARAM_1_]], [[VAR_3_]]) <{allowzero = 0 : si64}> : (tensor<?x12x?x?xf32>, tensor<3xi64>) -> tensor<?x?x?xf32>
// CANON:           [[VAR_5_:%.+]] = "onnx.Add"([[PARAM_0_]], [[VAR_4_]]) : (tensor<?x?x?xf32>, tensor<?x?x?xf32>) -> tensor<?x?x?xf32>
// CANON:           return [[VAR_5_]] : tensor<?x?x?xf32>
// CANON:         }
}

// -----

// COM: Negative test: Broadcasting case (different shapes)
// COM: Should NOT be rewritten because NNPA doesn't support broadcasting

func.func @test_no_rewrite_broadcasting(%arg0: tensor<2x3x4xf32>, %arg1: tensor<1x3x4xf32>) -> tensor<2x3x4xf32> {
  %shape_4d_1 = "onnx.Constant"() {value = dense<[2, 3, 4, 1]> : tensor<4xi64>} : () -> tensor<4xi64>
  %shape_4d_2 = "onnx.Constant"() {value = dense<[1, 3, 4, 1]> : tensor<4xi64>} : () -> tensor<4xi64>
  %shape_3d = "onnx.Constant"() {value = dense<[2, 3, 4]> : tensor<3xi64>} : () -> tensor<3xi64>
  
  %0 = "onnx.Reshape"(%arg0, %shape_4d_1) : (tensor<2x3x4xf32>, tensor<4xi64>) -> tensor<2x3x4x1xf32>
  %1 = "onnx.Reshape"(%arg1, %shape_4d_2) : (tensor<1x3x4xf32>, tensor<4xi64>) -> tensor<1x3x4x1xf32>
  %2 = "onnx.Add"(%0, %1) : (tensor<2x3x4x1xf32>, tensor<1x3x4x1xf32>) -> tensor<2x3x4x1xf32>
  %3 = "onnx.Reshape"(%2, %shape_3d) : (tensor<2x3x4x1xf32>, tensor<3xi64>) -> tensor<2x3x4xf32>
  
  return %3 : tensor<2x3x4xf32>

// CHECK-LABEL:  func.func @test_no_rewrite_broadcasting
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<2x3x4xf32>, [[PARAM_1_:%.+]]: tensor<1x3x4xf32>) -> tensor<2x3x4xf32> {
// CHECK-DAG:       [[VAR_0_:%.+]] = onnx.Constant dense<[2, 3, 4, 1]> : tensor<4xi64>
// CHECK-DAG:       [[VAR_1_:%.+]] = onnx.Constant dense<[1, 3, 4, 1]> : tensor<4xi64>
// CHECK-DAG:       [[VAR_2_:%.+]] = onnx.Constant dense<[2, 3, 4]> : tensor<3xi64>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:       [[VAR_3_:%.+]] = "onnx.Reshape"([[PARAM_0_]], [[VAR_0_]]) <{allowzero = 0 : si64}> : (tensor<2x3x4xf32>, tensor<4xi64>) -> tensor<2x3x4x1xf32>
// CHECK-DAG:       [[VAR_4_:%.+]] = "onnx.Reshape"([[PARAM_1_]], [[VAR_1_]]) <{allowzero = 0 : si64}> : (tensor<1x3x4xf32>, tensor<4xi64>) -> tensor<1x3x4x1xf32>
// CHECK:           [[VAR_5_:%.+]] = "onnx.Add"([[VAR_3_]], [[VAR_4_]]) : (tensor<2x3x4x1xf32>, tensor<1x3x4x1xf32>) -> tensor<2x3x4x1xf32>
// CHECK:           [[VAR_6_:%.+]] = "onnx.Reshape"([[VAR_5_]], [[VAR_2_]]) <{allowzero = 0 : si64}> : (tensor<2x3x4x1xf32>, tensor<3xi64>) -> tensor<2x3x4xf32>
// CHECK:           return [[VAR_6_]] : tensor<2x3x4xf32>
// CHECK:         }
}

// -----

// COM: Negative test: Wrong rank transformation (3D->5D)
// COM: Should NOT be rewritten

func.func @test_no_rewrite_wrong_rank(%arg0: tensor<2x3x4xf32>, %arg1: tensor<2x3x4xf32>) -> tensor<2x3x4xf32> {
  %shape_5d = "onnx.Constant"() {value = dense<[2, 3, 4, 1, 1]> : tensor<5xi64>} : () -> tensor<5xi64>
  %shape_3d = "onnx.Constant"() {value = dense<[2, 3, 4]> : tensor<3xi64>} : () -> tensor<3xi64>
  
  %0 = "onnx.Reshape"(%arg0, %shape_5d) : (tensor<2x3x4xf32>, tensor<5xi64>) -> tensor<2x3x4x1x1xf32>
  %1 = "onnx.Reshape"(%arg1, %shape_5d) : (tensor<2x3x4xf32>, tensor<5xi64>) -> tensor<2x3x4x1x1xf32>
  %2 = "onnx.Add"(%0, %1) : (tensor<2x3x4x1x1xf32>, tensor<2x3x4x1x1xf32>) -> tensor<2x3x4x1x1xf32>
  %3 = "onnx.Reshape"(%2, %shape_3d) : (tensor<2x3x4x1x1xf32>, tensor<3xi64>) -> tensor<2x3x4xf32>
  
  return %3 : tensor<2x3x4xf32>

// CHECK-LABEL:  func.func @test_no_rewrite_wrong_rank
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<2x3x4xf32>, [[PARAM_1_:%.+]]: tensor<2x3x4xf32>) -> tensor<2x3x4xf32> {
// CHECK-DAG:       [[VAR_0_:%.+]] = onnx.Constant dense<[2, 3, 4, 1, 1]> : tensor<5xi64>
// CHECK-DAG:       [[VAR_1_:%.+]] = onnx.Constant dense<[2, 3, 4]> : tensor<3xi64>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:       [[VAR_2_:%.+]] = "onnx.Reshape"([[PARAM_0_]], [[VAR_0_]]) <{allowzero = 0 : si64}> : (tensor<2x3x4xf32>, tensor<5xi64>) -> tensor<2x3x4x1x1xf32>
// CHECK-DAG:       [[VAR_3_:%.+]] = "onnx.Reshape"([[PARAM_1_]], [[VAR_0_]]) <{allowzero = 0 : si64}> : (tensor<2x3x4xf32>, tensor<5xi64>) -> tensor<2x3x4x1x1xf32>
// CHECK:           [[VAR_4_:%.+]] = "onnx.Add"([[VAR_2_]], [[VAR_3_]]) : (tensor<2x3x4x1x1xf32>, tensor<2x3x4x1x1xf32>) -> tensor<2x3x4x1x1xf32>
// CHECK:           [[VAR_5_:%.+]] = "onnx.Reshape"([[VAR_4_]], [[VAR_1_]]) <{allowzero = 0 : si64}> : (tensor<2x3x4x1x1xf32>, tensor<3xi64>) -> tensor<2x3x4xf32>
// CHECK:           return [[VAR_5_]] : tensor<2x3x4xf32>
// CHECK:         }
}

// -----

// Fixed-size KV cache pattern of onnx.Attention: (Q, K, V, attn_mask = None,
// past_key = None, past_value = None, nonpad_kv_seqlen = <given>). Decomposed
// via the shared lowerONNXAttentionOp (see
// src/Dialect/ONNX/ONNXOps/AttentionToONNXOps.cpp) since zdnnx does not support
// onnx.Attention directly.

func.func @test_attention_fixed_kv_cache(%Q: tensor<1x1x1x2xf32>, %K: tensor<1x1x4x2xf32>, %V: tensor<1x1x4x2xf32>, %nonpad: tensor<1xi64>) -> tensor<1x1x1x2xf32> {
  %none0 = "onnx.NoValue"() : () -> none
  %none1 = "onnx.NoValue"() : () -> none
  %none2 = "onnx.NoValue"() : () -> none
  %Y, %pk, %pv, %qkmm = "onnx.Attention"(%Q, %K, %V, %none0, %none1, %none2, %nonpad) {is_causal = 0 : si64, qk_matmul_output_mode = 0 : si64, scale = 5.000000e-01 : f32, softcap = 0.000000e+00 : f32} : (tensor<1x1x1x2xf32>, tensor<1x1x4x2xf32>, tensor<1x1x4x2xf32>, none, none, none, tensor<1xi64>) -> (tensor<1x1x1x2xf32>, none, none, none)
  return %Y : tensor<1x1x1x2xf32>

// mlir2FileCheck.py -a '["Q","K","V","nonpad"]'
// CHECK-LABEL:  func.func @test_attention_fixed_kv_cache
// CHECK-SAME:   ([[Q_:%.+]]: tensor<1x1x1x2xf32>, [[K_:%.+]]: tensor<1x1x4x2xf32>, [[V_:%.+]]: tensor<1x1x4x2xf32>, [[NONPAD_:%.+]]: tensor<1xi64>) -> tensor<1x1x1x2xf32> {
// CHECK-DAG:       [[VAR_0_:%.+]] = "onnx.NoValue"() : () -> none
// CHECK-DAG:       [[VAR_1_:%.+]] = "onnx.NoValue"() : () -> none
// CHECK-DAG:       [[VAR_2_:%.+]] = "onnx.NoValue"() : () -> none
// CHECK-DAG:       [[VAR_3_:%.+]] = onnx.Constant dense<0.000000e+00> : tensor<1xf32>
// CHECK-DAG:       [[VAR_4_:%.+]] = onnx.Constant dense<-1.000000e+09> : tensor<1xf32>
// CHECK-DAG:       [[VAR_5_:%.+]] = onnx.Constant dense<[0, 1, 2, 3]> : tensor<4xi64>
// CHECK-DAG:       [[VAR_6_:%.+]] = onnx.Constant dense<[1, 1, 1, 4]> : tensor<4xi64>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:       [[VAR_7_:%.+]] = "onnx.Reshape"([[VAR_5_]], [[VAR_6_]]) <{allowzero = 0 : si64}> : (tensor<4xi64>, tensor<4xi64>) -> tensor<1x1x1x4xi64>
// CHECK-DAG:       [[VAR_8_:%.+]] = onnx.Constant dense<[-1, 1, 1, 1]> : tensor<4xi64>
// CHECK:           [[VAR_9_:%.+]] = "onnx.Reshape"([[NONPAD_]], [[VAR_8_]]) <{allowzero = 0 : si64}> : (tensor<1xi64>, tensor<4xi64>) -> tensor<1x1x1x1xi64>
// CHECK:           [[VAR_10_:%.+]] = "onnx.Less"([[VAR_7_]], [[VAR_9_]]) : (tensor<1x1x1x4xi64>, tensor<1x1x1x1xi64>) -> tensor<1x1x1x4xi1>
// CHECK-DAG:       [[VAR_11_:%.+]] = "onnx.Where"([[VAR_10_]], [[VAR_3_]], [[VAR_4_]]) : (tensor<1x1x1x4xi1>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x1x1x4xf32>
// CHECK-DAG:       [[VAR_12_:%.+]] = "onnx.Transpose"([[K_]]) <{perm = [0, 1, 3, 2]}> : (tensor<1x1x4x2xf32>) -> tensor<1x1x2x4xf32>
// CHECK-DAG:       [[VAR_13_:%.+]] = onnx.Constant dense<[1, 1, 2]> : tensor<3xi64>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:       [[VAR_14_:%.+]] = "onnx.Reshape"([[Q_]], [[VAR_13_]]) <{allowzero = 0 : si64}> : (tensor<1x1x1x2xf32>, tensor<3xi64>) -> tensor<1x1x2xf32>
// CHECK-DAG:       [[VAR_15_:%.+]] = onnx.Constant dense<[1, 2, 4]> : tensor<3xi64>
// CHECK:           [[VAR_16_:%.+]] = "onnx.Reshape"([[VAR_12_]], [[VAR_15_]]) <{allowzero = 0 : si64}> : (tensor<1x1x2x4xf32>, tensor<3xi64>) -> tensor<1x2x4xf32>
// CHECK-DAG:       [[VAR_17_:%.+]] = "onnx.MatMul"([[VAR_14_]], [[VAR_16_]]) : (tensor<1x1x2xf32>, tensor<1x2x4xf32>) -> tensor<1x1x4xf32>
// CHECK-DAG:       [[VAR_18_:%.+]] = "onnx.Shape"([[Q_]]) <{start = 0 : si64}> : (tensor<1x1x1x2xf32>) -> tensor<4xi64>
// CHECK-DAG:       [[VAR_19_:%.+]] = "onnx.Shape"([[VAR_12_]]) <{start = 0 : si64}> : (tensor<1x1x2x4xf32>) -> tensor<4xi64>
// CHECK-DAG:       [[VAR_20_:%.+]] = onnx.Constant dense<0> : tensor<1xi64>
// CHECK-DAG:       [[VAR_21_:%.+]] = onnx.Constant dense<1> : tensor<1xi64>
// CHECK-DAG:       [[VAR_22_:%.+]] = onnx.Constant dense<3> : tensor<1xi64>
// CHECK-DAG:       [[VAR_23_:%.+]] = onnx.Constant dense<2> : tensor<1xi64>
// CHECK-DAG:       [[VAR_24_:%.+]] = onnx.Constant dense<3> : tensor<1xi64>
// CHECK-DAG:       [[VAR_25_:%.+]] = onnx.Constant dense<4> : tensor<1xi64>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:       [[VAR_26_:%.+]] = "onnx.Slice"([[VAR_19_]], [[VAR_24_]], [[VAR_25_]], [[VAR_20_]], [[VAR_21_]]) : (tensor<4xi64>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<1xi64>
// CHECK-DAG:       [[VAR_27_:%.+]] = "onnx.Slice"([[VAR_18_]], [[VAR_20_]], [[VAR_22_]], [[VAR_20_]], [[VAR_21_]]) : (tensor<4xi64>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<3xi64>
// CHECK:           [[VAR_28_:%.+]] = "onnx.Concat"([[VAR_27_]], [[VAR_26_]]) <{axis = 0 : si64}> : (tensor<3xi64>, tensor<1xi64>) -> tensor<4xi64>
// CHECK-DAG:       [[VAR_29_:%.+]] = "onnx.Reshape"([[VAR_17_]], [[VAR_28_]]) <{allowzero = 0 : si64}> : (tensor<1x1x4xf32>, tensor<4xi64>) -> tensor<1x1x1x4xf32>
// CHECK-DAG:       [[VAR_30_:%.+]] = onnx.Constant dense<5.000000e-01> : tensor<1xf32>
// CHECK:           [[VAR_31_:%.+]] = "onnx.Shape"([[VAR_29_]]) <{start = 0 : si64}> : (tensor<1x1x1x4xf32>) -> tensor<4xi64>
// CHECK:           [[VAR_32_:%.+]] = "onnx.Expand"([[VAR_30_]], [[VAR_31_]]) : (tensor<1xf32>, tensor<4xi64>) -> tensor<1x1x1x4xf32>
// CHECK:           [[VAR_33_:%.+]] = "onnx.Mul"([[VAR_29_]], [[VAR_32_]]) : (tensor<1x1x1x4xf32>, tensor<1x1x1x4xf32>) -> tensor<1x1x1x4xf32>
// CHECK-DAG:       [[VAR_34_:%.+]] = "onnx.Add"([[VAR_33_]], [[VAR_11_]]) : (tensor<1x1x1x4xf32>, tensor<1x1x1x4xf32>) -> tensor<1x1x1x4xf32>
// CHECK-DAG:       [[VAR_35_:%.+]] = onnx.Constant dense<[1, 1, 4]> : tensor<3xi64>
// CHECK:           [[VAR_36_:%.+]] = "onnx.Reshape"([[VAR_34_]], [[VAR_35_]]) <{allowzero = 0 : si64}> : (tensor<1x1x1x4xf32>, tensor<3xi64>) -> tensor<1x1x4xf32>
// CHECK-DAG:       [[VAR_37_:%.+]] = "onnx.Softmax"([[VAR_36_]]) <{axis = -1 : si64}> : (tensor<1x1x4xf32>) -> tensor<1x1x4xf32>
// CHECK-DAG:       [[VAR_38_:%.+]] = "onnx.Shape"([[VAR_34_]]) <{start = 0 : si64}> : (tensor<1x1x1x4xf32>) -> tensor<4xi64>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:       [[VAR_39_:%.+]] = "onnx.Reshape"([[VAR_37_]], [[VAR_38_]]) <{allowzero = 0 : si64}> : (tensor<1x1x4xf32>, tensor<4xi64>) -> tensor<1x1x1x4xf32>
// CHECK-DAG:       [[VAR_40_:%.+]] = onnx.Constant dense<[1, 1, 4]> : tensor<3xi64>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:       [[VAR_41_:%.+]] = "onnx.Reshape"([[VAR_39_]], [[VAR_40_]]) <{allowzero = 0 : si64}> : (tensor<1x1x1x4xf32>, tensor<3xi64>) -> tensor<1x1x4xf32>
// CHECK-DAG:       [[VAR_42_:%.+]] = onnx.Constant dense<[1, 4, 2]> : tensor<3xi64>
// CHECK:           [[VAR_43_:%.+]] = "onnx.Reshape"([[V_]], [[VAR_42_]]) <{allowzero = 0 : si64}> : (tensor<1x1x4x2xf32>, tensor<3xi64>) -> tensor<1x4x2xf32>
// CHECK-DAG:       [[VAR_44_:%.+]] = "onnx.MatMul"([[VAR_41_]], [[VAR_43_]]) : (tensor<1x1x4xf32>, tensor<1x4x2xf32>) -> tensor<1x1x2xf32>
// CHECK-DAG:       [[VAR_45_:%.+]] = "onnx.Shape"([[VAR_39_]]) <{start = 0 : si64}> : (tensor<1x1x1x4xf32>) -> tensor<4xi64>
// CHECK-DAG:       [[VAR_46_:%.+]] = "onnx.Shape"([[V_]]) <{start = 0 : si64}> : (tensor<1x1x4x2xf32>) -> tensor<4xi64>
// CHECK-DAG:       [[VAR_47_:%.+]] = onnx.Constant dense<0> : tensor<1xi64>
// CHECK-DAG:       [[VAR_48_:%.+]] = onnx.Constant dense<1> : tensor<1xi64>
// CHECK-DAG:       [[VAR_49_:%.+]] = onnx.Constant dense<3> : tensor<1xi64>
// CHECK-DAG:       [[VAR_50_:%.+]] = onnx.Constant dense<2> : tensor<1xi64>
// CHECK-DAG:       [[VAR_51_:%.+]] = onnx.Constant dense<3> : tensor<1xi64>
// CHECK-DAG:       [[VAR_52_:%.+]] = onnx.Constant dense<4> : tensor<1xi64>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:       [[VAR_53_:%.+]] = "onnx.Slice"([[VAR_46_]], [[VAR_51_]], [[VAR_52_]], [[VAR_47_]], [[VAR_48_]]) : (tensor<4xi64>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<1xi64>
// CHECK-DAG:       [[VAR_54_:%.+]] = "onnx.Slice"([[VAR_45_]], [[VAR_47_]], [[VAR_49_]], [[VAR_47_]], [[VAR_48_]]) : (tensor<4xi64>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<3xi64>
// CHECK:           [[VAR_55_:%.+]] = "onnx.Concat"([[VAR_54_]], [[VAR_53_]]) <{axis = 0 : si64}> : (tensor<3xi64>, tensor<1xi64>) -> tensor<4xi64>
// CHECK-DAG:       [[VAR_56_:%.+]] = "onnx.Reshape"([[VAR_44_]], [[VAR_55_]]) <{allowzero = 0 : si64}> : (tensor<1x1x2xf32>, tensor<4xi64>) -> tensor<1x1x1x2xf32>
// CHECK-DAG:       [[VAR_57_:%.+]] = "onnx.NoValue"() : () -> none
// CHECK:           return [[VAR_56_]] : tensor<1x1x1x2xf32>
// CHECK:         }
}

// -----

// Same as above, with is_causal = 1: the causal mask (cache-aligned) is added
// on top of the padding mask.

func.func @test_attention_fixed_kv_cache_causal(%Q: tensor<1x1x2x2xf32>, %K: tensor<1x1x4x2xf32>, %V: tensor<1x1x4x2xf32>, %nonpad: tensor<1xi64>) -> tensor<1x1x2x2xf32> {
  %none0 = "onnx.NoValue"() : () -> none
  %none1 = "onnx.NoValue"() : () -> none
  %none2 = "onnx.NoValue"() : () -> none
  %Y, %pk, %pv, %qkmm = "onnx.Attention"(%Q, %K, %V, %none0, %none1, %none2, %nonpad) {is_causal = 1 : si64, qk_matmul_output_mode = 0 : si64, scale = 5.000000e-01 : f32, softcap = 0.000000e+00 : f32} : (tensor<1x1x2x2xf32>, tensor<1x1x4x2xf32>, tensor<1x1x4x2xf32>, none, none, none, tensor<1xi64>) -> (tensor<1x1x2x2xf32>, none, none, none)
  return %Y : tensor<1x1x2x2xf32>

// mlir2FileCheck.py -a '["Q","K","V","nonpad"]'
// CHECK-LABEL:  func.func @test_attention_fixed_kv_cache_causal
// CHECK-SAME:   ([[Q_:%.+]]: tensor<1x1x2x2xf32>, [[K_:%.+]]: tensor<1x1x4x2xf32>, [[V_:%.+]]: tensor<1x1x4x2xf32>, [[NONPAD_:%.+]]: tensor<1xi64>) -> tensor<1x1x2x2xf32> {
// CHECK-DAG:       [[VAR_0_:%.+]] = "onnx.NoValue"() : () -> none
// CHECK-DAG:       [[VAR_1_:%.+]] = "onnx.NoValue"() : () -> none
// CHECK-DAG:       [[VAR_2_:%.+]] = "onnx.NoValue"() : () -> none
// CHECK-DAG:       [[VAR_3_:%.+]] = onnx.Constant dense<0.000000e+00> : tensor<1xf32>
// CHECK-DAG:       [[VAR_4_:%.+]] = onnx.Constant dense<-1.000000e+09> : tensor<1xf32>
// CHECK-DAG:       [[VAR_5_:%.+]] = onnx.Constant dense<[0, 1, 2, 3]> : tensor<4xi64>
// CHECK-DAG:       [[VAR_6_:%.+]] = onnx.Constant dense<[1, 1, 1, 4]> : tensor<4xi64>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:       [[VAR_7_:%.+]] = "onnx.Reshape"([[VAR_5_]], [[VAR_6_]]) <{allowzero = 0 : si64}> : (tensor<4xi64>, tensor<4xi64>) -> tensor<1x1x1x4xi64>
// CHECK-DAG:       [[VAR_8_:%.+]] = onnx.Constant dense<[-1, 1, 1, 1]> : tensor<4xi64>
// CHECK:           [[VAR_9_:%.+]] = "onnx.Reshape"([[NONPAD_]], [[VAR_8_]]) <{allowzero = 0 : si64}> : (tensor<1xi64>, tensor<4xi64>) -> tensor<1x1x1x1xi64>
// CHECK:           [[VAR_10_:%.+]] = "onnx.Less"([[VAR_7_]], [[VAR_9_]]) : (tensor<1x1x1x4xi64>, tensor<1x1x1x1xi64>) -> tensor<1x1x1x4xi1>
// CHECK-DAG:       [[VAR_11_:%.+]] = "onnx.Where"([[VAR_10_]], [[VAR_3_]], [[VAR_4_]]) : (tensor<1x1x1x4xi1>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x1x1x4xf32>
// CHECK-DAG:       [[VAR_12_:%.+]] = onnx.Constant dense<[0, 1]> : tensor<2xi64>
// CHECK-DAG:       [[VAR_13_:%.+]] = onnx.Constant dense<[1, 1, 2, 1]> : tensor<4xi64>
// CHECK:           [[VAR_14_:%.+]] = "onnx.Reshape"([[VAR_12_]], [[VAR_13_]]) <{allowzero = 0 : si64}> : (tensor<2xi64>, tensor<4xi64>) -> tensor<1x1x2x1xi64>
// CHECK-DAG:       [[VAR_15_:%.+]] = "onnx.Sub"([[VAR_7_]], [[VAR_14_]]) : (tensor<1x1x1x4xi64>, tensor<1x1x2x1xi64>) -> tensor<1x1x2x4xi64>
// CHECK-DAG:       [[VAR_16_:%.+]] = onnx.Constant dense<2> : tensor<1xi64>
// CHECK:           [[VAR_17_:%.+]] = "onnx.Sub"([[VAR_9_]], [[VAR_16_]]) : (tensor<1x1x1x1xi64>, tensor<1xi64>) -> tensor<1x1x1x1xi64>
// CHECK:           [[VAR_18_:%.+]] = "onnx.LessOrEqual"([[VAR_15_]], [[VAR_17_]]) : (tensor<1x1x2x4xi64>, tensor<1x1x1x1xi64>) -> tensor<1x1x2x4xi1>
// CHECK:           [[VAR_19_:%.+]] = "onnx.Where"([[VAR_18_]], [[VAR_3_]], [[VAR_4_]]) : (tensor<1x1x2x4xi1>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x1x2x4xf32>
// CHECK-DAG:       [[VAR_20_:%.+]] = "onnx.Add"([[VAR_11_]], [[VAR_19_]]) : (tensor<1x1x1x4xf32>, tensor<1x1x2x4xf32>) -> tensor<1x1x2x4xf32>
// CHECK-DAG:       [[VAR_21_:%.+]] = "onnx.Transpose"([[K_]]) <{perm = [0, 1, 3, 2]}> : (tensor<1x1x4x2xf32>) -> tensor<1x1x2x4xf32>
// CHECK-DAG:       [[VAR_22_:%.+]] = onnx.Constant dense<[1, 2, 2]> : tensor<3xi64>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:       [[VAR_23_:%.+]] = "onnx.Reshape"([[Q_]], [[VAR_22_]]) <{allowzero = 0 : si64}> : (tensor<1x1x2x2xf32>, tensor<3xi64>) -> tensor<1x2x2xf32>
// CHECK-DAG:       [[VAR_24_:%.+]] = onnx.Constant dense<[1, 2, 4]> : tensor<3xi64>
// CHECK:           [[VAR_25_:%.+]] = "onnx.Reshape"([[VAR_21_]], [[VAR_24_]]) <{allowzero = 0 : si64}> : (tensor<1x1x2x4xf32>, tensor<3xi64>) -> tensor<1x2x4xf32>
// CHECK-DAG:       [[VAR_26_:%.+]] = "onnx.MatMul"([[VAR_23_]], [[VAR_25_]]) : (tensor<1x2x2xf32>, tensor<1x2x4xf32>) -> tensor<1x2x4xf32>
// CHECK-DAG:       [[VAR_27_:%.+]] = "onnx.Shape"([[Q_]]) <{start = 0 : si64}> : (tensor<1x1x2x2xf32>) -> tensor<4xi64>
// CHECK-DAG:       [[VAR_28_:%.+]] = "onnx.Shape"([[VAR_21_]]) <{start = 0 : si64}> : (tensor<1x1x2x4xf32>) -> tensor<4xi64>
// CHECK-DAG:       [[VAR_29_:%.+]] = onnx.Constant dense<0> : tensor<1xi64>
// CHECK-DAG:       [[VAR_30_:%.+]] = onnx.Constant dense<1> : tensor<1xi64>
// CHECK-DAG:       [[VAR_31_:%.+]] = onnx.Constant dense<3> : tensor<1xi64>
// CHECK-DAG:       [[VAR_32_:%.+]] = onnx.Constant dense<2> : tensor<1xi64>
// CHECK-DAG:       [[VAR_33_:%.+]] = onnx.Constant dense<3> : tensor<1xi64>
// CHECK-DAG:       [[VAR_34_:%.+]] = onnx.Constant dense<4> : tensor<1xi64>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:       [[VAR_35_:%.+]] = "onnx.Slice"([[VAR_28_]], [[VAR_33_]], [[VAR_34_]], [[VAR_29_]], [[VAR_30_]]) : (tensor<4xi64>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<1xi64>
// CHECK-DAG:       [[VAR_36_:%.+]] = "onnx.Slice"([[VAR_27_]], [[VAR_29_]], [[VAR_31_]], [[VAR_29_]], [[VAR_30_]]) : (tensor<4xi64>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<3xi64>
// CHECK:           [[VAR_37_:%.+]] = "onnx.Concat"([[VAR_36_]], [[VAR_35_]]) <{axis = 0 : si64}> : (tensor<3xi64>, tensor<1xi64>) -> tensor<4xi64>
// CHECK-DAG:       [[VAR_38_:%.+]] = "onnx.Reshape"([[VAR_26_]], [[VAR_37_]]) <{allowzero = 0 : si64}> : (tensor<1x2x4xf32>, tensor<4xi64>) -> tensor<1x1x2x4xf32>
// CHECK-DAG:       [[VAR_39_:%.+]] = onnx.Constant dense<5.000000e-01> : tensor<1xf32>
// CHECK:           [[VAR_40_:%.+]] = "onnx.Shape"([[VAR_38_]]) <{start = 0 : si64}> : (tensor<1x1x2x4xf32>) -> tensor<4xi64>
// CHECK:           [[VAR_41_:%.+]] = "onnx.Expand"([[VAR_39_]], [[VAR_40_]]) : (tensor<1xf32>, tensor<4xi64>) -> tensor<1x1x2x4xf32>
// CHECK:           [[VAR_42_:%.+]] = "onnx.Mul"([[VAR_38_]], [[VAR_41_]]) : (tensor<1x1x2x4xf32>, tensor<1x1x2x4xf32>) -> tensor<1x1x2x4xf32>
// CHECK-DAG:       [[VAR_43_:%.+]] = "onnx.Add"([[VAR_42_]], [[VAR_20_]]) : (tensor<1x1x2x4xf32>, tensor<1x1x2x4xf32>) -> tensor<1x1x2x4xf32>
// CHECK-DAG:       [[VAR_44_:%.+]] = onnx.Constant dense<[1, 2, 4]> : tensor<3xi64>
// CHECK:           [[VAR_45_:%.+]] = "onnx.Reshape"([[VAR_43_]], [[VAR_44_]]) <{allowzero = 0 : si64}> : (tensor<1x1x2x4xf32>, tensor<3xi64>) -> tensor<1x2x4xf32>
// CHECK-DAG:       [[VAR_46_:%.+]] = "onnx.Softmax"([[VAR_45_]]) <{axis = -1 : si64}> : (tensor<1x2x4xf32>) -> tensor<1x2x4xf32>
// CHECK-DAG:       [[VAR_47_:%.+]] = "onnx.Shape"([[VAR_43_]]) <{start = 0 : si64}> : (tensor<1x1x2x4xf32>) -> tensor<4xi64>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:       [[VAR_48_:%.+]] = "onnx.Reshape"([[VAR_46_]], [[VAR_47_]]) <{allowzero = 0 : si64}> : (tensor<1x2x4xf32>, tensor<4xi64>) -> tensor<1x1x2x4xf32>
// CHECK-DAG:       [[VAR_49_:%.+]] = onnx.Constant dense<[1, 2, 4]> : tensor<3xi64>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:       [[VAR_50_:%.+]] = "onnx.Reshape"([[VAR_48_]], [[VAR_49_]]) <{allowzero = 0 : si64}> : (tensor<1x1x2x4xf32>, tensor<3xi64>) -> tensor<1x2x4xf32>
// CHECK-DAG:       [[VAR_51_:%.+]] = onnx.Constant dense<[1, 4, 2]> : tensor<3xi64>
// CHECK:           [[VAR_52_:%.+]] = "onnx.Reshape"([[V_]], [[VAR_51_]]) <{allowzero = 0 : si64}> : (tensor<1x1x4x2xf32>, tensor<3xi64>) -> tensor<1x4x2xf32>
// CHECK-DAG:       [[VAR_53_:%.+]] = "onnx.MatMul"([[VAR_50_]], [[VAR_52_]]) : (tensor<1x2x4xf32>, tensor<1x4x2xf32>) -> tensor<1x2x2xf32>
// CHECK-DAG:       [[VAR_54_:%.+]] = "onnx.Shape"([[VAR_48_]]) <{start = 0 : si64}> : (tensor<1x1x2x4xf32>) -> tensor<4xi64>
// CHECK-DAG:       [[VAR_55_:%.+]] = "onnx.Shape"([[V_]]) <{start = 0 : si64}> : (tensor<1x1x4x2xf32>) -> tensor<4xi64>
// CHECK-DAG:       [[VAR_56_:%.+]] = onnx.Constant dense<0> : tensor<1xi64>
// CHECK-DAG:       [[VAR_57_:%.+]] = onnx.Constant dense<1> : tensor<1xi64>
// CHECK-DAG:       [[VAR_58_:%.+]] = onnx.Constant dense<3> : tensor<1xi64>
// CHECK-DAG:       [[VAR_59_:%.+]] = onnx.Constant dense<2> : tensor<1xi64>
// CHECK-DAG:       [[VAR_60_:%.+]] = onnx.Constant dense<3> : tensor<1xi64>
// CHECK-DAG:       [[VAR_61_:%.+]] = onnx.Constant dense<4> : tensor<1xi64>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:       [[VAR_62_:%.+]] = "onnx.Slice"([[VAR_55_]], [[VAR_60_]], [[VAR_61_]], [[VAR_56_]], [[VAR_57_]]) : (tensor<4xi64>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<1xi64>
// CHECK-DAG:       [[VAR_63_:%.+]] = "onnx.Slice"([[VAR_54_]], [[VAR_56_]], [[VAR_58_]], [[VAR_56_]], [[VAR_57_]]) : (tensor<4xi64>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<3xi64>
// CHECK:           [[VAR_64_:%.+]] = "onnx.Concat"([[VAR_63_]], [[VAR_62_]]) <{axis = 0 : si64}> : (tensor<3xi64>, tensor<1xi64>) -> tensor<4xi64>
// CHECK-DAG:       [[VAR_65_:%.+]] = "onnx.Reshape"([[VAR_53_]], [[VAR_64_]]) <{allowzero = 0 : si64}> : (tensor<1x2x2xf32>, tensor<4xi64>) -> tensor<1x1x2x2xf32>
// CHECK-DAG:       [[VAR_66_:%.+]] = "onnx.NoValue"() : () -> none
// CHECK:           return [[VAR_65_]] : tensor<1x1x2x2xf32>
// CHECK:         }
}

// -----

// COM: Z16 does not support transposed MatMul: do not split the permutation of
// COM: B and use the generic 3D pattern.
// GROUND-THIS: --shape-info=0:1x12x16x64,1:1x16x12x64
func.func @test_transpose_matmul_4D_no_split_transB_z16(%arg0: tensor<1x12x?x64xf32> {onnx.dim_params = "2:S"}, %arg1: tensor<1x?x12x64xf32> {onnx.dim_params = "1:S"}) -> (tensor<1x12x?x?xf32>) {
  %0 = "onnx.Transpose"(%arg1) <{perm = [0, 2, 3, 1]}> : (tensor<1x?x12x64xf32>) -> tensor<1x12x64x?xf32>
  %1 = "onnx.MatMul"(%arg0, %0) : (tensor<1x12x?x64xf32>, tensor<1x12x64x?xf32>) -> tensor<1x12x?x?xf32>
  return %1 : tensor<1x12x?x?xf32>

// mlir2FileCheck.py
// CHECK-LABEL:  func.func @test_transpose_matmul_4D_no_split_transB_z16
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<1x12x?x64xf32> {onnx.dim_params = "2:S"}, [[PARAM_1_:%.+]]: tensor<1x?x12x64xf32> {onnx.dim_params = "1:S"}) -> tensor<1x12x?x?xf32> {
// CHECK-DAG:       [[VAR_0_:%.+]] = "onnx.Transpose"([[PARAM_1_]]) <{perm = [0, 2, 3, 1]}> : (tensor<1x?x12x64xf32>) -> tensor<1x12x64x?xf32>
// CHECK-DAG:       [[VAR_1_:%.+]] = onnx.Constant dense<12> : tensor<1xi64>
// CHECK-DAG:       [[VAR_2_:%.+]] = "onnx.Dim"([[PARAM_0_]]) <{axis = 2 : si64}> : (tensor<1x12x?x64xf32>) -> tensor<1xi64>
// CHECK-DAG:       [[VAR_3_:%.+]] = onnx.Constant dense<64> : tensor<1xi64>
// CHECK:           [[VAR_4_:%.+]] = "onnx.Concat"([[VAR_1_]], [[VAR_2_]], [[VAR_3_]]) <{axis = 0 : si64}> : (tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<3xi64>
// CHECK-DAG:       [[VAR_5_:%.+]] = "onnx.Reshape"([[PARAM_0_]], [[VAR_4_]]) <{allowzero = 0 : si64}> : (tensor<1x12x?x64xf32>, tensor<3xi64>) -> tensor<12x?x64xf32>
// CHECK-DAG:       [[VAR_6_:%.+]] = onnx.Constant dense<12> : tensor<1xi64>
// CHECK-DAG:       [[VAR_7_:%.+]] = onnx.Constant dense<64> : tensor<1xi64>
// CHECK-DAG:       [[VAR_8_:%.+]] = "onnx.Dim"([[VAR_0_]]) <{axis = 3 : si64}> : (tensor<1x12x64x?xf32>) -> tensor<1xi64>
// CHECK:           [[VAR_9_:%.+]] = "onnx.Concat"([[VAR_6_]], [[VAR_7_]], [[VAR_8_]]) <{axis = 0 : si64}> : (tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<3xi64>
// CHECK:           [[VAR_10_:%.+]] = "onnx.Reshape"([[VAR_0_]], [[VAR_9_]]) <{allowzero = 0 : si64}> : (tensor<1x12x64x?xf32>, tensor<3xi64>) -> tensor<12x64x?xf32>
// CHECK-DAG:       [[VAR_11_:%.+]] = "onnx.MatMul"([[VAR_5_]], [[VAR_10_]]) : (tensor<12x?x64xf32>, tensor<12x64x?xf32>) -> tensor<12x?x?xf32>
// CHECK-DAG:       [[VAR_12_:%.+]] = "onnx.Shape"([[PARAM_0_]]) <{start = 0 : si64}> : (tensor<1x12x?x64xf32>) -> tensor<4xi64>
// CHECK-DAG:       [[VAR_13_:%.+]] = "onnx.Shape"([[VAR_0_]]) <{start = 0 : si64}> : (tensor<1x12x64x?xf32>) -> tensor<4xi64>
// CHECK-DAG:       [[VAR_14_:%.+]] = onnx.Constant dense<0> : tensor<1xi64>
// CHECK-DAG:       [[VAR_15_:%.+]] = onnx.Constant dense<1> : tensor<1xi64>
// CHECK-DAG:       [[VAR_16_:%.+]] = onnx.Constant dense<3> : tensor<1xi64>
// CHECK-DAG:       [[VAR_17_:%.+]] = onnx.Constant dense<2> : tensor<1xi64>
// CHECK-DAG:       [[VAR_18_:%.+]] = onnx.Constant dense<3> : tensor<1xi64>
// CHECK-DAG:       [[VAR_19_:%.+]] = onnx.Constant dense<4> : tensor<1xi64>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:       [[VAR_20_:%.+]] = "onnx.Slice"([[VAR_13_]], [[VAR_18_]], [[VAR_19_]], [[VAR_14_]], [[VAR_15_]]) : (tensor<4xi64>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<1xi64>
// CHECK-DAG:       [[VAR_21_:%.+]] = "onnx.Slice"([[VAR_12_]], [[VAR_14_]], [[VAR_16_]], [[VAR_14_]], [[VAR_15_]]) : (tensor<4xi64>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<3xi64>
// CHECK:           [[VAR_22_:%.+]] = "onnx.Concat"([[VAR_21_]], [[VAR_20_]]) <{axis = 0 : si64}> : (tensor<3xi64>, tensor<1xi64>) -> tensor<4xi64>
// CHECK:           [[VAR_23_:%.+]] = "onnx.Reshape"([[VAR_11_]], [[VAR_22_]]) <{allowzero = 0 : si64}> : (tensor<12x?x?xf32>, tensor<4xi64>) -> tensor<1x12x?x?xf32>
// CHECK:           return [[VAR_23_]] : tensor<1x12x?x?xf32>
// CHECK:         }
}


// -----

// Test: Rewrite4DAddTo3DPattern without Mul (backward compatibility)
func.func @test_reshape_add_reshape_no_mul(%arg0: tensor<2x3x4xf32>, %arg1: tensor<2x3x4xf32>) -> tensor<2x3x4xf32> {
  %shape_4d = onnx.Constant dense<[1, 2, 3, 4]> : tensor<4xi64>
  %shape_3d = onnx.Constant dense<[2, 3, 4]> : tensor<3xi64>
  
  %0 = "onnx.Reshape"(%arg0, %shape_4d) : (tensor<2x3x4xf32>, tensor<4xi64>) -> tensor<1x2x3x4xf32>
  %1 = "onnx.Reshape"(%arg1, %shape_4d) : (tensor<2x3x4xf32>, tensor<4xi64>) -> tensor<1x2x3x4xf32>
  %2 = "onnx.Add"(%0, %1) : (tensor<1x2x3x4xf32>, tensor<1x2x3x4xf32>) -> tensor<1x2x3x4xf32>
  %3 = "onnx.Reshape"(%2, %shape_3d) : (tensor<1x2x3x4xf32>, tensor<3xi64>) -> tensor<2x3x4xf32>
  
  return %3 : tensor<2x3x4xf32>

// CHECK-LABEL:  func.func @test_reshape_add_reshape_no_mul
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<2x3x4xf32>, [[PARAM_1_:%.+]]: tensor<2x3x4xf32>) -> tensor<2x3x4xf32> {
// CHECK:           [[VAR_0_:%.+]] = "onnx.Add"([[PARAM_0_]], [[PARAM_1_]]) : (tensor<2x3x4xf32>, tensor<2x3x4xf32>) -> tensor<2x3x4xf32>
// CHECK:           return [[VAR_0_]] : tensor<2x3x4xf32>
}

// -----

// Test: Rewrite4DAddTo3DPattern with Mul on one operand
func.func @test_reshape_mul_add_reshape_one_mul(%arg0: tensor<2x3x4xf32>, %arg1: tensor<2x3x4xf32>, %arg2: tensor<2x3x4xf32>) -> tensor<2x3x4xf32> {
  %shape_4d = onnx.Constant dense<[1, 2, 3, 4]> : tensor<4xi64>
  %shape_3d = onnx.Constant dense<[2, 3, 4]> : tensor<3xi64>
  
  %0 = "onnx.Reshape"(%arg0, %shape_4d) : (tensor<2x3x4xf32>, tensor<4xi64>) -> tensor<1x2x3x4xf32>
  %1 = "onnx.Reshape"(%arg1, %shape_4d) : (tensor<2x3x4xf32>, tensor<4xi64>) -> tensor<1x2x3x4xf32>
  %2 = "onnx.Reshape"(%arg2, %shape_4d) : (tensor<2x3x4xf32>, tensor<4xi64>) -> tensor<1x2x3x4xf32>
  %3 = "onnx.Mul"(%0, %1) : (tensor<1x2x3x4xf32>, tensor<1x2x3x4xf32>) -> tensor<1x2x3x4xf32>
  %4 = "onnx.Add"(%3, %2) : (tensor<1x2x3x4xf32>, tensor<1x2x3x4xf32>) -> tensor<1x2x3x4xf32>
  %5 = "onnx.Reshape"(%4, %shape_3d) : (tensor<1x2x3x4xf32>, tensor<3xi64>) -> tensor<2x3x4xf32>
  
  return %5 : tensor<2x3x4xf32>

// CHECK-LABEL:  func.func @test_reshape_mul_add_reshape_one_mul
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<2x3x4xf32>, [[PARAM_1_:%.+]]: tensor<2x3x4xf32>, [[PARAM_2_:%.+]]: tensor<2x3x4xf32>) -> tensor<2x3x4xf32> {
// CHECK:           [[VAR_0_:%.+]] = "onnx.Mul"([[PARAM_0_]], [[PARAM_1_]]) : (tensor<2x3x4xf32>, tensor<2x3x4xf32>) -> tensor<2x3x4xf32>
// CHECK:           [[VAR_1_:%.+]] = "onnx.Add"([[VAR_0_]], [[PARAM_2_]]) : (tensor<2x3x4xf32>, tensor<2x3x4xf32>) -> tensor<2x3x4xf32>
// CHECK:           return [[VAR_1_]] : tensor<2x3x4xf32>
}

// -----

// Test: Rewrite4DAddTo3DPattern with Mul on both operands
func.func @test_reshape_mul_add_reshape_both_mul(%arg0: tensor<2x3x4xf32>, %arg1: tensor<2x3x4xf32>, %arg2: tensor<2x3x4xf32>, %arg3: tensor<2x3x4xf32>) -> tensor<2x3x4xf32> {
  %shape_4d = onnx.Constant dense<[1, 2, 3, 4]> : tensor<4xi64>
  %shape_3d = onnx.Constant dense<[2, 3, 4]> : tensor<3xi64>
  
  %0 = "onnx.Reshape"(%arg0, %shape_4d) : (tensor<2x3x4xf32>, tensor<4xi64>) -> tensor<1x2x3x4xf32>
  %1 = "onnx.Reshape"(%arg1, %shape_4d) : (tensor<2x3x4xf32>, tensor<4xi64>) -> tensor<1x2x3x4xf32>
  %2 = "onnx.Reshape"(%arg2, %shape_4d) : (tensor<2x3x4xf32>, tensor<4xi64>) -> tensor<1x2x3x4xf32>
  %3 = "onnx.Reshape"(%arg3, %shape_4d) : (tensor<2x3x4xf32>, tensor<4xi64>) -> tensor<1x2x3x4xf32>
  %4 = "onnx.Mul"(%0, %1) : (tensor<1x2x3x4xf32>, tensor<1x2x3x4xf32>) -> tensor<1x2x3x4xf32>
  %5 = "onnx.Mul"(%2, %3) : (tensor<1x2x3x4xf32>, tensor<1x2x3x4xf32>) -> tensor<1x2x3x4xf32>
  %6 = "onnx.Add"(%4, %5) : (tensor<1x2x3x4xf32>, tensor<1x2x3x4xf32>) -> tensor<1x2x3x4xf32>
  %7 = "onnx.Reshape"(%6, %shape_3d) : (tensor<1x2x3x4xf32>, tensor<3xi64>) -> tensor<2x3x4xf32>
  
  return %7 : tensor<2x3x4xf32>

// CHECK-LABEL:  func.func @test_reshape_mul_add_reshape_both_mul
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<2x3x4xf32>, [[PARAM_1_:%.+]]: tensor<2x3x4xf32>, [[PARAM_2_:%.+]]: tensor<2x3x4xf32>, [[PARAM_3_:%.+]]: tensor<2x3x4xf32>) -> tensor<2x3x4xf32> {
// CHECK:           [[VAR_0_:%.+]] = "onnx.Mul"([[PARAM_0_]], [[PARAM_1_]]) : (tensor<2x3x4xf32>, tensor<2x3x4xf32>) -> tensor<2x3x4xf32>
// CHECK:           [[VAR_1_:%.+]] = "onnx.Mul"([[PARAM_2_]], [[PARAM_3_]]) : (tensor<2x3x4xf32>, tensor<2x3x4xf32>) -> tensor<2x3x4xf32>
// CHECK:           [[VAR_2_:%.+]] = "onnx.Add"([[VAR_0_]], [[VAR_1_]]) : (tensor<2x3x4xf32>, tensor<2x3x4xf32>) -> tensor<2x3x4xf32>
// CHECK:           return [[VAR_2_]] : tensor<2x3x4xf32>
}
