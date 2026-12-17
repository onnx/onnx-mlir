// RUN: onnx-mlir-opt --march=z16 --maccel=NNPA --rewrite-onnx-for-zhigh %s -split-input-file | FileCheck %s

// COM: Mask constant clamping in --rewrite-onnx-for-zhigh: cases where every
// COM: constant must stay unchanged, one per documented restriction. Nothing
// COM: changes, so there is nothing to ground; the clamped cases are in
// COM: rewrite-onnx-for-zhigh-clamp-mask.mlir.

// -----

// COM: The mask itself is also returned, so its constant is kept.
func.func @test_mask_escapes(%pad: tensor<1x4xi1> {onnx.name = "pad"}, %s: tensor<3x4xf32> {onnx.name = "s"}) -> (tensor<3x4xf32> {onnx.name = "y"}, tensor<1x4xf32> {onnx.name = "m"}) {
  %min = onnx.Constant dense<-3.40282347E+38> : tensor<f32>
  %zero = onnx.Constant dense<0.000000e+00> : tensor<f32>
  %m = "onnx.Where"(%pad, %min, %zero) : (tensor<1x4xi1>, tensor<f32>, tensor<f32>) -> tensor<1x4xf32>
  %a = "onnx.Add"(%s, %m) : (tensor<3x4xf32>, tensor<1x4xf32>) -> tensor<3x4xf32>
  %y = "onnx.Softmax"(%a) {axis = -1 : si64} : (tensor<3x4xf32>) -> tensor<3x4xf32>
  return %y, %m : tensor<3x4xf32>, tensor<1x4xf32>


// CHECK-LABEL:  func.func @test_mask_escapes
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<1x4xi1> {onnx.name = "pad"}, [[PARAM_1_:%.+]]: tensor<3x4xf32> {onnx.name = "s"}) -> (tensor<3x4xf32> {onnx.name = "y"}, tensor<1x4xf32> {onnx.name = "m"}) {
// CHECK-DAG:       [[VAR_0_:%.+]] = onnx.Constant dense<-3.40282347E+38> : tensor<f32>
// CHECK-DAG:       [[VAR_1_:%.+]] = onnx.Constant dense<0.000000e+00> : tensor<f32>
// CHECK:           [[VAR_2_:%.+]] = "onnx.Where"([[PARAM_0_]], [[VAR_0_]], [[VAR_1_]]) : (tensor<1x4xi1>, tensor<f32>, tensor<f32>) -> tensor<1x4xf32>
// CHECK:           [[VAR_3_:%.+]] = "onnx.Add"([[PARAM_1_]], [[VAR_2_]]) : (tensor<3x4xf32>, tensor<1x4xf32>) -> tensor<3x4xf32>
// CHECK:           [[VAR_4_:%.+]] = "onnx.Softmax"([[VAR_3_]]) <{axis = -1 : si64}> : (tensor<3x4xf32>) -> tensor<3x4xf32>
// CHECK:           return [[VAR_4_]], [[VAR_2_]] : tensor<3x4xf32>, tensor<1x4xf32>
// CHECK:         }

}

// -----

// COM: A mask scaled by Mul ((1 - mask) * -FLT_MAX): Mul is not followed.
func.func @test_mul_mask(%mask: tensor<1x4xf32> {onnx.name = "mask"}, %s: tensor<3x4xf32> {onnx.name = "s"}) -> (tensor<3x4xf32> {onnx.name = "y"}) {
  %min = onnx.Constant dense<-3.40282347E+38> : tensor<f32>
  %one = onnx.Constant dense<1.000000e+00> : tensor<f32>
  %inv = "onnx.Sub"(%one, %mask) : (tensor<f32>, tensor<1x4xf32>) -> tensor<1x4xf32>
  %m = "onnx.Mul"(%inv, %min) : (tensor<1x4xf32>, tensor<f32>) -> tensor<1x4xf32>
  %a = "onnx.Add"(%s, %m) : (tensor<3x4xf32>, tensor<1x4xf32>) -> tensor<3x4xf32>
  %y = "onnx.Softmax"(%a) {axis = -1 : si64} : (tensor<3x4xf32>) -> tensor<3x4xf32>
  return %y : tensor<3x4xf32>


// CHECK-LABEL:  func.func @test_mul_mask
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<1x4xf32> {onnx.name = "mask"}, [[PARAM_1_:%.+]]: tensor<3x4xf32> {onnx.name = "s"}) -> (tensor<3x4xf32> {onnx.name = "y"}) {
// CHECK-DAG:       [[VAR_0_:%.+]] = onnx.Constant dense<-3.40282347E+38> : tensor<f32>
// CHECK-DAG:       [[VAR_1_:%.+]] = onnx.Constant dense<1.000000e+00> : tensor<f32>
// CHECK-DAG:       [[VAR_2_:%.+]] = "onnx.Shape"([[PARAM_0_]]) <{start = 0 : si64}> : (tensor<1x4xf32>) -> tensor<2xi64>
// CHECK:           [[VAR_3_:%.+]] = "onnx.Expand"([[VAR_1_]], [[VAR_2_]]) : (tensor<f32>, tensor<2xi64>) -> tensor<1x4xf32>
// CHECK:           [[VAR_4_:%.+]] = "onnx.Sub"([[VAR_3_]], [[PARAM_0_]]) : (tensor<1x4xf32>, tensor<1x4xf32>) -> tensor<1x4xf32>
// CHECK:           [[VAR_5_:%.+]] = "onnx.Shape"([[VAR_4_]]) <{start = 0 : si64}> : (tensor<1x4xf32>) -> tensor<2xi64>
// CHECK:           [[VAR_6_:%.+]] = "onnx.Expand"([[VAR_0_]], [[VAR_5_]]) : (tensor<f32>, tensor<2xi64>) -> tensor<1x4xf32>
// CHECK:           [[VAR_7_:%.+]] = "onnx.Mul"([[VAR_4_]], [[VAR_6_]]) : (tensor<1x4xf32>, tensor<1x4xf32>) -> tensor<1x4xf32>
// CHECK:           [[VAR_8_:%.+]] = "onnx.Add"([[PARAM_1_]], [[VAR_7_]]) : (tensor<3x4xf32>, tensor<1x4xf32>) -> tensor<3x4xf32>
// CHECK:           [[VAR_9_:%.+]] = "onnx.Softmax"([[VAR_8_]]) <{axis = -1 : si64}> : (tensor<3x4xf32>) -> tensor<3x4xf32>
// CHECK:           return [[VAR_9_]] : tensor<3x4xf32>
// CHECK:         }

}

// -----

// COM: The second operand of Sub is negated, so it is not followed.
func.func @test_sub_rhs(%pad: tensor<1x4xi1> {onnx.name = "pad"}, %s: tensor<3x4xf32> {onnx.name = "s"}) -> (tensor<3x4xf32> {onnx.name = "y"}) {
  %min = onnx.Constant dense<-3.40282347E+38> : tensor<f32>
  %zero = onnx.Constant dense<0.000000e+00> : tensor<f32>
  %m = "onnx.Where"(%pad, %min, %zero) : (tensor<1x4xi1>, tensor<f32>, tensor<f32>) -> tensor<1x4xf32>
  %a = "onnx.Sub"(%s, %m) : (tensor<3x4xf32>, tensor<1x4xf32>) -> tensor<3x4xf32>
  %y = "onnx.Softmax"(%a) {axis = -1 : si64} : (tensor<3x4xf32>) -> tensor<3x4xf32>
  return %y : tensor<3x4xf32>


// CHECK-LABEL:  func.func @test_sub_rhs
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<1x4xi1> {onnx.name = "pad"}, [[PARAM_1_:%.+]]: tensor<3x4xf32> {onnx.name = "s"}) -> (tensor<3x4xf32> {onnx.name = "y"}) {
// CHECK-DAG:       [[VAR_0_:%.+]] = onnx.Constant dense<-3.40282347E+38> : tensor<f32>
// CHECK-DAG:       [[VAR_1_:%.+]] = onnx.Constant dense<0.000000e+00> : tensor<f32>
// CHECK:           [[VAR_2_:%.+]] = "onnx.Where"([[PARAM_0_]], [[VAR_0_]], [[VAR_1_]]) : (tensor<1x4xi1>, tensor<f32>, tensor<f32>) -> tensor<1x4xf32>
// CHECK:           [[VAR_3_:%.+]] = "onnx.Sub"([[PARAM_1_]], [[VAR_2_]]) : (tensor<3x4xf32>, tensor<1x4xf32>) -> tensor<3x4xf32>
// CHECK:           [[VAR_4_:%.+]] = "onnx.Softmax"([[VAR_3_]]) <{axis = -1 : si64}> : (tensor<3x4xf32>) -> tensor<3x4xf32>
// CHECK:           return [[VAR_4_]] : tensor<3x4xf32>
// CHECK:         }

}

// -----

// COM: A Cast that changes the element type (f64 to f32) is not followed.
func.func @test_cast_type_change(%pad: tensor<1x4xi1> {onnx.name = "pad"}, %s: tensor<3x4xf32> {onnx.name = "s"}) -> (tensor<3x4xf32> {onnx.name = "y"}) {
  %min = onnx.Constant dense<-1.7976931348623157E+308> : tensor<f64>
  %zero = onnx.Constant dense<0.000000e+00> : tensor<f64>
  %m = "onnx.Where"(%pad, %min, %zero) : (tensor<1x4xi1>, tensor<f64>, tensor<f64>) -> tensor<1x4xf64>
  %c = "onnx.Cast"(%m) {saturate = 1 : si64, to = f32} : (tensor<1x4xf64>) -> tensor<1x4xf32>
  %a = "onnx.Add"(%s, %c) : (tensor<3x4xf32>, tensor<1x4xf32>) -> tensor<3x4xf32>
  %y = "onnx.Softmax"(%a) {axis = -1 : si64} : (tensor<3x4xf32>) -> tensor<3x4xf32>
  return %y : tensor<3x4xf32>


// CHECK-LABEL:  func.func @test_cast_type_change
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<1x4xi1> {onnx.name = "pad"}, [[PARAM_1_:%.+]]: tensor<3x4xf32> {onnx.name = "s"}) -> (tensor<3x4xf32> {onnx.name = "y"}) {
// CHECK-DAG:       [[VAR_0_:%.+]] = onnx.Constant dense<-1.7976931348623157E+308> : tensor<f64>
// CHECK-DAG:       [[VAR_1_:%.+]] = onnx.Constant dense<0.000000e+00> : tensor<f64>
// CHECK:           [[VAR_2_:%.+]] = "onnx.Where"([[PARAM_0_]], [[VAR_0_]], [[VAR_1_]]) : (tensor<1x4xi1>, tensor<f64>, tensor<f64>) -> tensor<1x4xf64>
// CHECK:           [[VAR_3_:%.+]] = "onnx.Cast"([[VAR_2_]]) <{saturate = 1 : si64, to = f32}> : (tensor<1x4xf64>) -> tensor<1x4xf32>
// CHECK:           [[VAR_4_:%.+]] = "onnx.Add"([[PARAM_1_]], [[VAR_3_]]) : (tensor<3x4xf32>, tensor<1x4xf32>) -> tensor<3x4xf32>
// CHECK:           [[VAR_5_:%.+]] = "onnx.Softmax"([[VAR_4_]]) <{axis = -1 : si64}> : (tensor<3x4xf32>) -> tensor<3x4xf32>
// CHECK:           return [[VAR_5_]] : tensor<3x4xf32>
// CHECK:         }

}

// -----

// COM: A boolean attn_mask of onnx.Attention is not a sink (only float masks
// COM: are added to the scores); the unrelated -FLT_MAX constant is kept.
func.func @test_attention_bool_mask(%Q: tensor<1x1x2x2xf32> {onnx.name = "q"}, %K: tensor<1x1x3x2xf32> {onnx.name = "k"}, %V: tensor<1x1x3x2xf32> {onnx.name = "v"}, %pad: tensor<1x1x1x3xi1> {onnx.name = "pad"}) -> (tensor<1x1x2x2xf32> {onnx.name = "y"}, tensor<1x1x1x3xf32> {onnx.name = "m"}) {
  %none = "onnx.NoValue"() {value} : () -> none
  %min = onnx.Constant dense<-3.40282347E+38> : tensor<f32>
  %zero = onnx.Constant dense<0.000000e+00> : tensor<f32>
  %m = "onnx.Where"(%pad, %min, %zero) : (tensor<1x1x1x3xi1>, tensor<f32>, tensor<f32>) -> tensor<1x1x1x3xf32>
  %Y, %pk, %pv, %qk = "onnx.Attention"(%Q, %K, %V, %pad, %none, %none, %none) {is_causal = 0 : si64, qk_matmul_output_mode = 0 : si64, softcap = 0.000000e+00 : f32} : (tensor<1x1x2x2xf32>, tensor<1x1x3x2xf32>, tensor<1x1x3x2xf32>, tensor<1x1x1x3xi1>, none, none, none) -> (tensor<1x1x2x2xf32>, none, none, none)
  return %Y, %m : tensor<1x1x2x2xf32>, tensor<1x1x1x3xf32>


// CHECK-LABEL:  func.func @test_attention_bool_mask
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<1x1x2x2xf32> {onnx.name = "q"}, [[PARAM_1_:%.+]]: tensor<1x1x3x2xf32> {onnx.name = "k"}, [[PARAM_2_:%.+]]: tensor<1x1x3x2xf32> {onnx.name = "v"}, [[PARAM_3_:%.+]]: tensor<1x1x1x3xi1> {onnx.name = "pad"}) -> (tensor<1x1x2x2xf32> {onnx.name = "y"}, tensor<1x1x1x3xf32> {onnx.name = "m"}) {
// CHECK-DAG:       [[VAR_0_:%.+]] = "onnx.NoValue"() <{value}> : () -> none
// CHECK-DAG:       [[VAR_1_:%.+]] = onnx.Constant dense<-3.40282347E+38> : tensor<f32>
// CHECK-DAG:       [[VAR_2_:%.+]] = onnx.Constant dense<0.000000e+00> : tensor<f32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:       [[VAR_3_:%.+]] = "onnx.Where"([[PARAM_3_]], [[VAR_1_]], [[VAR_2_]]) : (tensor<1x1x1x3xi1>, tensor<f32>, tensor<f32>) -> tensor<1x1x1x3xf32>
// CHECK-DAG:       [[VAR_4_:%.+]] = "onnx.Transpose"([[PARAM_1_]]) <{perm = [0, 1, 3, 2]}> : (tensor<1x1x3x2xf32>) -> tensor<1x1x2x3xf32>
// CHECK-DAG:       [[VAR_5_:%.+]] = onnx.Constant dense<[1, 2, 2]> : tensor<3xi64>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:       [[VAR_6_:%.+]] = "onnx.Reshape"([[PARAM_0_]], [[VAR_5_]]) <{allowzero = 0 : si64}> : (tensor<1x1x2x2xf32>, tensor<3xi64>) -> tensor<1x2x2xf32>
// CHECK-DAG:       [[VAR_7_:%.+]] = onnx.Constant dense<[1, 2, 3]> : tensor<3xi64>
// CHECK:           [[VAR_8_:%.+]] = "onnx.Reshape"([[VAR_4_]], [[VAR_7_]]) <{allowzero = 0 : si64}> : (tensor<1x1x2x3xf32>, tensor<3xi64>) -> tensor<1x2x3xf32>
// CHECK-DAG:       [[VAR_9_:%.+]] = "onnx.MatMul"([[VAR_6_]], [[VAR_8_]]) : (tensor<1x2x2xf32>, tensor<1x2x3xf32>) -> tensor<1x2x3xf32>
// CHECK-DAG:       [[VAR_10_:%.+]] = "onnx.Shape"([[PARAM_0_]]) <{start = 0 : si64}> : (tensor<1x1x2x2xf32>) -> tensor<4xi64>
// CHECK-DAG:       [[VAR_11_:%.+]] = "onnx.Shape"([[VAR_4_]]) <{start = 0 : si64}> : (tensor<1x1x2x3xf32>) -> tensor<4xi64>
// CHECK-DAG:       [[VAR_12_:%.+]] = onnx.Constant dense<0> : tensor<1xi64>
// CHECK-DAG:       [[VAR_13_:%.+]] = onnx.Constant dense<1> : tensor<1xi64>
// CHECK-DAG:       [[VAR_14_:%.+]] = onnx.Constant dense<3> : tensor<1xi64>
// CHECK-DAG:       [[VAR_15_:%.+]] = onnx.Constant dense<2> : tensor<1xi64>
// CHECK-DAG:       [[VAR_16_:%.+]] = onnx.Constant dense<3> : tensor<1xi64>
// CHECK-DAG:       [[VAR_17_:%.+]] = onnx.Constant dense<4> : tensor<1xi64>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:       [[VAR_18_:%.+]] = "onnx.Slice"([[VAR_11_]], [[VAR_16_]], [[VAR_17_]], [[VAR_12_]], [[VAR_13_]]) : (tensor<4xi64>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<1xi64>
// CHECK-DAG:       [[VAR_19_:%.+]] = "onnx.Slice"([[VAR_10_]], [[VAR_12_]], [[VAR_14_]], [[VAR_12_]], [[VAR_13_]]) : (tensor<4xi64>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<3xi64>
// CHECK:           [[VAR_20_:%.+]] = "onnx.Concat"([[VAR_19_]], [[VAR_18_]]) <{axis = 0 : si64}> : (tensor<3xi64>, tensor<1xi64>) -> tensor<4xi64>
// CHECK-DAG:       [[VAR_21_:%.+]] = "onnx.Reshape"([[VAR_9_]], [[VAR_20_]]) <{allowzero = 0 : si64}> : (tensor<1x2x3xf32>, tensor<4xi64>) -> tensor<1x1x2x3xf32>
// CHECK-DAG:       [[VAR_22_:%.+]] = onnx.Constant dense<0.707106769> : tensor<1xf32>
// CHECK:           [[VAR_23_:%.+]] = "onnx.Shape"([[VAR_21_]]) <{start = 0 : si64}> : (tensor<1x1x2x3xf32>) -> tensor<4xi64>
// CHECK:           [[VAR_24_:%.+]] = "onnx.Expand"([[VAR_22_]], [[VAR_23_]]) : (tensor<1xf32>, tensor<4xi64>) -> tensor<1x1x2x3xf32>
// CHECK-DAG:       [[VAR_25_:%.+]] = "onnx.Mul"([[VAR_21_]], [[VAR_24_]]) : (tensor<1x1x2x3xf32>, tensor<1x1x2x3xf32>) -> tensor<1x1x2x3xf32>
// CHECK-DAG:       [[VAR_26_:%.+]] = onnx.Constant dense<0.000000e+00> : tensor<1xf32>
// CHECK-DAG:       [[VAR_27_:%.+]] = onnx.Constant dense<-1.000000e+09> : tensor<1xf32>
// CHECK:           [[VAR_28_:%.+]] = "onnx.Where"([[PARAM_3_]], [[VAR_26_]], [[VAR_27_]]) : (tensor<1x1x1x3xi1>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x1x1x3xf32>
// CHECK-DAG:       [[VAR_29_:%.+]] = "onnx.Add"([[VAR_25_]], [[VAR_28_]]) : (tensor<1x1x2x3xf32>, tensor<1x1x1x3xf32>) -> tensor<1x1x2x3xf32>
// CHECK-DAG:       [[VAR_30_:%.+]] = onnx.Constant dense<[1, 2, 3]> : tensor<3xi64>
// CHECK:           [[VAR_31_:%.+]] = "onnx.Reshape"([[VAR_29_]], [[VAR_30_]]) <{allowzero = 0 : si64}> : (tensor<1x1x2x3xf32>, tensor<3xi64>) -> tensor<1x2x3xf32>
// CHECK-DAG:       [[VAR_32_:%.+]] = "onnx.Softmax"([[VAR_31_]]) <{axis = -1 : si64}> : (tensor<1x2x3xf32>) -> tensor<1x2x3xf32>
// CHECK-DAG:       [[VAR_33_:%.+]] = "onnx.Shape"([[VAR_29_]]) <{start = 0 : si64}> : (tensor<1x1x2x3xf32>) -> tensor<4xi64>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:       [[VAR_34_:%.+]] = "onnx.Reshape"([[VAR_32_]], [[VAR_33_]]) <{allowzero = 0 : si64}> : (tensor<1x2x3xf32>, tensor<4xi64>) -> tensor<1x1x2x3xf32>
// CHECK-DAG:       [[VAR_35_:%.+]] = onnx.Constant dense<[1, 2, 3]> : tensor<3xi64>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:       [[VAR_36_:%.+]] = "onnx.Reshape"([[VAR_34_]], [[VAR_35_]]) <{allowzero = 0 : si64}> : (tensor<1x1x2x3xf32>, tensor<3xi64>) -> tensor<1x2x3xf32>
// CHECK-DAG:       [[VAR_37_:%.+]] = onnx.Constant dense<[1, 3, 2]> : tensor<3xi64>
// CHECK:           [[VAR_38_:%.+]] = "onnx.Reshape"([[PARAM_2_]], [[VAR_37_]]) <{allowzero = 0 : si64}> : (tensor<1x1x3x2xf32>, tensor<3xi64>) -> tensor<1x3x2xf32>
// CHECK-DAG:       [[VAR_39_:%.+]] = "onnx.MatMul"([[VAR_36_]], [[VAR_38_]]) : (tensor<1x2x3xf32>, tensor<1x3x2xf32>) -> tensor<1x2x2xf32>
// CHECK-DAG:       [[VAR_40_:%.+]] = "onnx.Shape"([[VAR_34_]]) <{start = 0 : si64}> : (tensor<1x1x2x3xf32>) -> tensor<4xi64>
// CHECK-DAG:       [[VAR_41_:%.+]] = "onnx.Shape"([[PARAM_2_]]) <{start = 0 : si64}> : (tensor<1x1x3x2xf32>) -> tensor<4xi64>
// CHECK-DAG:       [[VAR_42_:%.+]] = onnx.Constant dense<0> : tensor<1xi64>
// CHECK-DAG:       [[VAR_43_:%.+]] = onnx.Constant dense<1> : tensor<1xi64>
// CHECK-DAG:       [[VAR_44_:%.+]] = onnx.Constant dense<3> : tensor<1xi64>
// CHECK-DAG:       [[VAR_45_:%.+]] = onnx.Constant dense<2> : tensor<1xi64>
// CHECK-DAG:       [[VAR_46_:%.+]] = onnx.Constant dense<3> : tensor<1xi64>
// CHECK-DAG:       [[VAR_47_:%.+]] = onnx.Constant dense<4> : tensor<1xi64>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:       [[VAR_48_:%.+]] = "onnx.Slice"([[VAR_41_]], [[VAR_46_]], [[VAR_47_]], [[VAR_42_]], [[VAR_43_]]) : (tensor<4xi64>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<1xi64>
// CHECK-DAG:       [[VAR_49_:%.+]] = "onnx.Slice"([[VAR_40_]], [[VAR_42_]], [[VAR_44_]], [[VAR_42_]], [[VAR_43_]]) : (tensor<4xi64>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<3xi64>
// CHECK:           [[VAR_50_:%.+]] = "onnx.Concat"([[VAR_49_]], [[VAR_48_]]) <{axis = 0 : si64}> : (tensor<3xi64>, tensor<1xi64>) -> tensor<4xi64>
// CHECK-DAG:       [[VAR_51_:%.+]] = "onnx.Reshape"([[VAR_39_]], [[VAR_50_]]) <{allowzero = 0 : si64}> : (tensor<1x2x2xf32>, tensor<4xi64>) -> tensor<1x1x2x2xf32>
// CHECK-DAG:       [[VAR_52_:%.+]] = "onnx.NoValue"() : () -> none
// CHECK:           return [[VAR_51_]], [[VAR_3_]] : tensor<1x1x2x2xf32>, tensor<1x1x1x3xf32>
// CHECK:         }

}

// -----

// COM: A fill of ordinary magnitude (-1e4) is already safe and is left as is.
func.func @test_small_fill(%pad: tensor<1x4xi1> {onnx.name = "pad"}, %s: tensor<3x4xf32> {onnx.name = "s"}) -> (tensor<3x4xf32> {onnx.name = "y"}) {
  %min = onnx.Constant dense<-1.000000e+04> : tensor<f32>
  %zero = onnx.Constant dense<0.000000e+00> : tensor<f32>
  %m = "onnx.Where"(%pad, %min, %zero) : (tensor<1x4xi1>, tensor<f32>, tensor<f32>) -> tensor<1x4xf32>
  %a = "onnx.Add"(%s, %m) : (tensor<3x4xf32>, tensor<1x4xf32>) -> tensor<3x4xf32>
  %y = "onnx.Softmax"(%a) {axis = -1 : si64} : (tensor<3x4xf32>) -> tensor<3x4xf32>
  return %y : tensor<3x4xf32>

// CHECK-LABEL:  func.func @test_small_fill
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<1x4xi1> {onnx.name = "pad"}, [[PARAM_1_:%.+]]: tensor<3x4xf32> {onnx.name = "s"}) -> (tensor<3x4xf32> {onnx.name = "y"}) {
// CHECK-DAG:       [[VAR_0_:%.+]] = onnx.Constant dense<-1.000000e+04> : tensor<f32>
// CHECK-DAG:       [[VAR_1_:%.+]] = onnx.Constant dense<0.000000e+00> : tensor<f32>
// CHECK:           [[VAR_2_:%.+]] = "onnx.Where"([[PARAM_0_]], [[VAR_0_]], [[VAR_1_]]) : (tensor<1x4xi1>, tensor<f32>, tensor<f32>) -> tensor<1x4xf32>
// CHECK:           [[VAR_3_:%.+]] = "onnx.Add"([[PARAM_1_]], [[VAR_2_]]) : (tensor<3x4xf32>, tensor<1x4xf32>) -> tensor<3x4xf32>
// CHECK:           [[VAR_4_:%.+]] = "onnx.Softmax"([[VAR_3_]]) <{axis = -1 : si64}> : (tensor<3x4xf32>) -> tensor<3x4xf32>
// CHECK:           return [[VAR_4_]] : tensor<3x4xf32>
// CHECK:         }

}

