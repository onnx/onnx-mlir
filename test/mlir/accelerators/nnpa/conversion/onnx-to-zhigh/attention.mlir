// RUN: onnx-mlir-opt --march=z16 --maccel=NNPA --shape-inference --convert-onnx-to-zhigh %s -split-input-file | FileCheck %s

// Ground on z17: CPU reference vs NNPA.
// GROUND-ALL: --compile-args=--march=z17 --additional-test-compile-args=--maccel=NNPA

// -----

// K is transposed explicitly on z16. Non-broadcasting mask: mask dim 1 is the
// same as Q dim 1, so the mask collapses to [B * H, SQ, S].
// GROUND-THIS: --shape-info=0:2x16x8x128,1:2x16x8x128,2:2x16x8x128,3:2x16x8x8
func.func @test_attention_non_broadcasting_mask(%q: tensor<?x16x?x128xf32> {onnx.dim_params = "0:B,2:SQ"}, %k: tensor<?x16x?x128xf32> {onnx.dim_params = "0:B,2:S"}, %v: tensor<?x16x?x128xf32> {onnx.dim_params = "0:B,2:S"}, %mask: tensor<?x16x?x?xf32> {onnx.dim_params = "0:B,2:SQ,3:S"}) -> tensor<?x16x?x128xf32> {
  %none = "onnx.NoValue"() {value} : () -> none
  %y, %pk, %pv, %qk = "onnx.Attention"(%q, %k, %v, %mask, %none, %none, %none) <{is_causal = 0 : si64, qk_matmul_output_mode = 0 : si64, scale = 1.000000e+00 : f32, softcap = 0.000000e+00 : f32}> {onnx_node_name = "onnx.Attention_0"} : (tensor<?x16x?x128xf32>, tensor<?x16x?x128xf32>, tensor<?x16x?x128xf32>, tensor<?x16x?x?xf32>, none, none, none) -> (tensor<?x16x?x128xf32>, none, none, none)
  return %y : tensor<?x16x?x128xf32>

  // CHECK-LABEL: func.func @test_attention_non_broadcasting_mask
  // CHECK-NOT: "onnx.Attention"
  // CHECK-NOT: "onnx.Mul"
  // CHECK: "onnx.Transpose"(%arg1) <{perm = [0, 1, 3, 2]}>
  // CHECK: [[MASK_3D:%.+]] = "onnx.Reshape"(%arg3, %{{.*}}) <{allowzero = 0 : si64}> : (tensor<?x16x?x?xf32>, tensor<3xi64>) -> tensor<?x?x?xf32>
  // CHECK: [[MASK_STICK:%.+]] = "zhigh.Stick"([[MASK_3D]]) <{layout = "3DS"}>
  // CHECK: "zhigh.SDPA3D"(%{{.*}}, %{{.*}}, [[MASK_STICK]], %{{.*}}) <{transposeKT = 0 : si64}>
  // CHECK: "zhigh.Unstick"
  // CHECK: "onnx.Reshape"
  // CHECK: return
}

// -----

// Broadcasting mask: mask dim 1 is 1 while Q dim 1 is 16. The mask is not
// expanded, so it collapses to [B, SQ, S].
// GROUND-THIS: --shape-info=0:2x16x8x128,1:2x16x8x128,2:2x16x8x128,3:2x1x8x8
func.func @test_attention_broadcasting_mask(%q: tensor<?x16x?x128xf32> {onnx.dim_params = "0:B,2:SQ"}, %k: tensor<?x16x?x128xf32> {onnx.dim_params = "0:B,2:S"}, %v: tensor<?x16x?x128xf32> {onnx.dim_params = "0:B,2:S"}, %mask: tensor<?x1x?x?xf32> {onnx.dim_params = "0:B,2:SQ,3:S"}) -> tensor<?x16x?x128xf32> {
  %none = "onnx.NoValue"() {value} : () -> none
  %y, %pk, %pv, %qk = "onnx.Attention"(%q, %k, %v, %mask, %none, %none, %none) <{is_causal = 0 : si64, qk_matmul_output_mode = 0 : si64, scale = 1.000000e+00 : f32, softcap = 0.000000e+00 : f32}> {onnx_node_name = "onnx.Attention_0"} : (tensor<?x16x?x128xf32>, tensor<?x16x?x128xf32>, tensor<?x16x?x128xf32>, tensor<?x1x?x?xf32>, none, none, none) -> (tensor<?x16x?x128xf32>, none, none, none)
  return %y : tensor<?x16x?x128xf32>

  // CHECK-LABEL: func.func @test_attention_broadcasting_mask
  // CHECK-NOT: "onnx.Attention"
  // CHECK-NOT: "onnx.Expand"
  // CHECK-NOT: "onnx.Tile"
  // CHECK: "onnx.Transpose"(%arg1) <{perm = [0, 1, 3, 2]}>
  // CHECK: [[MASK_3D:%.+]] = "onnx.Reshape"(%arg3, %{{.*}}) <{allowzero = 0 : si64}> : (tensor<?x1x?x?xf32>, tensor<3xi64>) -> tensor<?x?x?xf32>
  // CHECK: [[MASK_STICK:%.+]] = "zhigh.Stick"([[MASK_3D]]) <{layout = "3DS"}>
  // CHECK: "zhigh.SDPA3D"(%{{.*}}, %{{.*}}, [[MASK_STICK]], %{{.*}}) <{transposeKT = 0 : si64}>
  // CHECK: "zhigh.Unstick"
  // CHECK: "onnx.Reshape"
  // CHECK: return
}

// -----

// Static shapes with a non-broadcasting mask: the mask is [B * H, SQ, S].
func.func @test_attention_static_non_broadcasting_mask(%q: tensor<2x16x8x64xf32>, %k: tensor<2x16x32x64xf32>, %v: tensor<2x16x32x64xf32>, %mask: tensor<2x16x8x32xf32>) -> tensor<2x16x8x64xf32> {
  %none = "onnx.NoValue"() {value} : () -> none
  %y, %pk, %pv, %qk = "onnx.Attention"(%q, %k, %v, %mask, %none, %none, %none) <{is_causal = 0 : si64, qk_matmul_output_mode = 0 : si64, scale = 1.000000e+00 : f32, softcap = 0.000000e+00 : f32}> {onnx_node_name = "onnx.Attention_0"} : (tensor<2x16x8x64xf32>, tensor<2x16x32x64xf32>, tensor<2x16x32x64xf32>, tensor<2x16x8x32xf32>, none, none, none) -> (tensor<2x16x8x64xf32>, none, none, none)
  return %y : tensor<2x16x8x64xf32>

  // CHECK-LABEL: func.func @test_attention_static_non_broadcasting_mask
  // CHECK-NOT: "onnx.Attention"
  // CHECK: "onnx.Transpose"(%arg1) <{perm = [0, 1, 3, 2]}>
  // CHECK: "zhigh.SDPA3D"(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) <{transposeKT = 0 : si64}> : (tensor<32x8x64xf16, #zhigh.layout<{dataLayout = "3DS"}>>, tensor<32x64x32xf16, #zhigh.layout<{dataLayout = "3DS"}>>, tensor<32x8x32xf16, #zhigh.layout<{dataLayout = "3DS"}>>, tensor<32x32x64xf16, #zhigh.layout<{dataLayout = "3DS"}>>) -> tensor<32x8x64xf16, #zhigh.layout<{dataLayout = "3DS"}>>
  // CHECK: "zhigh.Unstick"
  // CHECK: return
}

// -----

// Static shapes with a broadcasting mask: the mask is [B, SQ, S].
func.func @test_attention_static_broadcasting_mask(%q: tensor<2x16x8x64xf32>, %k: tensor<2x16x32x64xf32>, %v: tensor<2x16x32x64xf32>, %mask: tensor<2x1x8x32xf32>) -> tensor<2x16x8x64xf32> {
  %none = "onnx.NoValue"() {value} : () -> none
  %y, %pk, %pv, %qk = "onnx.Attention"(%q, %k, %v, %mask, %none, %none, %none) <{is_causal = 0 : si64, qk_matmul_output_mode = 0 : si64, scale = 1.000000e+00 : f32, softcap = 0.000000e+00 : f32}> {onnx_node_name = "onnx.Attention_0"} : (tensor<2x16x8x64xf32>, tensor<2x16x32x64xf32>, tensor<2x16x32x64xf32>, tensor<2x1x8x32xf32>, none, none, none) -> (tensor<2x16x8x64xf32>, none, none, none)
  return %y : tensor<2x16x8x64xf32>

  // CHECK-LABEL: func.func @test_attention_static_broadcasting_mask
  // CHECK-NOT: "onnx.Attention"
  // CHECK: "onnx.Transpose"(%arg1) <{perm = [0, 1, 3, 2]}>
  // CHECK: "zhigh.SDPA3D"(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) <{transposeKT = 0 : si64}> : (tensor<32x8x64xf16, #zhigh.layout<{dataLayout = "3DS"}>>, tensor<32x64x32xf16, #zhigh.layout<{dataLayout = "3DS"}>>, tensor<2x8x32xf16, #zhigh.layout<{dataLayout = "3DS"}>>, tensor<32x32x64xf16, #zhigh.layout<{dataLayout = "3DS"}>>) -> tensor<32x8x64xf16, #zhigh.layout<{dataLayout = "3DS"}>>
  // CHECK: "zhigh.Unstick"
  // CHECK: return
}

// -----

// Static shapes with a mask shared by all batches and heads: the mask is
// [1, SQ, S].
func.func @test_attention_static_batch_broadcasting_mask(%q: tensor<2x16x8x64xf32>, %k: tensor<2x16x32x64xf32>, %v: tensor<2x16x32x64xf32>, %mask: tensor<1x1x8x32xf32>) -> tensor<2x16x8x64xf32> {
  %none = "onnx.NoValue"() {value} : () -> none
  %y, %pk, %pv, %qk = "onnx.Attention"(%q, %k, %v, %mask, %none, %none, %none) <{is_causal = 0 : si64, qk_matmul_output_mode = 0 : si64, scale = 1.000000e+00 : f32, softcap = 0.000000e+00 : f32}> {onnx_node_name = "onnx.Attention_0"} : (tensor<2x16x8x64xf32>, tensor<2x16x32x64xf32>, tensor<2x16x32x64xf32>, tensor<1x1x8x32xf32>, none, none, none) -> (tensor<2x16x8x64xf32>, none, none, none)
  return %y : tensor<2x16x8x64xf32>

  // CHECK-LABEL: func.func @test_attention_static_batch_broadcasting_mask
  // CHECK-NOT: "onnx.Attention"
  // CHECK: "onnx.Transpose"(%arg1) <{perm = [0, 1, 3, 2]}>
  // CHECK: "zhigh.SDPA3D"(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) <{transposeKT = 0 : si64}> : (tensor<32x8x64xf16, #zhigh.layout<{dataLayout = "3DS"}>>, tensor<32x64x32xf16, #zhigh.layout<{dataLayout = "3DS"}>>, tensor<1x8x32xf16, #zhigh.layout<{dataLayout = "3DS"}>>, tensor<32x32x64xf16, #zhigh.layout<{dataLayout = "3DS"}>>) -> tensor<32x8x64xf16, #zhigh.layout<{dataLayout = "3DS"}>>
  // CHECK: "zhigh.Unstick"
  // CHECK: return
}

// -----

// scale is not 1.0, so Q is multiplied by it before being stickified. The
// output shape is computed from the original Q.
func.func @test_attention_scale(%q: tensor<2x16x8x64xf32>, %k: tensor<2x16x32x64xf32>, %v: tensor<2x16x32x64xf32>, %mask: tensor<2x1x8x32xf32>) -> tensor<2x16x8x64xf32> {
  %none = "onnx.NoValue"() {value} : () -> none
  %y, %pk, %pv, %qk = "onnx.Attention"(%q, %k, %v, %mask, %none, %none, %none) <{is_causal = 0 : si64, qk_matmul_output_mode = 0 : si64, scale = 5.000000e-01 : f32, softcap = 0.000000e+00 : f32}> {onnx_node_name = "onnx.Attention_0"} : (tensor<2x16x8x64xf32>, tensor<2x16x32x64xf32>, tensor<2x16x32x64xf32>, tensor<2x1x8x32xf32>, none, none, none) -> (tensor<2x16x8x64xf32>, none, none, none)
  return %y : tensor<2x16x8x64xf32>

  // CHECK-LABEL: func.func @test_attention_scale
  // CHECK-NOT: "onnx.Attention"
  // CHECK: [[SCALE:%.+]] = onnx.Constant dense<5.000000e-01> : tensor<1xf32>
  // CHECK: [[SCALED_Q:%.+]] = "onnx.Mul"(%arg0, [[SCALE]]) : (tensor<2x16x8x64xf32>, tensor<1xf32>) -> tensor<2x16x8x64xf32>
  // CHECK: [[Q_3D:%.+]] = "onnx.Reshape"([[SCALED_Q]], %{{.*}}) <{allowzero = 0 : si64}> : (tensor<2x16x8x64xf32>, tensor<3xi64>) -> tensor<32x8x64xf32>
  // CHECK: [[Q_STICK:%.+]] = "zhigh.Stick"([[Q_3D]]) <{layout = "3DS"}>
  // CHECK: "zhigh.SDPA3D"([[Q_STICK]], %{{.*}}, %{{.*}}, %{{.*}}) <{transposeKT = 0 : si64}>
  // CHECK: "zhigh.Unstick"
  // CHECK: "onnx.Dim"(%arg0) <{axis = 0 : si64}>
  // CHECK: "onnx.Dim"(%arg0) <{axis = 1 : si64}>
  // CHECK: "onnx.Dim"(%arg0) <{axis = 2 : si64}>
  // CHECK: return
}

// -----

// scale is absent, so Q is multiplied by 1 / sqrt(64).
func.func @test_attention_default_scale(%q: tensor<2x16x8x64xf32>, %k: tensor<2x16x32x64xf32>, %v: tensor<2x16x32x64xf32>, %mask: tensor<2x1x8x32xf32>) -> tensor<2x16x8x64xf32> {
  %none = "onnx.NoValue"() {value} : () -> none
  %y, %pk, %pv, %qk = "onnx.Attention"(%q, %k, %v, %mask, %none, %none, %none) <{is_causal = 0 : si64, qk_matmul_output_mode = 0 : si64, softcap = 0.000000e+00 : f32}> {onnx_node_name = "onnx.Attention_0"} : (tensor<2x16x8x64xf32>, tensor<2x16x32x64xf32>, tensor<2x16x32x64xf32>, tensor<2x1x8x32xf32>, none, none, none) -> (tensor<2x16x8x64xf32>, none, none, none)
  return %y : tensor<2x16x8x64xf32>

  // CHECK-LABEL: func.func @test_attention_default_scale
  // CHECK-NOT: "onnx.Attention"
  // CHECK: [[SCALE:%.+]] = onnx.Constant dense<1.250000e-01> : tensor<1xf32>
  // CHECK: "onnx.Mul"(%arg0, [[SCALE]])
  // CHECK: "zhigh.SDPA3D"
  // CHECK: return
}

// -----

// The head size of V differs from that of Q and K.
func.func @test_attention_v_head_size(%q: tensor<2x16x8x64xf32>, %k: tensor<2x16x32x64xf32>, %v: tensor<2x16x32x32xf32>, %mask: tensor<2x1x8x32xf32>) -> tensor<2x16x8x32xf32> {
  %none = "onnx.NoValue"() {value} : () -> none
  %y, %pk, %pv, %qk = "onnx.Attention"(%q, %k, %v, %mask, %none, %none, %none) <{is_causal = 0 : si64, qk_matmul_output_mode = 0 : si64, scale = 1.000000e+00 : f32, softcap = 0.000000e+00 : f32}> {onnx_node_name = "onnx.Attention_0"} : (tensor<2x16x8x64xf32>, tensor<2x16x32x64xf32>, tensor<2x16x32x32xf32>, tensor<2x1x8x32xf32>, none, none, none) -> (tensor<2x16x8x32xf32>, none, none, none)
  return %y : tensor<2x16x8x32xf32>

  // CHECK-LABEL: func.func @test_attention_v_head_size
  // CHECK-NOT: "onnx.Attention"
  // CHECK: "zhigh.SDPA3D"(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) <{transposeKT = 0 : si64}> : (tensor<32x8x64xf16, #zhigh.layout<{dataLayout = "3DS"}>>, tensor<32x64x32xf16, #zhigh.layout<{dataLayout = "3DS"}>>, tensor<2x8x32xf16, #zhigh.layout<{dataLayout = "3DS"}>>, tensor<32x32x32xf16, #zhigh.layout<{dataLayout = "3DS"}>>) -> tensor<32x8x32xf16, #zhigh.layout<{dataLayout = "3DS"}>>
  // CHECK: "zhigh.Unstick"
  // CHECK: "onnx.Reshape"(%{{.*}}, %{{.*}}) <{allowzero = 0 : si64}> : (tensor<32x8x32xf32>, tensor<4xi64>) -> tensor<2x16x8x32xf32>
  // CHECK: return
}

// -----

// is_causal is 1, so the op is not lowered.
func.func @test_attention_not_lowered_causal(%q: tensor<?x16x?x128xf32> {onnx.dim_params = "0:B,2:SQ"}, %k: tensor<?x16x?x128xf32> {onnx.dim_params = "0:B,2:S"}, %v: tensor<?x16x?x128xf32> {onnx.dim_params = "0:B,2:S"}, %mask: tensor<?x1x?x?xf32> {onnx.dim_params = "0:B,2:SQ,3:S"}) -> tensor<?x16x?x128xf32> {
  %none = "onnx.NoValue"() {value} : () -> none
  %y, %pk, %pv, %qk = "onnx.Attention"(%q, %k, %v, %mask, %none, %none, %none) <{is_causal = 1 : si64, qk_matmul_output_mode = 0 : si64, scale = 1.000000e+00 : f32, softcap = 0.000000e+00 : f32}> {onnx_node_name = "onnx.Attention_0"} : (tensor<?x16x?x128xf32>, tensor<?x16x?x128xf32>, tensor<?x16x?x128xf32>, tensor<?x1x?x?xf32>, none, none, none) -> (tensor<?x16x?x128xf32>, none, none, none)
  return %y : tensor<?x16x?x128xf32>

  // CHECK-LABEL: func.func @test_attention_not_lowered_causal
  // CHECK-NOT: zhigh.SDPA3D
  // CHECK: "onnx.Attention"
}

// -----

// There is no mask, so the op is not lowered.
// GROUND-THIS: --shape-info=0:2x16x8x128,1:2x16x8x128,2:2x16x8x128
func.func @test_attention_not_lowered_no_mask(%q: tensor<?x16x?x128xf32> {onnx.dim_params = "0:B,2:SQ"}, %k: tensor<?x16x?x128xf32> {onnx.dim_params = "0:B,2:S"}, %v: tensor<?x16x?x128xf32> {onnx.dim_params = "0:B,2:S"}) -> tensor<?x16x?x128xf32> {
  %none = "onnx.NoValue"() {value} : () -> none
  %y, %pk, %pv, %qk = "onnx.Attention"(%q, %k, %v, %none, %none, %none, %none) <{is_causal = 0 : si64, qk_matmul_output_mode = 0 : si64, scale = 1.000000e+00 : f32, softcap = 0.000000e+00 : f32}> {onnx_node_name = "onnx.Attention_0"} : (tensor<?x16x?x128xf32>, tensor<?x16x?x128xf32>, tensor<?x16x?x128xf32>, none, none, none, none) -> (tensor<?x16x?x128xf32>, none, none, none)
  return %y : tensor<?x16x?x128xf32>

  // CHECK-LABEL: func.func @test_attention_not_lowered_no_mask
  // CHECK-NOT: zhigh.SDPA3D
  // CHECK: "onnx.Attention"
}

// -----

// scale is absent and the head size is dynamic, so the scale is unknown and
// the op is not lowered.
func.func @test_attention_not_lowered_dynamic_head_size(%q: tensor<2x16x8x?xf32> {onnx.dim_params = "3:D"}, %k: tensor<2x16x32x?xf32> {onnx.dim_params = "3:D"}, %v: tensor<2x16x32x64xf32>, %mask: tensor<2x1x8x32xf32>) -> tensor<2x16x8x64xf32> {
  %none = "onnx.NoValue"() {value} : () -> none
  %y, %pk, %pv, %qk = "onnx.Attention"(%q, %k, %v, %mask, %none, %none, %none) <{is_causal = 0 : si64, qk_matmul_output_mode = 0 : si64, softcap = 0.000000e+00 : f32}> {onnx_node_name = "onnx.Attention_0"} : (tensor<2x16x8x?xf32>, tensor<2x16x32x?xf32>, tensor<2x16x32x64xf32>, tensor<2x1x8x32xf32>, none, none, none) -> (tensor<2x16x8x64xf32>, none, none, none)
  return %y : tensor<2x16x8x64xf32>

  // CHECK-LABEL: func.func @test_attention_not_lowered_dynamic_head_size
  // CHECK-NOT: zhigh.SDPA3D
  // CHECK: "onnx.Attention"
}

// -----

// The mask is shared by batches but not by heads, which is not supported, so
// the op is not lowered.
func.func @test_attention_not_lowered_mask_heads_only(%q: tensor<2x16x8x64xf32>, %k: tensor<2x16x32x64xf32>, %v: tensor<2x16x32x64xf32>, %mask: tensor<1x16x8x32xf32>) -> tensor<2x16x8x64xf32> {
  %none = "onnx.NoValue"() {value} : () -> none
  %y, %pk, %pv, %qk = "onnx.Attention"(%q, %k, %v, %mask, %none, %none, %none) <{is_causal = 0 : si64, qk_matmul_output_mode = 0 : si64, scale = 1.000000e+00 : f32, softcap = 0.000000e+00 : f32}> {onnx_node_name = "onnx.Attention_0"} : (tensor<2x16x8x64xf32>, tensor<2x16x32x64xf32>, tensor<2x16x32x64xf32>, tensor<1x16x8x32xf32>, none, none, none) -> (tensor<2x16x8x64xf32>, none, none, none)
  return %y : tensor<2x16x8x64xf32>

  // CHECK-LABEL: func.func @test_attention_not_lowered_mask_heads_only
  // CHECK-NOT: zhigh.SDPA3D
  // CHECK: "onnx.Attention"
}

// -----

// B * H = 65536 exceeds the maximum dimension index size, so the op is not
// lowered.
func.func @test_attention_not_lowered_large_batch(%q: tensor<512x128x8x64xf32>, %k: tensor<512x128x32x64xf32>, %v: tensor<512x128x32x64xf32>, %mask: tensor<512x1x8x32xf32>) -> tensor<512x128x8x64xf32> {
  %none = "onnx.NoValue"() {value} : () -> none
  %y, %pk, %pv, %qk = "onnx.Attention"(%q, %k, %v, %mask, %none, %none, %none) <{is_causal = 0 : si64, qk_matmul_output_mode = 0 : si64, scale = 1.000000e+00 : f32, softcap = 0.000000e+00 : f32}> {onnx_node_name = "onnx.Attention_0"} : (tensor<512x128x8x64xf32>, tensor<512x128x32x64xf32>, tensor<512x128x32x64xf32>, tensor<512x1x8x32xf32>, none, none, none) -> (tensor<512x128x8x64xf32>, none, none, none)
  return %y : tensor<512x128x8x64xf32>

  // CHECK-LABEL: func.func @test_attention_not_lowered_large_batch
  // CHECK-NOT: zhigh.SDPA3D
  // CHECK: "onnx.Attention"
}

// -----

// The 3D shapes of the collapsing reshapes are built from onnx.Dim and
// constants, not from onnx.Shape, so that the collapsed values keep a single
// use and their dims can be related by DimAnalysis.
// GROUND-THIS: --shape-info=0:2x12x16x32,1:2x12x16x32,2:2x12x16x32,3:2x1x16x16
func.func @test_attention_collapse_shape_from_dims(%q: tensor<?x12x?x32xf32> {onnx.dim_params = "0:B,2:S"}, %k: tensor<?x12x?x32xf32> {onnx.dim_params = "0:B,2:S"}, %v: tensor<?x12x?x32xf32> {onnx.dim_params = "0:B,2:S"}, %mask: tensor<?x1x?x?xf32> {onnx.dim_params = "0:B,2:S,3:S"}) -> tensor<?x12x?x32xf32> {
  %none = "onnx.NoValue"() {value} : () -> none
  %y, %pk, %pv, %qk = "onnx.Attention"(%q, %k, %v, %mask, %none, %none, %none) <{is_causal = 0 : si64, qk_matmul_output_mode = 0 : si64, scale = 1.000000e+00 : f32, softcap = 0.000000e+00 : f32}> {onnx_node_name = "onnx.Attention_0"} : (tensor<?x12x?x32xf32>, tensor<?x12x?x32xf32>, tensor<?x12x?x32xf32>, tensor<?x1x?x?xf32>, none, none, none) -> (tensor<?x12x?x32xf32>, none, none, none)
  return %y : tensor<?x12x?x32xf32>

  // CHECK-LABEL: func.func @test_attention_collapse_shape_from_dims
  // CHECK-NOT: "onnx.Shape"
  // CHECK-DAG: [[MINUS_ONE:%.+]] = onnx.Constant dense<-1> : tensor<1xi64>
  // CHECK-DAG: [[DIM_Q:%.+]] = "onnx.Dim"(%arg0) <{axis = 2 : si64}>
  // CHECK-DAG: [[HEAD_SIZE:%.+]] = onnx.Constant dense<32> : tensor<1xi64>
  // CHECK: [[SHAPE_Q:%.+]] = "onnx.Concat"([[MINUS_ONE]], [[DIM_Q]], [[HEAD_SIZE]]) <{axis = 0 : si64}>
  // CHECK: [[Q_3D:%.+]] = "onnx.Reshape"(%arg0, [[SHAPE_Q]]) <{allowzero = 0 : si64}> : (tensor<?x12x?x32xf32>, tensor<3xi64>) -> tensor<?x?x32xf32>
  // CHECK: "zhigh.Stick"([[Q_3D]]) <{layout = "3DS"}>
  // CHECK-NOT: "onnx.Shape"
  // CHECK: "zhigh.SDPA3D"
  // CHECK-NOT: "onnx.Shape"
  // CHECK: return
}
