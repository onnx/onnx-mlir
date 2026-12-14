// RUN: onnx-mlir-opt -O3 --march=arch15 --maccel=NNPA --shape-inference --convert-onnx-to-krnl --canonicalize %s -split-input-file | FileCheck %s

// Dynamic quantization of a zTensor (zhigh.QuantizedStick with a stickified
// input): the min/max is computed directly on the sticks. The last fewer than
// 8 values are reduced as a full vector, with the lanes past the end masked by
// +inf (min) and -inf (max).

// -----

// Partial last stick (100 = 64 + 36) with a tail of 4 values (36 = 4 * 8 + 4).
func.func @test_dql_minmax_ztensor_tail(%arg0: tensor<1x3x100xf16, #zhigh.layout<{dataLayout = "3DS"}>>) -> tensor<*xf16> {
  %none = "onnx.NoValue"() {value} : () -> none
  %0:3 = "zhigh.QuantizedStick"(%arg0, %none, %none) {layout = "3DS", quantized_type = "dlfloat16", sym_mode = 0 : i64} : (tensor<1x3x100xf16, #zhigh.layout<{dataLayout = "3DS"}>>, none, none) -> (tensor<*xf16>, tensor<f32>, tensor<f32>)
  return %0#0: tensor<*xf16>

// mlir2FileCheck.py
// CHECK-DAG:   [[MAP_0_:#.+]] = affine_map<(d0, d1, d2) -> (d0, d2 floordiv 64, 0, d1 floordiv 32, d1 mod 32, d2 mod 64)>
// CHECK-DAG:   [[MAP_1_:#.+]] = affine_map<(d0) -> (d0 * 64)>
// CHECK-DAG:   [[MAP_2_:#.+]] = affine_map<(d0) -> (d0 floordiv 64)>
// CHECK-DAG:   [[MAP_3_:#.+]] = affine_map<(d0) -> (d0 * -64 + 36)>
// CHECK-DAG:   [[MAP_4_:#.+]] = affine_map<(d0) -> (d0 + 8)>
// CHECK-DAG:   [[MAP_5_:#.+]] = affine_map<(d0) -> (d0 + 16)>
// CHECK-DAG:   [[MAP_6_:#.+]] = affine_map<(d0) -> (d0 + 24)>
// CHECK-DAG:   [[MAP_7_:#.+]] = affine_map<(d0) -> (d0 * -64 + 93)>
// CHECK-DAG:   [[MAP_8_:#.+]] = affine_map<(d0) -> (d0 * -64 + 96)>
// CHECK-LABEL:  func.func @test_dql_minmax_ztensor_tail
// CHECK-SAME:   ([[PARAM_0_:%.+]]: memref<1x3x100xf16, #map>) -> memref<1x3x100xf16, #map> {
// CHECK-DAG:       [[CST_2_dot_550000_:%.+]] = arith.constant 2.550000e+02 : f32
// CHECK-DAG:       [[VAR_cst_0_:%.+]] = arith.constant dense<4.000000e+00> : vector<4xf32>
// CHECK-DAG:       [[VAR_cst_1_:%.+]] = arith.constant dense<0xFF800000> : vector<4xf32>
// CHECK-DAG:       [[VAR_cst_2_:%.+]] = arith.constant dense<0x7F800000> : vector<4xf32>
// CHECK-DAG:       [[VAR_cst_3_:%.+]] = arith.constant dense<0xFF800000> : vector<8xf32>
// CHECK-DAG:       [[VAR_cst_4_:%.+]] = arith.constant dense<0x7F800000> : vector<8xf32>
// CHECK-DAG:       [[CST_1_dot_000000_:%.+]] = arith.constant 1.000000e+00 : f32
// CHECK-DAG:       [[CST_0_dot_000000_:%.+]] = arith.constant 0.000000e+00 : f32
// CHECK-DAG:       [[CST_minus_1_dot_280000_:%.+]] = arith.constant -1.280000e+02 : f32
// CHECK-DAG:       [[CST_1_dot_270000_:%.+]] = arith.constant 1.270000e+02 : f32
// CHECK-DAG:       [[CST_12_:%.+]] = arith.constant 12 : index
// CHECK-DAG:       [[CST_4_:%.+]] = arith.constant 4 : index
// CHECK-DAG:       [[CST_32_:%.+]] = arith.constant 32 : index
// CHECK-DAG:       [[VAR_cst_9_:%.+]] = arith.constant dense<[4.000000e+00, 5.000000e+00, 6.000000e+00, 7.000000e+00]> : vector<4xf32>
// CHECK-DAG:       [[VAR_cst_10_:%.+]] = arith.constant dense<[0.000000e+00, 1.000000e+00, 2.000000e+00, 3.000000e+00]> : vector<4xf32>
// CHECK-DAG:       [[CST_2_:%.+]] = arith.constant 2 : index
// CHECK-DAG:       [[CST_64_:%.+]] = arith.constant 64 : index
// CHECK-DAG:       [[CST_8_:%.+]] = arith.constant 8 : index
// CHECK-DAG:       [[CST_0_:%.+]] = arith.constant 0 : index
// CHECK-DAG:       [[CST_3_:%.+]] = arith.constant 3 : index
// CHECK-DAG:       [[CST_1_:%.+]] = arith.constant 1 : index
// CHECK-DAG:       [[RES_:%.+]] = memref.alloc() alignment = 16 : memref<16xf32>
// CHECK-DAG:       [[RES_1_:%.+]] = memref.alloc() alignment = 16 : memref<16xf32>
// CHECK:           vector.store [[VAR_cst_4_]], [[RES_]]{{.}}[[CST_0_]]{{.}} : memref<16xf32>, vector<8xf32>
// CHECK:           vector.store [[VAR_cst_3_]], [[RES_1_]]{{.}}[[CST_0_]]{{.}} : memref<16xf32>, vector<8xf32>
// CHECK:           vector.store [[VAR_cst_4_]], [[RES_]]{{.}}[[CST_8_]]{{.}} : memref<16xf32>, vector<8xf32>
// CHECK:           vector.store [[VAR_cst_3_]], [[RES_1_]]{{.}}[[CST_8_]]{{.}} : memref<16xf32>, vector<8xf32>
// CHECK:           [[VAR_reinterpret_cast_:%.+]] = memref.reinterpret_cast [[PARAM_0_]] to offset: [0], sizes: [2, 64], strides: [64, 1] : memref<1x3x100xf16, #map> to memref<2x64xf16>
// CHECK:           scf.for [[I_0_:%.+]] = [[CST_0_]] to [[CST_3_]] step [[CST_1_]] {
// CHECK:             scf.for [[I_1_:%.+]] = [[CST_0_]] to [[CST_2_]] step [[CST_1_]] {
// CHECK:               [[VAR_18_:%.+]] = affine.apply [[MAP_1_]]([[I_1_]])
// CHECK:               [[VAR_19_:%.+]] = krnl.get_linear_offset_index [[PARAM_0_]] at {{.}}[[CST_0_]], [[I_0_]], [[VAR_18_]]{{.}} : memref<1x3x100xf16, #map>
// CHECK-DAG:           [[VAR_20_:%.+]] = affine.apply [[MAP_2_]]([[VAR_19_]])
// CHECK-DAG:           [[VAR_21_:%.+]] = affine.apply [[MAP_3_]]([[I_1_]])
// CHECK:               [[VAR_22_:%.+]] = arith.cmpi sge, [[VAR_21_]], [[CST_0_]] : index
// CHECK:               scf.if [[VAR_22_]] {
// CHECK:                 scf.for [[I_2_:%.+]] = [[CST_0_]] to [[CST_64_]] step [[CST_32_]] {
// CHECK:                   [[LOAD_VAR_reinterpret_cast_MEM_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_20_]], [[I_2_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                   [[VAR_output1_:%.+]], [[VAR_output2_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:               [[LOAD_RES_MEM_:%.+]] = vector.load [[RES_]]{{.}}[[CST_0_]]{{.}} : memref<16xf32>, vector<4xf32>
// CHECK-DAG:               [[LOAD_RES_1_MEM_:%.+]] = vector.load [[RES_1_]]{{.}}[[CST_0_]]{{.}} : memref<16xf32>, vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:               [[VAR_26_:%.+]] = arith.minnumf [[LOAD_RES_MEM_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-DAG:               [[VAR_27_:%.+]] = arith.maxnumf [[LOAD_RES_1_MEM_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:               [[VAR_28_:%.+]] = arith.minnumf [[VAR_26_]], [[VAR_output2_]] : vector<4xf32>
// CHECK-DAG:               [[VAR_29_:%.+]] = arith.maxnumf [[VAR_27_]], [[VAR_output2_]] : vector<4xf32>
// CHECK:                   vector.store [[VAR_28_]], [[RES_]]{{.}}[[CST_0_]]{{.}} : memref<16xf32>, vector<4xf32>
// CHECK:                   vector.store [[VAR_29_]], [[RES_1_]]{{.}}[[CST_0_]]{{.}} : memref<16xf32>, vector<4xf32>
// CHECK:                   [[VAR_30_:%.+]] = affine.apply [[MAP_4_]]([[I_2_]])
// CHECK:                   [[LOAD_VAR_reinterpret_cast_MEM_1_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_20_]], [[VAR_30_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                   [[VAR_output1_14_:%.+]], [[VAR_output2_15_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_1_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:               [[LOAD_RES_MEM_1_:%.+]] = vector.load [[RES_]]{{.}}[[CST_4_]]{{.}} : memref<16xf32>, vector<4xf32>
// CHECK-DAG:               [[LOAD_RES_1_MEM_1_:%.+]] = vector.load [[RES_1_]]{{.}}[[CST_4_]]{{.}} : memref<16xf32>, vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:               [[VAR_34_:%.+]] = arith.minnumf [[LOAD_RES_MEM_1_]], [[VAR_output1_14_]] : vector<4xf32>
// CHECK-DAG:               [[VAR_35_:%.+]] = arith.maxnumf [[LOAD_RES_1_MEM_1_]], [[VAR_output1_14_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:               [[VAR_36_:%.+]] = arith.minnumf [[VAR_34_]], [[VAR_output2_15_]] : vector<4xf32>
// CHECK-DAG:               [[VAR_37_:%.+]] = arith.maxnumf [[VAR_35_]], [[VAR_output2_15_]] : vector<4xf32>
// CHECK:                   vector.store [[VAR_36_]], [[RES_]]{{.}}[[CST_4_]]{{.}} : memref<16xf32>, vector<4xf32>
// CHECK:                   vector.store [[VAR_37_]], [[RES_1_]]{{.}}[[CST_4_]]{{.}} : memref<16xf32>, vector<4xf32>
// CHECK:                   [[VAR_38_:%.+]] = affine.apply [[MAP_5_]]([[I_2_]])
// CHECK:                   [[LOAD_VAR_reinterpret_cast_MEM_2_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_20_]], [[VAR_38_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                   [[VAR_output1_16_:%.+]], [[VAR_output2_17_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_2_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:               [[LOAD_RES_MEM_2_:%.+]] = vector.load [[RES_]]{{.}}[[CST_8_]]{{.}} : memref<16xf32>, vector<4xf32>
// CHECK-DAG:               [[LOAD_RES_1_MEM_2_:%.+]] = vector.load [[RES_1_]]{{.}}[[CST_8_]]{{.}} : memref<16xf32>, vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:               [[VAR_42_:%.+]] = arith.minnumf [[LOAD_RES_MEM_2_]], [[VAR_output1_16_]] : vector<4xf32>
// CHECK-DAG:               [[VAR_43_:%.+]] = arith.maxnumf [[LOAD_RES_1_MEM_2_]], [[VAR_output1_16_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:               [[VAR_44_:%.+]] = arith.minnumf [[VAR_42_]], [[VAR_output2_17_]] : vector<4xf32>
// CHECK-DAG:               [[VAR_45_:%.+]] = arith.maxnumf [[VAR_43_]], [[VAR_output2_17_]] : vector<4xf32>
// CHECK:                   vector.store [[VAR_44_]], [[RES_]]{{.}}[[CST_8_]]{{.}} : memref<16xf32>, vector<4xf32>
// CHECK:                   vector.store [[VAR_45_]], [[RES_1_]]{{.}}[[CST_8_]]{{.}} : memref<16xf32>, vector<4xf32>
// CHECK:                   [[VAR_46_:%.+]] = affine.apply [[MAP_6_]]([[I_2_]])
// CHECK:                   [[LOAD_VAR_reinterpret_cast_MEM_3_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_20_]], [[VAR_46_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                   [[VAR_output1_18_:%.+]], [[VAR_output2_19_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_3_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:               [[LOAD_RES_MEM_3_:%.+]] = vector.load [[RES_]]{{.}}[[CST_12_]]{{.}} : memref<16xf32>, vector<4xf32>
// CHECK-DAG:               [[LOAD_RES_1_MEM_3_:%.+]] = vector.load [[RES_1_]]{{.}}[[CST_12_]]{{.}} : memref<16xf32>, vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:               [[VAR_50_:%.+]] = arith.minnumf [[LOAD_RES_MEM_3_]], [[VAR_output1_18_]] : vector<4xf32>
// CHECK-DAG:               [[VAR_51_:%.+]] = arith.maxnumf [[LOAD_RES_1_MEM_3_]], [[VAR_output1_18_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:               [[VAR_52_:%.+]] = arith.minnumf [[VAR_50_]], [[VAR_output2_19_]] : vector<4xf32>
// CHECK-DAG:               [[VAR_53_:%.+]] = arith.maxnumf [[VAR_51_]], [[VAR_output2_19_]] : vector<4xf32>
// CHECK:                   vector.store [[VAR_52_]], [[RES_]]{{.}}[[CST_12_]]{{.}} : memref<16xf32>, vector<4xf32>
// CHECK:                   vector.store [[VAR_53_]], [[RES_1_]]{{.}}[[CST_12_]]{{.}} : memref<16xf32>, vector<4xf32>
// CHECK:                 }
// CHECK:               } else {
// CHECK:                 [[LOAD_VAR_reinterpret_cast_MEM_4_:%.+]] = affine.apply [[MAP_7_]]([[I_1_]])
// CHECK:                 scf.for [[I_3_:%.+]] = [[CST_0_]] to [[LOAD_VAR_reinterpret_cast_MEM_4_]] step [[CST_8_]] {
// CHECK:                   [[LOAD_VAR_reinterpret_cast_MEM_5_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_20_]], [[I_3_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                   [[VAR_output1_14_1_:%.+]], [[VAR_output2_15_1_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_5_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:               [[LOAD_RES_MEM_4_:%.+]] = vector.load [[RES_]]{{.}}[[CST_0_]]{{.}} : memref<16xf32>, vector<4xf32>
// CHECK-DAG:               [[LOAD_RES_1_MEM_4_:%.+]] = vector.load [[RES_1_]]{{.}}[[CST_0_]]{{.}} : memref<16xf32>, vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:               [[LOAD_RES_1_MEM_2_:%.+]] = arith.minnumf [[LOAD_RES_MEM_4_]], [[VAR_output1_14_1_]] : vector<4xf32>
// CHECK-DAG:               [[VAR_42_1_:%.+]] = arith.maxnumf [[LOAD_RES_1_MEM_4_]], [[VAR_output1_14_1_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:               [[VAR_43_1_:%.+]] = arith.minnumf [[LOAD_RES_1_MEM_2_]], [[VAR_output2_15_1_]] : vector<4xf32>
// CHECK-DAG:               [[VAR_44_1_:%.+]] = arith.maxnumf [[VAR_42_1_]], [[VAR_output2_15_1_]] : vector<4xf32>
// CHECK:                   vector.store [[VAR_43_1_]], [[RES_]]{{.}}[[CST_0_]]{{.}} : memref<16xf32>, vector<4xf32>
// CHECK:                   vector.store [[VAR_44_1_]], [[RES_1_]]{{.}}[[CST_0_]]{{.}} : memref<16xf32>, vector<4xf32>
// CHECK:                 }
// CHECK:                 [[LOAD_RES_MEM_5_:%.+]] = affine.apply [[MAP_8_]]([[I_1_]])
// CHECK:                 [[LOAD_VAR_reinterpret_cast_MEM_6_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_20_]], [[LOAD_RES_MEM_5_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                 [[VAR_output1_1_:%.+]], [[VAR_output2_1_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_6_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:             [[VAR_26_1_:%.+]] = arith.cmpf olt, [[VAR_cst_10_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-DAG:             [[VAR_27_1_:%.+]] = arith.cmpf olt, [[VAR_cst_9_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:             [[VAR_28_1_:%.+]] = arith.select [[VAR_26_1_]], [[VAR_output1_1_]], [[VAR_cst_2_]] : vector<4xi1>, vector<4xf32>
// CHECK-DAG:             [[VAR_29_1_:%.+]] = arith.select [[VAR_27_1_]], [[VAR_output2_1_]], [[VAR_cst_2_]] : vector<4xi1>, vector<4xf32>
// CHECK-DAG:             [[VAR_30_1_:%.+]] = arith.select [[VAR_26_1_]], [[VAR_output1_1_]], [[VAR_cst_1_]] : vector<4xi1>, vector<4xf32>
// CHECK-DAG:             [[LOAD_VAR_reinterpret_cast_MEM_1_:%.+]] = arith.select [[VAR_27_1_]], [[VAR_output2_1_]], [[VAR_cst_1_]] : vector<4xi1>, vector<4xf32>
// CHECK-DAG:             [[LOAD_RES_MEM_6_:%.+]] = vector.load [[RES_]]{{.}}[[CST_0_]]{{.}} : memref<16xf32>, vector<4xf32>
// CHECK-DAG:             [[LOAD_RES_1_MEM_5_:%.+]] = vector.load [[RES_1_]]{{.}}[[CST_0_]]{{.}} : memref<16xf32>, vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:             [[VAR_34_1_:%.+]] = arith.minnumf [[LOAD_RES_MEM_6_]], [[VAR_28_1_]] : vector<4xf32>
// CHECK-DAG:             [[VAR_35_1_:%.+]] = arith.maxnumf [[LOAD_RES_1_MEM_5_]], [[VAR_30_1_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:             [[VAR_36_1_:%.+]] = arith.minnumf [[VAR_34_1_]], [[VAR_29_1_]] : vector<4xf32>
// CHECK-DAG:             [[VAR_37_1_:%.+]] = arith.maxnumf [[VAR_35_1_]], [[LOAD_VAR_reinterpret_cast_MEM_1_]] : vector<4xf32>
// CHECK:                 vector.store [[VAR_36_1_]], [[RES_]]{{.}}[[CST_0_]]{{.}} : memref<16xf32>, vector<4xf32>
// CHECK:                 vector.store [[VAR_37_1_]], [[RES_1_]]{{.}}[[CST_0_]]{{.}} : memref<16xf32>, vector<4xf32>
// CHECK:               }
// CHECK:             }
// CHECK:           }
// CHECK-DAG:       [[LOAD_RES_MEM_7_:%.+]] = vector.load [[RES_]]{{.}}[[CST_0_]]{{.}} : memref<16xf32>, vector<8xf32>
// CHECK-DAG:       [[LOAD_RES_1_MEM_6_:%.+]] = vector.load [[RES_1_]]{{.}}[[CST_0_]]{{.}} : memref<16xf32>, vector<8xf32>
// CHECK-DAG:       [[LOAD_RES_MEM_8_:%.+]] = vector.load [[RES_]]{{.}}[[CST_8_]]{{.}} : memref<16xf32>, vector<8xf32>
// CHECK-DAG:       [[LOAD_RES_1_MEM_7_:%.+]] = vector.load [[RES_1_]]{{.}}[[CST_8_]]{{.}} : memref<16xf32>, vector<8xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:       [[VAR_4_:%.+]] = arith.minnumf [[LOAD_RES_MEM_7_]], [[LOAD_RES_MEM_8_]] : vector<8xf32>
// CHECK-DAG:       [[VAR_5_:%.+]] = arith.maxnumf [[LOAD_RES_1_MEM_6_]], [[LOAD_RES_1_MEM_7_]] : vector<8xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:       [[VAR_6_:%.+]] = vector.reduction <minnumf>, [[VAR_4_]] : vector<8xf32> into f32
// CHECK-DAG:       [[VAR_7_:%.+]] = vector.reduction <maxnumf>, [[VAR_5_]] : vector<8xf32> into f32
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:       [[VAR_8_:%.+]] = arith.maxnumf [[VAR_7_]], [[CST_0_dot_000000_]] : f32
// CHECK-DAG:       [[VAR_9_:%.+]] = arith.minnumf [[VAR_6_]], [[CST_0_dot_000000_]] : f32
// CHECK:           [[VAR_10_:%.+]] = arith.subf [[VAR_8_]], [[VAR_9_]] : f32
// CHECK:           [[VAR_11_:%.+]] = arith.divf [[VAR_10_]], [[CST_2_dot_550000_]] : f32
// CHECK:           [[VAR_12_:%.+]] = arith.divf [[VAR_9_]], [[VAR_11_]] : f32
// CHECK:           [[VAR_13_:%.+]] = arith.subf [[CST_minus_1_dot_280000_]], [[VAR_12_]] : f32
// CHECK:           [[VAR_14_:%.+]] = arith.maxnumf [[VAR_13_]], [[CST_minus_1_dot_280000_]] : f32
// CHECK:           [[VAR_15_:%.+]] = arith.minnumf [[VAR_14_]], [[CST_1_dot_270000_]] : f32
// CHECK-DAG:       [[VAR_16_:%.+]] = "krnl.round_even"([[VAR_15_]]) : (f32) -> f32
// CHECK-DAG:       [[VAR_17_:%.+]] = arith.divf [[CST_1_dot_000000_]], [[VAR_11_]] : f32
// CHECK-DAG:       [[RES_2_:%.+]] = memref.alloc() : memref<f32>
// CHECK:           krnl.store [[VAR_17_]], [[RES_2_]][] : memref<f32>
// CHECK:           [[RES_3_:%.+]] = memref.alloc() : memref<f32>
// CHECK:           krnl.store [[VAR_16_]], [[RES_3_]][] : memref<f32>
// CHECK:           return [[PARAM_0_]] : memref<1x3x100xf16, #map>
// CHECK:         }
}

// -----

// Only full sticks.
func.func @test_dql_minmax_ztensor_full(%arg0: tensor<?x3x128xf16, #zhigh.layout<{dataLayout = "3DS"}>>) -> tensor<*xf16> {
  %none = "onnx.NoValue"() {value} : () -> none
  %0:3 = "zhigh.QuantizedStick"(%arg0, %none, %none) {layout = "3DS", quantized_type = "dlfloat16", sym_mode = 0 : i64} : (tensor<?x3x128xf16, #zhigh.layout<{dataLayout = "3DS"}>>, none, none) -> (tensor<*xf16>, tensor<f32>, tensor<f32>)
  return %0#0: tensor<*xf16>

// mlir2FileCheck.py
// CHECK-DAG:   [[MAP_0_:#.+]] = affine_map<(d0, d1, d2) -> (d0, d2 floordiv 64, 0, d1 floordiv 32, d1 mod 32, d2 mod 64)>
// CHECK-DAG:   [[MAP_1_:#.+]] = affine_map<(d0) -> (d0 * 64)>
// CHECK-DAG:   [[MAP_2_:#.+]] = affine_map<(d0) -> (d0 floordiv 64)>
// CHECK-DAG:   [[MAP_3_:#.+]] = affine_map<(d0) -> (d0 + 8)>
// CHECK-DAG:   [[MAP_4_:#.+]] = affine_map<(d0) -> (d0 + 16)>
// CHECK-DAG:   [[MAP_5_:#.+]] = affine_map<(d0) -> (d0 + 24)>
// CHECK-LABEL:  func.func @test_dql_minmax_ztensor_full
// CHECK-SAME:   ([[PARAM_0_:%.+]]: memref<?x3x128xf16, #map>) -> memref<?x3x128xf16, #map> {
// CHECK-DAG:       [[CST_2_dot_550000_:%.+]] = arith.constant 2.550000e+02 : f32
// CHECK-DAG:       [[VAR_cst_0_:%.+]] = arith.constant dense<0xFF800000> : vector<8xf32>
// CHECK-DAG:       [[VAR_cst_1_:%.+]] = arith.constant dense<0x7F800000> : vector<8xf32>
// CHECK-DAG:       [[CST_1_dot_000000_:%.+]] = arith.constant 1.000000e+00 : f32
// CHECK-DAG:       [[CST_0_dot_000000_:%.+]] = arith.constant 0.000000e+00 : f32
// CHECK-DAG:       [[CST_minus_1_dot_280000_:%.+]] = arith.constant -1.280000e+02 : f32
// CHECK-DAG:       [[CST_1_dot_270000_:%.+]] = arith.constant 1.270000e+02 : f32
// CHECK-DAG:       [[CST_12_:%.+]] = arith.constant 12 : index
// CHECK-DAG:       [[CST_4_:%.+]] = arith.constant 4 : index
// CHECK-DAG:       [[CST_32_:%.+]] = arith.constant 32 : index
// CHECK-DAG:       [[CST_1_:%.+]] = arith.constant 1 : index
// CHECK-DAG:       [[CST_2_:%.+]] = arith.constant 2 : index
// CHECK-DAG:       [[CST_64_:%.+]] = arith.constant 64 : index
// CHECK-DAG:       [[CST_8_:%.+]] = arith.constant 8 : index
// CHECK-DAG:       [[CST_3_:%.+]] = arith.constant 3 : index
// CHECK-DAG:       [[CST_0_:%.+]] = arith.constant 0 : index
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:       [[VAR_dim_:%.+]] = memref.dim [[PARAM_0_]], [[CST_0_]] : memref<?x3x128xf16, #map>
// CHECK-DAG:       [[RES_:%.+]] = memref.alloc() alignment = 16 : memref<16xf32>
// CHECK-DAG:       [[RES_1_:%.+]] = memref.alloc() alignment = 16 : memref<16xf32>
// CHECK:           vector.store [[VAR_cst_1_]], [[RES_]]{{.}}[[CST_0_]]{{.}} : memref<16xf32>, vector<8xf32>
// CHECK:           vector.store [[VAR_cst_0_]], [[RES_1_]]{{.}}[[CST_0_]]{{.}} : memref<16xf32>, vector<8xf32>
// CHECK:           vector.store [[VAR_cst_1_]], [[RES_]]{{.}}[[CST_8_]]{{.}} : memref<16xf32>, vector<8xf32>
// CHECK:           vector.store [[VAR_cst_0_]], [[RES_1_]]{{.}}[[CST_8_]]{{.}} : memref<16xf32>, vector<8xf32>
// CHECK:           [[VAR_reinterpret_cast_:%.+]] = memref.reinterpret_cast [[PARAM_0_]] to offset: [0], sizes: [2, 64], strides: [64, 1] : memref<?x3x128xf16, #map> to memref<2x64xf16>
// CHECK:           scf.for [[I_0_:%.+]] = [[CST_0_]] to [[VAR_dim_]] step [[CST_1_]] {
// CHECK:             scf.for [[I_1_:%.+]] = [[CST_0_]] to [[CST_3_]] step [[CST_1_]] {
// CHECK:               scf.for [[I_2_:%.+]] = [[CST_0_]] to [[CST_2_]] step [[CST_1_]] {
// CHECK:                 [[VAR_18_:%.+]] = affine.apply [[MAP_1_]]([[I_2_]])
// CHECK:                 [[VAR_19_:%.+]] = krnl.get_linear_offset_index [[PARAM_0_]] at {{.}}[[I_0_]], [[I_1_]], [[VAR_18_]]{{.}} : memref<?x3x128xf16, #map>
// CHECK:                 [[VAR_20_:%.+]] = affine.apply [[MAP_2_]]([[VAR_19_]])
// CHECK:                 scf.for [[I_3_:%.+]] = [[CST_0_]] to [[CST_64_]] step [[CST_32_]] {
// CHECK:                   [[LOAD_VAR_reinterpret_cast_MEM_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_20_]], [[I_3_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                   [[VAR_output1_:%.+]], [[VAR_output2_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:               [[LOAD_RES_MEM_:%.+]] = vector.load [[RES_]]{{.}}[[CST_0_]]{{.}} : memref<16xf32>, vector<4xf32>
// CHECK-DAG:               [[LOAD_RES_1_MEM_:%.+]] = vector.load [[RES_1_]]{{.}}[[CST_0_]]{{.}} : memref<16xf32>, vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:               [[VAR_24_:%.+]] = arith.minnumf [[LOAD_RES_MEM_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-DAG:               [[VAR_25_:%.+]] = arith.maxnumf [[LOAD_RES_1_MEM_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:               [[VAR_26_:%.+]] = arith.minnumf [[VAR_24_]], [[VAR_output2_]] : vector<4xf32>
// CHECK-DAG:               [[VAR_27_:%.+]] = arith.maxnumf [[VAR_25_]], [[VAR_output2_]] : vector<4xf32>
// CHECK:                   vector.store [[VAR_26_]], [[RES_]]{{.}}[[CST_0_]]{{.}} : memref<16xf32>, vector<4xf32>
// CHECK:                   vector.store [[VAR_27_]], [[RES_1_]]{{.}}[[CST_0_]]{{.}} : memref<16xf32>, vector<4xf32>
// CHECK:                   [[VAR_28_:%.+]] = affine.apply [[MAP_3_]]([[I_3_]])
// CHECK:                   [[LOAD_VAR_reinterpret_cast_MEM_1_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_20_]], [[VAR_28_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                   [[VAR_output1_9_:%.+]], [[VAR_output2_10_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_1_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:               [[LOAD_RES_MEM_1_:%.+]] = vector.load [[RES_]]{{.}}[[CST_4_]]{{.}} : memref<16xf32>, vector<4xf32>
// CHECK-DAG:               [[LOAD_RES_1_MEM_1_:%.+]] = vector.load [[RES_1_]]{{.}}[[CST_4_]]{{.}} : memref<16xf32>, vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:               [[VAR_32_:%.+]] = arith.minnumf [[LOAD_RES_MEM_1_]], [[VAR_output1_9_]] : vector<4xf32>
// CHECK-DAG:               [[VAR_33_:%.+]] = arith.maxnumf [[LOAD_RES_1_MEM_1_]], [[VAR_output1_9_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:               [[VAR_34_:%.+]] = arith.minnumf [[VAR_32_]], [[VAR_output2_10_]] : vector<4xf32>
// CHECK-DAG:               [[VAR_35_:%.+]] = arith.maxnumf [[VAR_33_]], [[VAR_output2_10_]] : vector<4xf32>
// CHECK:                   vector.store [[VAR_34_]], [[RES_]]{{.}}[[CST_4_]]{{.}} : memref<16xf32>, vector<4xf32>
// CHECK:                   vector.store [[VAR_35_]], [[RES_1_]]{{.}}[[CST_4_]]{{.}} : memref<16xf32>, vector<4xf32>
// CHECK:                   [[VAR_36_:%.+]] = affine.apply [[MAP_4_]]([[I_3_]])
// CHECK:                   [[LOAD_VAR_reinterpret_cast_MEM_2_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_20_]], [[VAR_36_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                   [[VAR_output1_11_:%.+]], [[VAR_output2_12_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_2_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:               [[LOAD_RES_MEM_2_:%.+]] = vector.load [[RES_]]{{.}}[[CST_8_]]{{.}} : memref<16xf32>, vector<4xf32>
// CHECK-DAG:               [[LOAD_RES_1_MEM_2_:%.+]] = vector.load [[RES_1_]]{{.}}[[CST_8_]]{{.}} : memref<16xf32>, vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:               [[VAR_40_:%.+]] = arith.minnumf [[LOAD_RES_MEM_2_]], [[VAR_output1_11_]] : vector<4xf32>
// CHECK-DAG:               [[VAR_41_:%.+]] = arith.maxnumf [[LOAD_RES_1_MEM_2_]], [[VAR_output1_11_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:               [[VAR_42_:%.+]] = arith.minnumf [[VAR_40_]], [[VAR_output2_12_]] : vector<4xf32>
// CHECK-DAG:               [[VAR_43_:%.+]] = arith.maxnumf [[VAR_41_]], [[VAR_output2_12_]] : vector<4xf32>
// CHECK:                   vector.store [[VAR_42_]], [[RES_]]{{.}}[[CST_8_]]{{.}} : memref<16xf32>, vector<4xf32>
// CHECK:                   vector.store [[VAR_43_]], [[RES_1_]]{{.}}[[CST_8_]]{{.}} : memref<16xf32>, vector<4xf32>
// CHECK:                   [[VAR_44_:%.+]] = affine.apply [[MAP_5_]]([[I_3_]])
// CHECK:                   [[LOAD_VAR_reinterpret_cast_MEM_3_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_20_]], [[VAR_44_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                   [[VAR_output1_13_:%.+]], [[VAR_output2_14_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_3_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:               [[LOAD_RES_MEM_3_:%.+]] = vector.load [[RES_]]{{.}}[[CST_12_]]{{.}} : memref<16xf32>, vector<4xf32>
// CHECK-DAG:               [[LOAD_RES_1_MEM_3_:%.+]] = vector.load [[RES_1_]]{{.}}[[CST_12_]]{{.}} : memref<16xf32>, vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:               [[VAR_48_:%.+]] = arith.minnumf [[LOAD_RES_MEM_3_]], [[VAR_output1_13_]] : vector<4xf32>
// CHECK-DAG:               [[VAR_49_:%.+]] = arith.maxnumf [[LOAD_RES_1_MEM_3_]], [[VAR_output1_13_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:               [[VAR_50_:%.+]] = arith.minnumf [[VAR_48_]], [[VAR_output2_14_]] : vector<4xf32>
// CHECK-DAG:               [[VAR_51_:%.+]] = arith.maxnumf [[VAR_49_]], [[VAR_output2_14_]] : vector<4xf32>
// CHECK:                   vector.store [[VAR_50_]], [[RES_]]{{.}}[[CST_12_]]{{.}} : memref<16xf32>, vector<4xf32>
// CHECK:                   vector.store [[VAR_51_]], [[RES_1_]]{{.}}[[CST_12_]]{{.}} : memref<16xf32>, vector<4xf32>
// CHECK:                 }
// CHECK:               }
// CHECK:             }
// CHECK:           }
// CHECK-DAG:       [[LOAD_RES_MEM_4_:%.+]] = vector.load [[RES_]]{{.}}[[CST_0_]]{{.}} : memref<16xf32>, vector<8xf32>
// CHECK-DAG:       [[LOAD_RES_1_MEM_4_:%.+]] = vector.load [[RES_1_]]{{.}}[[CST_0_]]{{.}} : memref<16xf32>, vector<8xf32>
// CHECK-DAG:       [[LOAD_RES_MEM_5_:%.+]] = vector.load [[RES_]]{{.}}[[CST_8_]]{{.}} : memref<16xf32>, vector<8xf32>
// CHECK-DAG:       [[LOAD_RES_1_MEM_5_:%.+]] = vector.load [[RES_1_]]{{.}}[[CST_8_]]{{.}} : memref<16xf32>, vector<8xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:       [[VAR_4_:%.+]] = arith.minnumf [[LOAD_RES_MEM_4_]], [[LOAD_RES_MEM_5_]] : vector<8xf32>
// CHECK-DAG:       [[VAR_5_:%.+]] = arith.maxnumf [[LOAD_RES_1_MEM_4_]], [[LOAD_RES_1_MEM_5_]] : vector<8xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:       [[VAR_6_:%.+]] = vector.reduction <minnumf>, [[VAR_4_]] : vector<8xf32> into f32
// CHECK-DAG:       [[VAR_7_:%.+]] = vector.reduction <maxnumf>, [[VAR_5_]] : vector<8xf32> into f32
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:       [[VAR_8_:%.+]] = arith.maxnumf [[VAR_7_]], [[CST_0_dot_000000_]] : f32
// CHECK-DAG:       [[VAR_9_:%.+]] = arith.minnumf [[VAR_6_]], [[CST_0_dot_000000_]] : f32
// CHECK:           [[VAR_10_:%.+]] = arith.subf [[VAR_8_]], [[VAR_9_]] : f32
// CHECK:           [[VAR_11_:%.+]] = arith.divf [[VAR_10_]], [[CST_2_dot_550000_]] : f32
// CHECK:           [[VAR_12_:%.+]] = arith.divf [[VAR_9_]], [[VAR_11_]] : f32
// CHECK:           [[VAR_13_:%.+]] = arith.subf [[CST_minus_1_dot_280000_]], [[VAR_12_]] : f32
// CHECK:           [[VAR_14_:%.+]] = arith.maxnumf [[VAR_13_]], [[CST_minus_1_dot_280000_]] : f32
// CHECK:           [[VAR_15_:%.+]] = arith.minnumf [[VAR_14_]], [[CST_1_dot_270000_]] : f32
// CHECK-DAG:       [[VAR_16_:%.+]] = "krnl.round_even"([[VAR_15_]]) : (f32) -> f32
// CHECK-DAG:       [[VAR_17_:%.+]] = arith.divf [[CST_1_dot_000000_]], [[VAR_11_]] : f32
// CHECK-DAG:       [[RES_2_:%.+]] = memref.alloc() : memref<f32>
// CHECK:           krnl.store [[VAR_17_]], [[RES_2_]][] : memref<f32>
// CHECK:           [[RES_3_:%.+]] = memref.alloc() : memref<f32>
// CHECK:           krnl.store [[VAR_16_]], [[RES_3_]][] : memref<f32>
// CHECK:           return [[PARAM_0_]] : memref<?x3x128xf16, #map>
// CHECK:         }
}
