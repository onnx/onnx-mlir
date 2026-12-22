// RUN: onnx-mlir-opt --march=z16 --maccel=NNPA --convert-onnx-to-krnl --canonicalize %s -split-input-file | FileCheck %s

// -----

// Test doing unary element-wise computation directly on zTensor.
// Taking ONNXSqrtOp as the example.
// Need to check that the buffer is correctly aligned to 4K.

func.func @test_onnx_sqrt_ztensor(%arg0: tensor<?x3x5x7xf16, #zhigh.layout<{dataLayout = "4D"}>>) -> tensor<?x3x5x7xf16, #zhigh.layout<{dataLayout = "4D"}>> {
  %0 = "onnx.Sqrt"(%arg0) : (tensor<?x3x5x7xf16, #zhigh.layout<{dataLayout = "4D"}>>) -> tensor<?x3x5x7xf16, #zhigh.layout<{dataLayout = "4D"}>>
  return %0 : tensor<?x3x5x7xf16, #zhigh.layout<{dataLayout = "4D"}>>

// mlir2FileCheck.py
// CHECK-DAG:   [[MAP_0_:#.+]] = affine_map<(d0, d1, d2, d3) -> (d0, d3 floordiv 64, d1, d2 floordiv 32, d2 mod 32, d3 mod 64)>
// CHECK-DAG:   [[MAP_1_:#.+]] = affine_map<(d0) -> (d0)>
// CHECK-DAG:   [[MAP_2_:#.+]] = affine_map<(d0) -> (d0 * 64)>
// CHECK-DAG:   [[MAP_3_:#.+]] = affine_map<(d0) -> (d0 floordiv 64)>
// CHECK-DAG:   [[MAP_4_:#.+]] = affine_map<(d0) -> (d0 * -64 + 7)>
// CHECK-LABEL:  func.func @test_onnx_sqrt_ztensor
// CHECK-SAME:   ([[PARAM_0_:%.+]]: memref<?x3x5x7xf16, #map>) -> memref<?x3x5x7xf16, #map> {
// CHECK-DAG:       [[VAR_cst_:%.+]] = arith.constant dense<-8.57315738E+9> : vector<4xf32>
// CHECK-DAG:       [[VAR_cst_0_:%.+]] = arith.constant dense<8.57315738E+9> : vector<4xf32>
// CHECK-DAG:       [[CST_8_:%.+]] = arith.constant 8 : index
// CHECK-DAG:       [[CST_0_:%.+]] = arith.constant 0 : index
// CHECK:           [[VAR_dim_:%.+]] = memref.dim [[PARAM_0_]], [[CST_0_]] : memref<?x3x5x7xf16, #map>
// CHECK-DAG:       [[RES_:%.+]] = memref.alloc([[VAR_dim_]]) {{.*}}: memref<?x3x5x7xf16, #map>
// CHECK-DAG:       [[VAR_reinterpret_cast_:%.+]] = memref.reinterpret_cast [[PARAM_0_]] to offset: [0], sizes: [2, 64], strides: [64, 1] : memref<?x3x5x7xf16, #map> to memref<2x64xf16>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:       [[VAR_reinterpret_cast_1_:%.+]] = memref.reinterpret_cast [[RES_]] to offset: [0], sizes: [2, 64], strides: [64, 1] : memref<?x3x5x7xf16, #map> to memref<2x64xf16>
// CHECK-DAG:       [[LOOP_0_:%.+]] = krnl.define_loops 1
// CHECK:           krnl.iterate([[LOOP_0_]]) with ([[LOOP_0_]] -> [[I_0_:%.+]] = 0 to [[MAP_1_]]([[VAR_dim_]])){
// CHECK-DAG:         [[VAR_1_:%.+]] = krnl.get_induction_var_value([[LOOP_0_]]) : (!krnl.loop) -> index
// CHECK-DAG:         [[LOOP_1_:%.+]] = krnl.define_loops 1
// CHECK:             krnl.iterate([[LOOP_1_]]) with ([[LOOP_1_]] -> [[I_1_:%.+]] = 0 to 3){
// CHECK-DAG:           [[VAR_3_:%.+]] = krnl.get_induction_var_value([[LOOP_1_]]) : (!krnl.loop) -> index
// CHECK-DAG:           [[LOOP_2_:%.+]] = krnl.define_loops 1
// CHECK:               krnl.iterate([[LOOP_2_]]) with ([[LOOP_2_]] -> [[I_2_:%.+]] = 0 to 5){
// CHECK-DAG:             [[VAR_5_:%.+]] = krnl.get_induction_var_value([[LOOP_2_]]) : (!krnl.loop) -> index
// CHECK-DAG:             [[LOOP_3_:%.+]] = krnl.define_loops 1
// CHECK:                 krnl.iterate([[LOOP_3_]]) with ([[LOOP_3_]] -> [[I_3_:%.+]] = 0 to 1){
// CHECK:                   [[VAR_7_:%.+]] = krnl.get_induction_var_value([[LOOP_3_]]) : (!krnl.loop) -> index
// CHECK:                   [[VAR_8_:%.+]] = affine.apply [[MAP_2_]]([[VAR_7_]])
// CHECK:                   [[VAR_9_:%.+]] = krnl.get_linear_offset_index [[PARAM_0_]] at {{.}}[[VAR_1_]], [[VAR_3_]], [[VAR_5_]], [[VAR_8_]]{{.}} : memref<?x3x5x7xf16, #map>
// CHECK-DAG:               [[VAR_10_:%.+]] = affine.apply [[MAP_3_]]([[VAR_9_]])
// CHECK-DAG:               [[VAR_11_:%.+]] = krnl.get_linear_offset_index [[RES_]] at {{.}}[[VAR_1_]], [[VAR_3_]], [[VAR_5_]], [[VAR_8_]]{{.}} : memref<?x3x5x7xf16, #map>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:               [[VAR_12_:%.+]] = affine.apply [[MAP_3_]]([[VAR_11_]])
// CHECK-DAG:               [[VAR_13_:%.+]] = affine.apply [[MAP_4_]]([[VAR_7_]])
// CHECK:                   scf.for [[I_4_:%.+]] = [[CST_0_]] to [[VAR_13_]] step [[CST_8_]] {
// CHECK:                     [[LOAD_VAR_reinterpret_cast_MEM_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_10_]], [[I_4_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[VAR_output1_:%.+]], [[VAR_output2_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:                 [[VAR_15_:%.+]] = math.sqrt [[VAR_output1_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_16_:%.+]] = math.sqrt [[VAR_output2_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_17_:%.+]] = arith.minnumf [[VAR_15_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_18_:%.+]] = arith.minnumf [[VAR_16_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_19_:%.+]] = arith.maxnumf [[VAR_17_]], [[VAR_cst_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_20_:%.+]] = arith.maxnumf [[VAR_18_]], [[VAR_cst_]] : vector<4xf32>
// CHECK:                     [[VAR_21_:%.+]] = "zlow.vec_f32_to_dlf16"([[VAR_19_]], [[VAR_20_]]) : (vector<4xf32>, vector<4xf32>) -> vector<8xf16>
// CHECK:                     vector.store [[VAR_21_]], [[VAR_reinterpret_cast_1_]]{{.}}[[VAR_12_]], [[I_4_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                   }
// CHECK:                 }
// CHECK:               }
// CHECK:             }
// CHECK:           }
// CHECK:           return [[RES_]] : memref<?x3x5x7xf16, #map>
// CHECK:         }
}

// -----


func.func @test_onnx_sqrt_ztensor_s8(%arg0: tensor<?x3x5x8xf16, #zhigh.layout<{dataLayout = "4D"}>>) -> tensor<?x3x5x8xf16, #zhigh.layout<{dataLayout = "4D"}>> {
  %0 = "onnx.Sqrt"(%arg0) : (tensor<?x3x5x8xf16, #zhigh.layout<{dataLayout = "4D"}>>) -> tensor<?x3x5x8xf16, #zhigh.layout<{dataLayout = "4D"}>>
  return %0 : tensor<?x3x5x8xf16, #zhigh.layout<{dataLayout = "4D"}>>

// mlir2FileCheck.py
// CHECK-DAG:   [[MAP_0_:#.+]] = affine_map<(d0, d1, d2, d3) -> (d0, d3 floordiv 64, d1, d2 floordiv 32, d2 mod 32, d3 mod 64)>
// CHECK-DAG:   [[MAP_1_:#.+]] = affine_map<(d0) -> (d0)>
// CHECK-DAG:   [[MAP_2_:#.+]] = affine_map<(d0) -> (d0 * 64)>
// CHECK-DAG:   [[MAP_3_:#.+]] = affine_map<(d0) -> (d0 floordiv 64)>
// CHECK-DAG:   [[MAP_4_:#.+]] = affine_map<(d0) -> (d0 * -64 + 8)>
// CHECK-LABEL:  func.func @test_onnx_sqrt_ztensor_s8
// CHECK-SAME:   ([[PARAM_0_:%.+]]: memref<?x3x5x8xf16, #map>) -> memref<?x3x5x8xf16, #map> {
// CHECK-DAG:       [[VAR_cst_:%.+]] = arith.constant dense<-8.57315738E+9> : vector<4xf32>
// CHECK-DAG:       [[VAR_cst_0_:%.+]] = arith.constant dense<8.57315738E+9> : vector<4xf32>
// CHECK-DAG:       [[CST_8_:%.+]] = arith.constant 8 : index
// CHECK-DAG:       [[CST_0_:%.+]] = arith.constant 0 : index
// CHECK:           [[VAR_dim_:%.+]] = memref.dim [[PARAM_0_]], [[CST_0_]] : memref<?x3x5x8xf16, #map>
// CHECK-DAG:       [[RES_:%.+]] = memref.alloc([[VAR_dim_]]) {{.*}}: memref<?x3x5x8xf16, #map>
// CHECK-DAG:       [[VAR_reinterpret_cast_:%.+]] = memref.reinterpret_cast [[PARAM_0_]] to offset: [0], sizes: [2, 64], strides: [64, 1] : memref<?x3x5x8xf16, #map> to memref<2x64xf16>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:       [[VAR_reinterpret_cast_1_:%.+]] = memref.reinterpret_cast [[RES_]] to offset: [0], sizes: [2, 64], strides: [64, 1] : memref<?x3x5x8xf16, #map> to memref<2x64xf16>
// CHECK-DAG:       [[LOOP_0_:%.+]] = krnl.define_loops 1
// CHECK:           krnl.iterate([[LOOP_0_]]) with ([[LOOP_0_]] -> [[I_0_:%.+]] = 0 to [[MAP_1_]]([[VAR_dim_]])){
// CHECK-DAG:         [[VAR_1_:%.+]] = krnl.get_induction_var_value([[LOOP_0_]]) : (!krnl.loop) -> index
// CHECK-DAG:         [[LOOP_1_:%.+]] = krnl.define_loops 1
// CHECK:             krnl.iterate([[LOOP_1_]]) with ([[LOOP_1_]] -> [[I_1_:%.+]] = 0 to 3){
// CHECK-DAG:           [[VAR_3_:%.+]] = krnl.get_induction_var_value([[LOOP_1_]]) : (!krnl.loop) -> index
// CHECK-DAG:           [[LOOP_2_:%.+]] = krnl.define_loops 1
// CHECK:               krnl.iterate([[LOOP_2_]]) with ([[LOOP_2_]] -> [[I_2_:%.+]] = 0 to 5){
// CHECK-DAG:             [[VAR_5_:%.+]] = krnl.get_induction_var_value([[LOOP_2_]]) : (!krnl.loop) -> index
// CHECK-DAG:             [[LOOP_3_:%.+]] = krnl.define_loops 1
// CHECK:                 krnl.iterate([[LOOP_3_]]) with ([[LOOP_3_]] -> [[I_3_:%.+]] = 0 to 1){
// CHECK:                   [[VAR_7_:%.+]] = krnl.get_induction_var_value([[LOOP_3_]]) : (!krnl.loop) -> index
// CHECK:                   [[VAR_8_:%.+]] = affine.apply [[MAP_2_]]([[VAR_7_]])
// CHECK:                   [[VAR_9_:%.+]] = krnl.get_linear_offset_index [[PARAM_0_]] at {{.}}[[VAR_1_]], [[VAR_3_]], [[VAR_5_]], [[VAR_8_]]{{.}} : memref<?x3x5x8xf16, #map>
// CHECK-DAG:               [[VAR_10_:%.+]] = affine.apply [[MAP_3_]]([[VAR_9_]])
// CHECK-DAG:               [[VAR_11_:%.+]] = krnl.get_linear_offset_index [[RES_]] at {{.}}[[VAR_1_]], [[VAR_3_]], [[VAR_5_]], [[VAR_8_]]{{.}} : memref<?x3x5x8xf16, #map>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:               [[VAR_12_:%.+]] = affine.apply [[MAP_3_]]([[VAR_11_]])
// CHECK-DAG:               [[VAR_13_:%.+]] = affine.apply [[MAP_4_]]([[VAR_7_]])
// CHECK:                   scf.for [[I_4_:%.+]] = [[CST_0_]] to [[VAR_13_]] step [[CST_8_]] {
// CHECK:                     [[LOAD_VAR_reinterpret_cast_MEM_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_10_]], [[I_4_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[VAR_output1_:%.+]], [[VAR_output2_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:                 [[VAR_15_:%.+]] = math.sqrt [[VAR_output1_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_16_:%.+]] = math.sqrt [[VAR_output2_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_17_:%.+]] = arith.minnumf [[VAR_15_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_18_:%.+]] = arith.minnumf [[VAR_16_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_19_:%.+]] = arith.maxnumf [[VAR_17_]], [[VAR_cst_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_20_:%.+]] = arith.maxnumf [[VAR_18_]], [[VAR_cst_]] : vector<4xf32>
// CHECK:                     [[VAR_21_:%.+]] = "zlow.vec_f32_to_dlf16"([[VAR_19_]], [[VAR_20_]]) : (vector<4xf32>, vector<4xf32>) -> vector<8xf16>
// CHECK:                     vector.store [[VAR_21_]], [[VAR_reinterpret_cast_1_]]{{.}}[[VAR_12_]], [[I_4_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                   }
// CHECK:                 }
// CHECK:               }
// CHECK:             }
// CHECK:           }
// CHECK:           return [[RES_]] : memref<?x3x5x8xf16, #map>
// CHECK:         }
}

// -----


func.func @test_onnx_sqrt_ztensor_s64(%arg0: tensor<?x3x5x64xf16, #zhigh.layout<{dataLayout = "4D"}>>) -> tensor<?x3x5x64xf16, #zhigh.layout<{dataLayout = "4D"}>> {
  %0 = "onnx.Sqrt"(%arg0) : (tensor<?x3x5x64xf16, #zhigh.layout<{dataLayout = "4D"}>>) -> tensor<?x3x5x64xf16, #zhigh.layout<{dataLayout = "4D"}>>
  return %0 : tensor<?x3x5x64xf16, #zhigh.layout<{dataLayout = "4D"}>>

// mlir2FileCheck.py
// CHECK-DAG:   [[MAP_0_:#.+]] = affine_map<(d0, d1, d2, d3) -> (d0, d3 floordiv 64, d1, d2 floordiv 32, d2 mod 32, d3 mod 64)>
// CHECK-DAG:   [[MAP_1_:#.+]] = affine_map<(d0) -> (d0)>
// CHECK-DAG:   [[MAP_2_:#.+]] = affine_map<(d0) -> (d0 * 64)>
// CHECK-DAG:   [[MAP_3_:#.+]] = affine_map<(d0) -> (d0 floordiv 64)>
// CHECK-LABEL:  func.func @test_onnx_sqrt_ztensor_s64
// CHECK-SAME:   ([[PARAM_0_:%.+]]: memref<?x3x5x64xf16, #map>) -> memref<?x3x5x64xf16, #map> {
// CHECK-DAG:       [[CST_56_:%.+]] = arith.constant 56 : index
// CHECK-DAG:       [[CST_48_:%.+]] = arith.constant 48 : index
// CHECK-DAG:       [[CST_40_:%.+]] = arith.constant 40 : index
// CHECK-DAG:       [[CST_32_:%.+]] = arith.constant 32 : index
// CHECK-DAG:       [[CST_24_:%.+]] = arith.constant 24 : index
// CHECK-DAG:       [[CST_16_:%.+]] = arith.constant 16 : index
// CHECK-DAG:       [[CST_8_:%.+]] = arith.constant 8 : index
// CHECK-DAG:       [[VAR_cst_:%.+]] = arith.constant dense<-8.57315738E+9> : vector<4xf32>
// CHECK-DAG:       [[VAR_cst_0_:%.+]] = arith.constant dense<8.57315738E+9> : vector<4xf32>
// CHECK-DAG:       [[CST_0_:%.+]] = arith.constant 0 : index
// CHECK:           [[VAR_dim_:%.+]] = memref.dim [[PARAM_0_]], [[CST_0_]] : memref<?x3x5x64xf16, #map>
// CHECK-DAG:       [[RES_:%.+]] = memref.alloc([[VAR_dim_]]) {{.*}}: memref<?x3x5x64xf16, #map>
// CHECK-DAG:       [[VAR_reinterpret_cast_:%.+]] = memref.reinterpret_cast [[PARAM_0_]] to offset: [0], sizes: [2, 64], strides: [64, 1] : memref<?x3x5x64xf16, #map> to memref<2x64xf16>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:       [[VAR_reinterpret_cast_1_:%.+]] = memref.reinterpret_cast [[RES_]] to offset: [0], sizes: [2, 64], strides: [64, 1] : memref<?x3x5x64xf16, #map> to memref<2x64xf16>
// CHECK-DAG:       [[LOOP_0_:%.+]] = krnl.define_loops 1
// CHECK:           krnl.iterate([[LOOP_0_]]) with ([[LOOP_0_]] -> [[I_0_:%.+]] = 0 to [[MAP_1_]]([[VAR_dim_]])){
// CHECK-DAG:         [[VAR_1_:%.+]] = krnl.get_induction_var_value([[LOOP_0_]]) : (!krnl.loop) -> index
// CHECK-DAG:         [[LOOP_1_:%.+]] = krnl.define_loops 1
// CHECK:             krnl.iterate([[LOOP_1_]]) with ([[LOOP_1_]] -> [[I_1_:%.+]] = 0 to 3){
// CHECK-DAG:           [[VAR_3_:%.+]] = krnl.get_induction_var_value([[LOOP_1_]]) : (!krnl.loop) -> index
// CHECK-DAG:           [[LOOP_2_:%.+]] = krnl.define_loops 1
// CHECK:               krnl.iterate([[LOOP_2_]]) with ([[LOOP_2_]] -> [[I_2_:%.+]] = 0 to 5){
// CHECK-DAG:             [[VAR_5_:%.+]] = krnl.get_induction_var_value([[LOOP_2_]]) : (!krnl.loop) -> index
// CHECK-DAG:             [[LOOP_3_:%.+]] = krnl.define_loops 1
// CHECK:                 krnl.iterate([[LOOP_3_]]) with ([[LOOP_3_]] -> [[I_3_:%.+]] = 0 to 1){
// CHECK:                   [[VAR_7_:%.+]] = krnl.get_induction_var_value([[LOOP_3_]]) : (!krnl.loop) -> index
// CHECK:                   [[VAR_8_:%.+]] = affine.apply [[MAP_2_]]([[VAR_7_]])
// CHECK:                   [[VAR_9_:%.+]] = krnl.get_linear_offset_index [[PARAM_0_]] at {{.}}[[VAR_1_]], [[VAR_3_]], [[VAR_5_]], [[VAR_8_]]{{.}} : memref<?x3x5x64xf16, #map>
// CHECK-DAG:               [[VAR_10_:%.+]] = affine.apply [[MAP_3_]]([[VAR_9_]])
// CHECK-DAG:               [[VAR_11_:%.+]] = krnl.get_linear_offset_index [[RES_]] at {{.}}[[VAR_1_]], [[VAR_3_]], [[VAR_5_]], [[VAR_8_]]{{.}} : memref<?x3x5x64xf16, #map>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:               [[VAR_12_:%.+]] = affine.apply [[MAP_3_]]([[VAR_11_]])
// CHECK-DAG:               [[LOAD_VAR_reinterpret_cast_MEM_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_10_]], [[CST_0_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                   [[VAR_output1_:%.+]], [[VAR_output2_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:               [[VAR_14_:%.+]] = math.sqrt [[VAR_output1_]] : vector<4xf32>
// CHECK-DAG:               [[VAR_15_:%.+]] = math.sqrt [[VAR_output2_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:               [[VAR_16_:%.+]] = arith.minnumf [[VAR_14_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-DAG:               [[VAR_17_:%.+]] = arith.minnumf [[VAR_15_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:               [[VAR_18_:%.+]] = arith.maxnumf [[VAR_16_]], [[VAR_cst_]] : vector<4xf32>
// CHECK-DAG:               [[VAR_19_:%.+]] = arith.maxnumf [[VAR_17_]], [[VAR_cst_]] : vector<4xf32>
// CHECK:                   [[VAR_20_:%.+]] = "zlow.vec_f32_to_dlf16"([[VAR_18_]], [[VAR_19_]]) : (vector<4xf32>, vector<4xf32>) -> vector<8xf16>
// CHECK:                   vector.store [[VAR_20_]], [[VAR_reinterpret_cast_1_]]{{.}}[[VAR_12_]], [[CST_0_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                   [[LOAD_VAR_reinterpret_cast_MEM_1_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_10_]], [[CST_8_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                   [[VAR_output1_2_:%.+]], [[VAR_output2_3_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_1_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:               [[VAR_22_:%.+]] = math.sqrt [[VAR_output1_2_]] : vector<4xf32>
// CHECK-DAG:               [[VAR_23_:%.+]] = math.sqrt [[VAR_output2_3_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:               [[VAR_24_:%.+]] = arith.minnumf [[VAR_22_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-DAG:               [[VAR_25_:%.+]] = arith.minnumf [[VAR_23_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:               [[VAR_26_:%.+]] = arith.maxnumf [[VAR_24_]], [[VAR_cst_]] : vector<4xf32>
// CHECK-DAG:               [[VAR_27_:%.+]] = arith.maxnumf [[VAR_25_]], [[VAR_cst_]] : vector<4xf32>
// CHECK:                   [[VAR_28_:%.+]] = "zlow.vec_f32_to_dlf16"([[VAR_26_]], [[VAR_27_]]) : (vector<4xf32>, vector<4xf32>) -> vector<8xf16>
// CHECK:                   vector.store [[VAR_28_]], [[VAR_reinterpret_cast_1_]]{{.}}[[VAR_12_]], [[CST_8_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                   [[LOAD_VAR_reinterpret_cast_MEM_2_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_10_]], [[CST_16_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                   [[VAR_output1_4_:%.+]], [[VAR_output2_5_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_2_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:               [[VAR_30_:%.+]] = math.sqrt [[VAR_output1_4_]] : vector<4xf32>
// CHECK-DAG:               [[VAR_31_:%.+]] = math.sqrt [[VAR_output2_5_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:               [[VAR_32_:%.+]] = arith.minnumf [[VAR_30_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-DAG:               [[VAR_33_:%.+]] = arith.minnumf [[VAR_31_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:               [[VAR_34_:%.+]] = arith.maxnumf [[VAR_32_]], [[VAR_cst_]] : vector<4xf32>
// CHECK-DAG:               [[VAR_35_:%.+]] = arith.maxnumf [[VAR_33_]], [[VAR_cst_]] : vector<4xf32>
// CHECK:                   [[VAR_36_:%.+]] = "zlow.vec_f32_to_dlf16"([[VAR_34_]], [[VAR_35_]]) : (vector<4xf32>, vector<4xf32>) -> vector<8xf16>
// CHECK:                   vector.store [[VAR_36_]], [[VAR_reinterpret_cast_1_]]{{.}}[[VAR_12_]], [[CST_16_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                   [[LOAD_VAR_reinterpret_cast_MEM_3_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_10_]], [[CST_24_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                   [[VAR_output1_6_:%.+]], [[VAR_output2_7_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_3_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:               [[VAR_38_:%.+]] = math.sqrt [[VAR_output1_6_]] : vector<4xf32>
// CHECK-DAG:               [[VAR_39_:%.+]] = math.sqrt [[VAR_output2_7_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:               [[VAR_40_:%.+]] = arith.minnumf [[VAR_38_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-DAG:               [[VAR_41_:%.+]] = arith.minnumf [[VAR_39_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:               [[VAR_42_:%.+]] = arith.maxnumf [[VAR_40_]], [[VAR_cst_]] : vector<4xf32>
// CHECK-DAG:               [[VAR_43_:%.+]] = arith.maxnumf [[VAR_41_]], [[VAR_cst_]] : vector<4xf32>
// CHECK:                   [[VAR_44_:%.+]] = "zlow.vec_f32_to_dlf16"([[VAR_42_]], [[VAR_43_]]) : (vector<4xf32>, vector<4xf32>) -> vector<8xf16>
// CHECK:                   vector.store [[VAR_44_]], [[VAR_reinterpret_cast_1_]]{{.}}[[VAR_12_]], [[CST_24_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                   [[LOAD_VAR_reinterpret_cast_MEM_4_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_10_]], [[CST_32_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                   [[VAR_output1_8_:%.+]], [[VAR_output2_9_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_4_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:               [[VAR_46_:%.+]] = math.sqrt [[VAR_output1_8_]] : vector<4xf32>
// CHECK-DAG:               [[VAR_47_:%.+]] = math.sqrt [[VAR_output2_9_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:               [[VAR_48_:%.+]] = arith.minnumf [[VAR_46_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-DAG:               [[VAR_49_:%.+]] = arith.minnumf [[VAR_47_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:               [[VAR_50_:%.+]] = arith.maxnumf [[VAR_48_]], [[VAR_cst_]] : vector<4xf32>
// CHECK-DAG:               [[VAR_51_:%.+]] = arith.maxnumf [[VAR_49_]], [[VAR_cst_]] : vector<4xf32>
// CHECK:                   [[VAR_52_:%.+]] = "zlow.vec_f32_to_dlf16"([[VAR_50_]], [[VAR_51_]]) : (vector<4xf32>, vector<4xf32>) -> vector<8xf16>
// CHECK:                   vector.store [[VAR_52_]], [[VAR_reinterpret_cast_1_]]{{.}}[[VAR_12_]], [[CST_32_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                   [[LOAD_VAR_reinterpret_cast_MEM_5_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_10_]], [[CST_40_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                   [[VAR_output1_10_:%.+]], [[VAR_output2_11_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_5_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:               [[VAR_54_:%.+]] = math.sqrt [[VAR_output1_10_]] : vector<4xf32>
// CHECK-DAG:               [[VAR_55_:%.+]] = math.sqrt [[VAR_output2_11_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:               [[VAR_56_:%.+]] = arith.minnumf [[VAR_54_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-DAG:               [[VAR_57_:%.+]] = arith.minnumf [[VAR_55_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:               [[VAR_58_:%.+]] = arith.maxnumf [[VAR_56_]], [[VAR_cst_]] : vector<4xf32>
// CHECK-DAG:               [[VAR_59_:%.+]] = arith.maxnumf [[VAR_57_]], [[VAR_cst_]] : vector<4xf32>
// CHECK:                   [[VAR_60_:%.+]] = "zlow.vec_f32_to_dlf16"([[VAR_58_]], [[VAR_59_]]) : (vector<4xf32>, vector<4xf32>) -> vector<8xf16>
// CHECK:                   vector.store [[VAR_60_]], [[VAR_reinterpret_cast_1_]]{{.}}[[VAR_12_]], [[CST_40_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                   [[LOAD_VAR_reinterpret_cast_MEM_6_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_10_]], [[CST_48_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                   [[VAR_output1_12_:%.+]], [[VAR_output2_13_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_6_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:               [[VAR_62_:%.+]] = math.sqrt [[VAR_output1_12_]] : vector<4xf32>
// CHECK-DAG:               [[VAR_63_:%.+]] = math.sqrt [[VAR_output2_13_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:               [[VAR_64_:%.+]] = arith.minnumf [[VAR_62_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-DAG:               [[VAR_65_:%.+]] = arith.minnumf [[VAR_63_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:               [[VAR_66_:%.+]] = arith.maxnumf [[VAR_64_]], [[VAR_cst_]] : vector<4xf32>
// CHECK-DAG:               [[VAR_67_:%.+]] = arith.maxnumf [[VAR_65_]], [[VAR_cst_]] : vector<4xf32>
// CHECK:                   [[VAR_68_:%.+]] = "zlow.vec_f32_to_dlf16"([[VAR_66_]], [[VAR_67_]]) : (vector<4xf32>, vector<4xf32>) -> vector<8xf16>
// CHECK:                   vector.store [[VAR_68_]], [[VAR_reinterpret_cast_1_]]{{.}}[[VAR_12_]], [[CST_48_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                   [[LOAD_VAR_reinterpret_cast_MEM_7_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_10_]], [[CST_56_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                   [[VAR_output1_14_:%.+]], [[VAR_output2_15_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_7_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:               [[VAR_70_:%.+]] = math.sqrt [[VAR_output1_14_]] : vector<4xf32>
// CHECK-DAG:               [[VAR_71_:%.+]] = math.sqrt [[VAR_output2_15_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:               [[VAR_72_:%.+]] = arith.minnumf [[VAR_70_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-DAG:               [[VAR_73_:%.+]] = arith.minnumf [[VAR_71_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:               [[VAR_74_:%.+]] = arith.maxnumf [[VAR_72_]], [[VAR_cst_]] : vector<4xf32>
// CHECK-DAG:               [[VAR_75_:%.+]] = arith.maxnumf [[VAR_73_]], [[VAR_cst_]] : vector<4xf32>
// CHECK:                   [[VAR_76_:%.+]] = "zlow.vec_f32_to_dlf16"([[VAR_74_]], [[VAR_75_]]) : (vector<4xf32>, vector<4xf32>) -> vector<8xf16>
// CHECK:                   vector.store [[VAR_76_]], [[VAR_reinterpret_cast_1_]]{{.}}[[VAR_12_]], [[CST_56_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                 }
// CHECK:               }
// CHECK:             }
// CHECK:           }
// CHECK:           return [[RES_]] : memref<?x3x5x64xf16, #map>
// CHECK:         }
}

// -----


func.func @test_onnx_sqrt_ztensor_s72(%arg0: tensor<?x3x5x72xf16, #zhigh.layout<{dataLayout = "4D"}>>) -> tensor<?x3x5x72xf16, #zhigh.layout<{dataLayout = "4D"}>> {
  %0 = "onnx.Sqrt"(%arg0) : (tensor<?x3x5x72xf16, #zhigh.layout<{dataLayout = "4D"}>>) -> tensor<?x3x5x72xf16, #zhigh.layout<{dataLayout = "4D"}>>
  return %0 : tensor<?x3x5x72xf16, #zhigh.layout<{dataLayout = "4D"}>>

// mlir2FileCheck.py
// CHECK-DAG:   [[MAP_0_:#.+]] = affine_map<(d0, d1, d2, d3) -> (d0, d3 floordiv 64, d1, d2 floordiv 32, d2 mod 32, d3 mod 64)>
// CHECK-DAG:   [[MAP_1_:#.+]] = affine_map<(d0) -> (d0)>
// CHECK-DAG:   [[MAP_2_:#.+]] = affine_map<(d0) -> (d0 * 64)>
// CHECK-DAG:   [[MAP_3_:#.+]] = affine_map<(d0) -> (d0 floordiv 64)>
// CHECK-DAG:   [[MAP_4_:#.+]] = affine_map<(d0) -> (d0 * -64 + 8)>
// CHECK-DAG:   [[MAP_5_:#.+]] = affine_map<(d0) -> (d0 * -64 + 72)>
// CHECK-LABEL:  func.func @test_onnx_sqrt_ztensor_s72
// CHECK-SAME:   ([[PARAM_0_:%.+]]: memref<?x3x5x72xf16, #map>) -> memref<?x3x5x72xf16, #map> {
// CHECK-DAG:       [[CST_56_:%.+]] = arith.constant 56 : index
// CHECK-DAG:       [[CST_48_:%.+]] = arith.constant 48 : index
// CHECK-DAG:       [[CST_40_:%.+]] = arith.constant 40 : index
// CHECK-DAG:       [[CST_32_:%.+]] = arith.constant 32 : index
// CHECK-DAG:       [[CST_24_:%.+]] = arith.constant 24 : index
// CHECK-DAG:       [[CST_16_:%.+]] = arith.constant 16 : index
// CHECK-DAG:       [[VAR_cst_:%.+]] = arith.constant dense<-8.57315738E+9> : vector<4xf32>
// CHECK-DAG:       [[VAR_cst_0_:%.+]] = arith.constant dense<8.57315738E+9> : vector<4xf32>
// CHECK-DAG:       [[CST_8_:%.+]] = arith.constant 8 : index
// CHECK-DAG:       [[CST_0_:%.+]] = arith.constant 0 : index
// CHECK:           [[VAR_dim_:%.+]] = memref.dim [[PARAM_0_]], [[CST_0_]] : memref<?x3x5x72xf16, #map>
// CHECK-DAG:       [[RES_:%.+]] = memref.alloc([[VAR_dim_]]) {{.*}}: memref<?x3x5x72xf16, #map>
// CHECK-DAG:       [[VAR_reinterpret_cast_:%.+]] = memref.reinterpret_cast [[PARAM_0_]] to offset: [0], sizes: [2, 64], strides: [64, 1] : memref<?x3x5x72xf16, #map> to memref<2x64xf16>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:       [[VAR_reinterpret_cast_1_:%.+]] = memref.reinterpret_cast [[RES_]] to offset: [0], sizes: [2, 64], strides: [64, 1] : memref<?x3x5x72xf16, #map> to memref<2x64xf16>
// CHECK-DAG:       [[LOOP_0_:%.+]] = krnl.define_loops 1
// CHECK:           krnl.iterate([[LOOP_0_]]) with ([[LOOP_0_]] -> [[I_0_:%.+]] = 0 to [[MAP_1_]]([[VAR_dim_]])){
// CHECK-DAG:         [[VAR_1_:%.+]] = krnl.get_induction_var_value([[LOOP_0_]]) : (!krnl.loop) -> index
// CHECK-DAG:         [[LOOP_1_:%.+]] = krnl.define_loops 1
// CHECK:             krnl.iterate([[LOOP_1_]]) with ([[LOOP_1_]] -> [[I_1_:%.+]] = 0 to 3){
// CHECK-DAG:           [[VAR_3_:%.+]] = krnl.get_induction_var_value([[LOOP_1_]]) : (!krnl.loop) -> index
// CHECK-DAG:           [[LOOP_2_:%.+]] = krnl.define_loops 1
// CHECK:               krnl.iterate([[LOOP_2_]]) with ([[LOOP_2_]] -> [[I_2_:%.+]] = 0 to 5){
// CHECK-DAG:             [[VAR_5_:%.+]] = krnl.get_induction_var_value([[LOOP_2_]]) : (!krnl.loop) -> index
// CHECK-DAG:             [[LOOP_3_:%.+]] = krnl.define_loops 1
// CHECK:                 krnl.iterate([[LOOP_3_]]) with ([[LOOP_3_]] -> [[I_3_:%.+]] = 0 to 2){
// CHECK:                   [[VAR_7_:%.+]] = krnl.get_induction_var_value([[LOOP_3_]]) : (!krnl.loop) -> index
// CHECK:                   [[VAR_8_:%.+]] = affine.apply [[MAP_2_]]([[VAR_7_]])
// CHECK:                   [[VAR_9_:%.+]] = krnl.get_linear_offset_index [[PARAM_0_]] at {{.}}[[VAR_1_]], [[VAR_3_]], [[VAR_5_]], [[VAR_8_]]{{.}} : memref<?x3x5x72xf16, #map>
// CHECK-DAG:               [[VAR_10_:%.+]] = affine.apply [[MAP_3_]]([[VAR_9_]])
// CHECK-DAG:               [[VAR_11_:%.+]] = krnl.get_linear_offset_index [[RES_]] at {{.}}[[VAR_1_]], [[VAR_3_]], [[VAR_5_]], [[VAR_8_]]{{.}} : memref<?x3x5x72xf16, #map>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:               [[VAR_12_:%.+]] = affine.apply [[MAP_3_]]([[VAR_11_]])
// CHECK-DAG:               [[VAR_13_:%.+]] = affine.apply [[MAP_4_]]([[VAR_7_]])
// CHECK:                   [[VAR_14_:%.+]] = arith.cmpi sge, [[VAR_13_]], [[CST_0_]] : index
// CHECK:                   scf.if [[VAR_14_]] {
// CHECK:                     [[LOAD_VAR_reinterpret_cast_MEM_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_10_]], [[CST_0_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[VAR_output1_:%.+]], [[VAR_output2_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:                 [[VAR_16_:%.+]] = math.sqrt [[VAR_output1_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_17_:%.+]] = math.sqrt [[VAR_output2_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_18_:%.+]] = arith.minnumf [[VAR_16_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_19_:%.+]] = arith.minnumf [[VAR_17_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_20_:%.+]] = arith.maxnumf [[VAR_18_]], [[VAR_cst_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_21_:%.+]] = arith.maxnumf [[VAR_19_]], [[VAR_cst_]] : vector<4xf32>
// CHECK:                     [[VAR_22_:%.+]] = "zlow.vec_f32_to_dlf16"([[VAR_20_]], [[VAR_21_]]) : (vector<4xf32>, vector<4xf32>) -> vector<8xf16>
// CHECK:                     vector.store [[VAR_22_]], [[VAR_reinterpret_cast_1_]]{{.}}[[VAR_12_]], [[CST_0_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[LOAD_VAR_reinterpret_cast_MEM_1_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_10_]], [[CST_8_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[VAR_output1_2_:%.+]], [[VAR_output2_3_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_1_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:                 [[VAR_24_:%.+]] = math.sqrt [[VAR_output1_2_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_25_:%.+]] = math.sqrt [[VAR_output2_3_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_26_:%.+]] = arith.minnumf [[VAR_24_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_27_:%.+]] = arith.minnumf [[VAR_25_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_28_:%.+]] = arith.maxnumf [[VAR_26_]], [[VAR_cst_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_29_:%.+]] = arith.maxnumf [[VAR_27_]], [[VAR_cst_]] : vector<4xf32>
// CHECK:                     [[VAR_30_:%.+]] = "zlow.vec_f32_to_dlf16"([[VAR_28_]], [[VAR_29_]]) : (vector<4xf32>, vector<4xf32>) -> vector<8xf16>
// CHECK:                     vector.store [[VAR_30_]], [[VAR_reinterpret_cast_1_]]{{.}}[[VAR_12_]], [[CST_8_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[LOAD_VAR_reinterpret_cast_MEM_2_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_10_]], [[CST_16_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[VAR_output1_4_:%.+]], [[VAR_output2_5_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_2_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:                 [[VAR_32_:%.+]] = math.sqrt [[VAR_output1_4_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_33_:%.+]] = math.sqrt [[VAR_output2_5_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_34_:%.+]] = arith.minnumf [[VAR_32_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_35_:%.+]] = arith.minnumf [[VAR_33_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_36_:%.+]] = arith.maxnumf [[VAR_34_]], [[VAR_cst_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_37_:%.+]] = arith.maxnumf [[VAR_35_]], [[VAR_cst_]] : vector<4xf32>
// CHECK:                     [[VAR_38_:%.+]] = "zlow.vec_f32_to_dlf16"([[VAR_36_]], [[VAR_37_]]) : (vector<4xf32>, vector<4xf32>) -> vector<8xf16>
// CHECK:                     vector.store [[VAR_38_]], [[VAR_reinterpret_cast_1_]]{{.}}[[VAR_12_]], [[CST_16_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[LOAD_VAR_reinterpret_cast_MEM_3_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_10_]], [[CST_24_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[VAR_output1_6_:%.+]], [[VAR_output2_7_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_3_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:                 [[VAR_40_:%.+]] = math.sqrt [[VAR_output1_6_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_41_:%.+]] = math.sqrt [[VAR_output2_7_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_42_:%.+]] = arith.minnumf [[VAR_40_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_43_:%.+]] = arith.minnumf [[VAR_41_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_44_:%.+]] = arith.maxnumf [[VAR_42_]], [[VAR_cst_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_45_:%.+]] = arith.maxnumf [[VAR_43_]], [[VAR_cst_]] : vector<4xf32>
// CHECK:                     [[VAR_46_:%.+]] = "zlow.vec_f32_to_dlf16"([[VAR_44_]], [[VAR_45_]]) : (vector<4xf32>, vector<4xf32>) -> vector<8xf16>
// CHECK:                     vector.store [[VAR_46_]], [[VAR_reinterpret_cast_1_]]{{.}}[[VAR_12_]], [[CST_24_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[LOAD_VAR_reinterpret_cast_MEM_4_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_10_]], [[CST_32_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[VAR_output1_8_:%.+]], [[VAR_output2_9_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_4_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:                 [[VAR_48_:%.+]] = math.sqrt [[VAR_output1_8_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_49_:%.+]] = math.sqrt [[VAR_output2_9_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_50_:%.+]] = arith.minnumf [[VAR_48_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_51_:%.+]] = arith.minnumf [[VAR_49_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_52_:%.+]] = arith.maxnumf [[VAR_50_]], [[VAR_cst_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_53_:%.+]] = arith.maxnumf [[VAR_51_]], [[VAR_cst_]] : vector<4xf32>
// CHECK:                     [[VAR_54_:%.+]] = "zlow.vec_f32_to_dlf16"([[VAR_52_]], [[VAR_53_]]) : (vector<4xf32>, vector<4xf32>) -> vector<8xf16>
// CHECK:                     vector.store [[VAR_54_]], [[VAR_reinterpret_cast_1_]]{{.}}[[VAR_12_]], [[CST_32_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[LOAD_VAR_reinterpret_cast_MEM_5_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_10_]], [[CST_40_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[VAR_output1_10_:%.+]], [[VAR_output2_11_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_5_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:                 [[VAR_56_:%.+]] = math.sqrt [[VAR_output1_10_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_57_:%.+]] = math.sqrt [[VAR_output2_11_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_58_:%.+]] = arith.minnumf [[VAR_56_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_59_:%.+]] = arith.minnumf [[VAR_57_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_60_:%.+]] = arith.maxnumf [[VAR_58_]], [[VAR_cst_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_61_:%.+]] = arith.maxnumf [[VAR_59_]], [[VAR_cst_]] : vector<4xf32>
// CHECK:                     [[VAR_62_:%.+]] = "zlow.vec_f32_to_dlf16"([[VAR_60_]], [[VAR_61_]]) : (vector<4xf32>, vector<4xf32>) -> vector<8xf16>
// CHECK:                     vector.store [[VAR_62_]], [[VAR_reinterpret_cast_1_]]{{.}}[[VAR_12_]], [[CST_40_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[LOAD_VAR_reinterpret_cast_MEM_6_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_10_]], [[CST_48_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[VAR_output1_12_:%.+]], [[VAR_output2_13_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_6_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:                 [[VAR_64_:%.+]] = math.sqrt [[VAR_output1_12_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_65_:%.+]] = math.sqrt [[VAR_output2_13_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_66_:%.+]] = arith.minnumf [[VAR_64_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_67_:%.+]] = arith.minnumf [[VAR_65_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_68_:%.+]] = arith.maxnumf [[VAR_66_]], [[VAR_cst_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_69_:%.+]] = arith.maxnumf [[VAR_67_]], [[VAR_cst_]] : vector<4xf32>
// CHECK:                     [[VAR_70_:%.+]] = "zlow.vec_f32_to_dlf16"([[VAR_68_]], [[VAR_69_]]) : (vector<4xf32>, vector<4xf32>) -> vector<8xf16>
// CHECK:                     vector.store [[VAR_70_]], [[VAR_reinterpret_cast_1_]]{{.}}[[VAR_12_]], [[CST_48_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[LOAD_VAR_reinterpret_cast_MEM_7_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_10_]], [[CST_56_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[VAR_output1_14_:%.+]], [[VAR_output2_15_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_7_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:                 [[VAR_72_:%.+]] = math.sqrt [[VAR_output1_14_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_73_:%.+]] = math.sqrt [[VAR_output2_15_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_74_:%.+]] = arith.minnumf [[VAR_72_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_75_:%.+]] = arith.minnumf [[VAR_73_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_76_:%.+]] = arith.maxnumf [[VAR_74_]], [[VAR_cst_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_77_:%.+]] = arith.maxnumf [[VAR_75_]], [[VAR_cst_]] : vector<4xf32>
// CHECK:                     [[VAR_78_:%.+]] = "zlow.vec_f32_to_dlf16"([[VAR_76_]], [[VAR_77_]]) : (vector<4xf32>, vector<4xf32>) -> vector<8xf16>
// CHECK:                     vector.store [[VAR_78_]], [[VAR_reinterpret_cast_1_]]{{.}}[[VAR_12_]], [[CST_56_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                   } else {
// CHECK:                     [[LOAD_VAR_reinterpret_cast_MEM_8_:%.+]] = affine.apply [[MAP_5_]]([[VAR_7_]])
// CHECK:                     scf.for [[I_4_:%.+]] = [[CST_0_]] to [[LOAD_VAR_reinterpret_cast_MEM_8_]] step [[CST_8_]] {
// CHECK:                       [[LOAD_VAR_reinterpret_cast_MEM_9_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_10_]], [[I_4_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                       [[VAR_output1_1_:%.+]], [[VAR_output2_1_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_9_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:                   [[VAR_17_1_:%.+]] = math.sqrt [[VAR_output1_1_]] : vector<4xf32>
// CHECK-DAG:                   [[VAR_18_1_:%.+]] = math.sqrt [[VAR_output2_1_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                   [[VAR_19_1_:%.+]] = arith.minnumf [[VAR_17_1_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-DAG:                   [[VAR_20_1_:%.+]] = arith.minnumf [[VAR_18_1_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                   [[VAR_21_1_:%.+]] = arith.maxnumf [[VAR_19_1_]], [[VAR_cst_]] : vector<4xf32>
// CHECK-DAG:                   [[VAR_22_1_:%.+]] = arith.maxnumf [[VAR_20_1_]], [[VAR_cst_]] : vector<4xf32>
// CHECK:                       [[LOAD_VAR_reinterpret_cast_MEM_1_:%.+]] = "zlow.vec_f32_to_dlf16"([[VAR_21_1_]], [[VAR_22_1_]]) : (vector<4xf32>, vector<4xf32>) -> vector<8xf16>
// CHECK:                       vector.store [[LOAD_VAR_reinterpret_cast_MEM_1_]], [[VAR_reinterpret_cast_1_]]{{.}}[[VAR_12_]], [[I_4_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     }
// CHECK:                   }
// CHECK:                 }
// CHECK:               }
// CHECK:             }
// CHECK:           }
// CHECK:           return [[RES_]] : memref<?x3x5x72xf16, #map>
// CHECK:         }
}

// -----


func.func @test_onnx_sqrt_ztensor_s75(%arg0: tensor<?x3x5x75xf16, #zhigh.layout<{dataLayout = "4D"}>>) -> tensor<?x3x5x75xf16, #zhigh.layout<{dataLayout = "4D"}>> {
  %0 = "onnx.Sqrt"(%arg0) : (tensor<?x3x5x75xf16, #zhigh.layout<{dataLayout = "4D"}>>) -> tensor<?x3x5x75xf16, #zhigh.layout<{dataLayout = "4D"}>>
  return %0 : tensor<?x3x5x75xf16, #zhigh.layout<{dataLayout = "4D"}>>

// mlir2FileCheck.py
// CHECK-DAG:   [[MAP_0_:#.+]] = affine_map<(d0, d1, d2, d3) -> (d0, d3 floordiv 64, d1, d2 floordiv 32, d2 mod 32, d3 mod 64)>
// CHECK-DAG:   [[MAP_1_:#.+]] = affine_map<(d0) -> (d0)>
// CHECK-DAG:   [[MAP_2_:#.+]] = affine_map<(d0) -> (d0 * 64)>
// CHECK-DAG:   [[MAP_3_:#.+]] = affine_map<(d0) -> (d0 floordiv 64)>
// CHECK-DAG:   [[MAP_4_:#.+]] = affine_map<(d0) -> (d0 * -64 + 11)>
// CHECK-DAG:   [[MAP_5_:#.+]] = affine_map<(d0) -> (d0 * -64 + 75)>
// CHECK-LABEL:  func.func @test_onnx_sqrt_ztensor_s75
// CHECK-SAME:   ([[PARAM_0_:%.+]]: memref<?x3x5x75xf16, #map>) -> memref<?x3x5x75xf16, #map> {
// CHECK-DAG:       [[CST_56_:%.+]] = arith.constant 56 : index
// CHECK-DAG:       [[CST_48_:%.+]] = arith.constant 48 : index
// CHECK-DAG:       [[CST_40_:%.+]] = arith.constant 40 : index
// CHECK-DAG:       [[CST_32_:%.+]] = arith.constant 32 : index
// CHECK-DAG:       [[CST_24_:%.+]] = arith.constant 24 : index
// CHECK-DAG:       [[CST_16_:%.+]] = arith.constant 16 : index
// CHECK-DAG:       [[VAR_cst_:%.+]] = arith.constant dense<-8.57315738E+9> : vector<4xf32>
// CHECK-DAG:       [[VAR_cst_0_:%.+]] = arith.constant dense<8.57315738E+9> : vector<4xf32>
// CHECK-DAG:       [[CST_8_:%.+]] = arith.constant 8 : index
// CHECK-DAG:       [[CST_0_:%.+]] = arith.constant 0 : index
// CHECK:           [[VAR_dim_:%.+]] = memref.dim [[PARAM_0_]], [[CST_0_]] : memref<?x3x5x75xf16, #map>
// CHECK-DAG:       [[RES_:%.+]] = memref.alloc([[VAR_dim_]]) {{.*}}: memref<?x3x5x75xf16, #map>
// CHECK-DAG:       [[VAR_reinterpret_cast_:%.+]] = memref.reinterpret_cast [[PARAM_0_]] to offset: [0], sizes: [2, 64], strides: [64, 1] : memref<?x3x5x75xf16, #map> to memref<2x64xf16>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:       [[VAR_reinterpret_cast_1_:%.+]] = memref.reinterpret_cast [[RES_]] to offset: [0], sizes: [2, 64], strides: [64, 1] : memref<?x3x5x75xf16, #map> to memref<2x64xf16>
// CHECK-DAG:       [[LOOP_0_:%.+]] = krnl.define_loops 1
// CHECK:           krnl.iterate([[LOOP_0_]]) with ([[LOOP_0_]] -> [[I_0_:%.+]] = 0 to [[MAP_1_]]([[VAR_dim_]])){
// CHECK-DAG:         [[VAR_1_:%.+]] = krnl.get_induction_var_value([[LOOP_0_]]) : (!krnl.loop) -> index
// CHECK-DAG:         [[LOOP_1_:%.+]] = krnl.define_loops 1
// CHECK:             krnl.iterate([[LOOP_1_]]) with ([[LOOP_1_]] -> [[I_1_:%.+]] = 0 to 3){
// CHECK-DAG:           [[VAR_3_:%.+]] = krnl.get_induction_var_value([[LOOP_1_]]) : (!krnl.loop) -> index
// CHECK-DAG:           [[LOOP_2_:%.+]] = krnl.define_loops 1
// CHECK:               krnl.iterate([[LOOP_2_]]) with ([[LOOP_2_]] -> [[I_2_:%.+]] = 0 to 5){
// CHECK-DAG:             [[VAR_5_:%.+]] = krnl.get_induction_var_value([[LOOP_2_]]) : (!krnl.loop) -> index
// CHECK-DAG:             [[LOOP_3_:%.+]] = krnl.define_loops 1
// CHECK:                 krnl.iterate([[LOOP_3_]]) with ([[LOOP_3_]] -> [[I_3_:%.+]] = 0 to 2){
// CHECK:                   [[VAR_7_:%.+]] = krnl.get_induction_var_value([[LOOP_3_]]) : (!krnl.loop) -> index
// CHECK:                   [[VAR_8_:%.+]] = affine.apply [[MAP_2_]]([[VAR_7_]])
// CHECK:                   [[VAR_9_:%.+]] = krnl.get_linear_offset_index [[PARAM_0_]] at {{.}}[[VAR_1_]], [[VAR_3_]], [[VAR_5_]], [[VAR_8_]]{{.}} : memref<?x3x5x75xf16, #map>
// CHECK-DAG:               [[VAR_10_:%.+]] = affine.apply [[MAP_3_]]([[VAR_9_]])
// CHECK-DAG:               [[VAR_11_:%.+]] = krnl.get_linear_offset_index [[RES_]] at {{.}}[[VAR_1_]], [[VAR_3_]], [[VAR_5_]], [[VAR_8_]]{{.}} : memref<?x3x5x75xf16, #map>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:               [[VAR_12_:%.+]] = affine.apply [[MAP_3_]]([[VAR_11_]])
// CHECK-DAG:               [[VAR_13_:%.+]] = affine.apply [[MAP_4_]]([[VAR_7_]])
// CHECK:                   [[VAR_14_:%.+]] = arith.cmpi sge, [[VAR_13_]], [[CST_0_]] : index
// CHECK:                   scf.if [[VAR_14_]] {
// CHECK:                     [[LOAD_VAR_reinterpret_cast_MEM_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_10_]], [[CST_0_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[VAR_output1_:%.+]], [[VAR_output2_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:                 [[VAR_16_:%.+]] = math.sqrt [[VAR_output1_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_17_:%.+]] = math.sqrt [[VAR_output2_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_18_:%.+]] = arith.minnumf [[VAR_16_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_19_:%.+]] = arith.minnumf [[VAR_17_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_20_:%.+]] = arith.maxnumf [[VAR_18_]], [[VAR_cst_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_21_:%.+]] = arith.maxnumf [[VAR_19_]], [[VAR_cst_]] : vector<4xf32>
// CHECK:                     [[VAR_22_:%.+]] = "zlow.vec_f32_to_dlf16"([[VAR_20_]], [[VAR_21_]]) : (vector<4xf32>, vector<4xf32>) -> vector<8xf16>
// CHECK:                     vector.store [[VAR_22_]], [[VAR_reinterpret_cast_1_]]{{.}}[[VAR_12_]], [[CST_0_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[LOAD_VAR_reinterpret_cast_MEM_1_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_10_]], [[CST_8_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[VAR_output1_2_:%.+]], [[VAR_output2_3_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_1_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:                 [[VAR_24_:%.+]] = math.sqrt [[VAR_output1_2_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_25_:%.+]] = math.sqrt [[VAR_output2_3_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_26_:%.+]] = arith.minnumf [[VAR_24_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_27_:%.+]] = arith.minnumf [[VAR_25_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_28_:%.+]] = arith.maxnumf [[VAR_26_]], [[VAR_cst_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_29_:%.+]] = arith.maxnumf [[VAR_27_]], [[VAR_cst_]] : vector<4xf32>
// CHECK:                     [[VAR_30_:%.+]] = "zlow.vec_f32_to_dlf16"([[VAR_28_]], [[VAR_29_]]) : (vector<4xf32>, vector<4xf32>) -> vector<8xf16>
// CHECK:                     vector.store [[VAR_30_]], [[VAR_reinterpret_cast_1_]]{{.}}[[VAR_12_]], [[CST_8_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[LOAD_VAR_reinterpret_cast_MEM_2_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_10_]], [[CST_16_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[VAR_output1_4_:%.+]], [[VAR_output2_5_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_2_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:                 [[VAR_32_:%.+]] = math.sqrt [[VAR_output1_4_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_33_:%.+]] = math.sqrt [[VAR_output2_5_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_34_:%.+]] = arith.minnumf [[VAR_32_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_35_:%.+]] = arith.minnumf [[VAR_33_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_36_:%.+]] = arith.maxnumf [[VAR_34_]], [[VAR_cst_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_37_:%.+]] = arith.maxnumf [[VAR_35_]], [[VAR_cst_]] : vector<4xf32>
// CHECK:                     [[VAR_38_:%.+]] = "zlow.vec_f32_to_dlf16"([[VAR_36_]], [[VAR_37_]]) : (vector<4xf32>, vector<4xf32>) -> vector<8xf16>
// CHECK:                     vector.store [[VAR_38_]], [[VAR_reinterpret_cast_1_]]{{.}}[[VAR_12_]], [[CST_16_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[LOAD_VAR_reinterpret_cast_MEM_3_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_10_]], [[CST_24_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[VAR_output1_6_:%.+]], [[VAR_output2_7_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_3_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:                 [[VAR_40_:%.+]] = math.sqrt [[VAR_output1_6_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_41_:%.+]] = math.sqrt [[VAR_output2_7_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_42_:%.+]] = arith.minnumf [[VAR_40_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_43_:%.+]] = arith.minnumf [[VAR_41_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_44_:%.+]] = arith.maxnumf [[VAR_42_]], [[VAR_cst_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_45_:%.+]] = arith.maxnumf [[VAR_43_]], [[VAR_cst_]] : vector<4xf32>
// CHECK:                     [[VAR_46_:%.+]] = "zlow.vec_f32_to_dlf16"([[VAR_44_]], [[VAR_45_]]) : (vector<4xf32>, vector<4xf32>) -> vector<8xf16>
// CHECK:                     vector.store [[VAR_46_]], [[VAR_reinterpret_cast_1_]]{{.}}[[VAR_12_]], [[CST_24_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[LOAD_VAR_reinterpret_cast_MEM_4_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_10_]], [[CST_32_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[VAR_output1_8_:%.+]], [[VAR_output2_9_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_4_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:                 [[VAR_48_:%.+]] = math.sqrt [[VAR_output1_8_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_49_:%.+]] = math.sqrt [[VAR_output2_9_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_50_:%.+]] = arith.minnumf [[VAR_48_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_51_:%.+]] = arith.minnumf [[VAR_49_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_52_:%.+]] = arith.maxnumf [[VAR_50_]], [[VAR_cst_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_53_:%.+]] = arith.maxnumf [[VAR_51_]], [[VAR_cst_]] : vector<4xf32>
// CHECK:                     [[VAR_54_:%.+]] = "zlow.vec_f32_to_dlf16"([[VAR_52_]], [[VAR_53_]]) : (vector<4xf32>, vector<4xf32>) -> vector<8xf16>
// CHECK:                     vector.store [[VAR_54_]], [[VAR_reinterpret_cast_1_]]{{.}}[[VAR_12_]], [[CST_32_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[LOAD_VAR_reinterpret_cast_MEM_5_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_10_]], [[CST_40_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[VAR_output1_10_:%.+]], [[VAR_output2_11_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_5_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:                 [[VAR_56_:%.+]] = math.sqrt [[VAR_output1_10_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_57_:%.+]] = math.sqrt [[VAR_output2_11_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_58_:%.+]] = arith.minnumf [[VAR_56_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_59_:%.+]] = arith.minnumf [[VAR_57_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_60_:%.+]] = arith.maxnumf [[VAR_58_]], [[VAR_cst_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_61_:%.+]] = arith.maxnumf [[VAR_59_]], [[VAR_cst_]] : vector<4xf32>
// CHECK:                     [[VAR_62_:%.+]] = "zlow.vec_f32_to_dlf16"([[VAR_60_]], [[VAR_61_]]) : (vector<4xf32>, vector<4xf32>) -> vector<8xf16>
// CHECK:                     vector.store [[VAR_62_]], [[VAR_reinterpret_cast_1_]]{{.}}[[VAR_12_]], [[CST_40_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[LOAD_VAR_reinterpret_cast_MEM_6_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_10_]], [[CST_48_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[VAR_output1_12_:%.+]], [[VAR_output2_13_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_6_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:                 [[VAR_64_:%.+]] = math.sqrt [[VAR_output1_12_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_65_:%.+]] = math.sqrt [[VAR_output2_13_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_66_:%.+]] = arith.minnumf [[VAR_64_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_67_:%.+]] = arith.minnumf [[VAR_65_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_68_:%.+]] = arith.maxnumf [[VAR_66_]], [[VAR_cst_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_69_:%.+]] = arith.maxnumf [[VAR_67_]], [[VAR_cst_]] : vector<4xf32>
// CHECK:                     [[VAR_70_:%.+]] = "zlow.vec_f32_to_dlf16"([[VAR_68_]], [[VAR_69_]]) : (vector<4xf32>, vector<4xf32>) -> vector<8xf16>
// CHECK:                     vector.store [[VAR_70_]], [[VAR_reinterpret_cast_1_]]{{.}}[[VAR_12_]], [[CST_48_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[LOAD_VAR_reinterpret_cast_MEM_7_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_10_]], [[CST_56_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[VAR_output1_14_:%.+]], [[VAR_output2_15_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_7_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:                 [[VAR_72_:%.+]] = math.sqrt [[VAR_output1_14_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_73_:%.+]] = math.sqrt [[VAR_output2_15_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_74_:%.+]] = arith.minnumf [[VAR_72_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_75_:%.+]] = arith.minnumf [[VAR_73_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_76_:%.+]] = arith.maxnumf [[VAR_74_]], [[VAR_cst_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_77_:%.+]] = arith.maxnumf [[VAR_75_]], [[VAR_cst_]] : vector<4xf32>
// CHECK:                     [[VAR_78_:%.+]] = "zlow.vec_f32_to_dlf16"([[VAR_76_]], [[VAR_77_]]) : (vector<4xf32>, vector<4xf32>) -> vector<8xf16>
// CHECK:                     vector.store [[VAR_78_]], [[VAR_reinterpret_cast_1_]]{{.}}[[VAR_12_]], [[CST_56_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                   } else {
// CHECK:                     [[LOAD_VAR_reinterpret_cast_MEM_8_:%.+]] = affine.apply [[MAP_5_]]([[VAR_7_]])
// CHECK:                     scf.for [[I_4_:%.+]] = [[CST_0_]] to [[LOAD_VAR_reinterpret_cast_MEM_8_]] step [[CST_8_]] {
// CHECK:                       [[LOAD_VAR_reinterpret_cast_MEM_9_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_10_]], [[I_4_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                       [[VAR_output1_1_:%.+]], [[VAR_output2_1_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_9_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:                   [[VAR_17_1_:%.+]] = math.sqrt [[VAR_output1_1_]] : vector<4xf32>
// CHECK-DAG:                   [[VAR_18_1_:%.+]] = math.sqrt [[VAR_output2_1_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                   [[VAR_19_1_:%.+]] = arith.minnumf [[VAR_17_1_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-DAG:                   [[VAR_20_1_:%.+]] = arith.minnumf [[VAR_18_1_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                   [[VAR_21_1_:%.+]] = arith.maxnumf [[VAR_19_1_]], [[VAR_cst_]] : vector<4xf32>
// CHECK-DAG:                   [[VAR_22_1_:%.+]] = arith.maxnumf [[VAR_20_1_]], [[VAR_cst_]] : vector<4xf32>
// CHECK:                       [[LOAD_VAR_reinterpret_cast_MEM_1_:%.+]] = "zlow.vec_f32_to_dlf16"([[VAR_21_1_]], [[VAR_22_1_]]) : (vector<4xf32>, vector<4xf32>) -> vector<8xf16>
// CHECK:                       vector.store [[LOAD_VAR_reinterpret_cast_MEM_1_]], [[VAR_reinterpret_cast_1_]]{{.}}[[VAR_12_]], [[I_4_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     }
// CHECK:                   }
// CHECK:                 }
// CHECK:               }
// CHECK:             }
// CHECK:           }
// CHECK:           return [[RES_]] : memref<?x3x5x75xf16, #map>
// CHECK:         }
}

// -----

// Test doing broadcasting binary element-wise computation directly on zTensor.
// All input/output stick

func.func @test_onnx_add_ztensor_sss(%arg0: tensor<?x3x5x7xf16, #zhigh.layout<{dataLayout = "4D"}>>, %arg1: tensor<?x3x5x1xf16, #zhigh.layout<{dataLayout = "4D"}>>) -> tensor<?x3x5x7xf16, #zhigh.layout<{dataLayout = "4D"}>> {
  %0 = "onnx.Add"(%arg0, %arg1) : (tensor<?x3x5x7xf16, #zhigh.layout<{dataLayout = "4D"}>>, tensor<?x3x5x1xf16, #zhigh.layout<{dataLayout = "4D"}>>) -> tensor<?x3x5x7xf16, #zhigh.layout<{dataLayout = "4D"}>>
  return %0 : tensor<?x3x5x7xf16, #zhigh.layout<{dataLayout = "4D"}>>

// mlir2FileCheck.py
// CHECK-DAG:   [[MAP_0_:#.+]] = affine_map<(d0, d1, d2, d3) -> (d0, d3 floordiv 64, d1, d2 floordiv 32, d2 mod 32, d3 mod 64)>
// CHECK-DAG:   [[MAP_1_:#.+]] = affine_map<()[s0, s1] -> (s1, s0)>
// CHECK-DAG:   [[MAP_2_:#.+]] = affine_map<(d0) -> (d0 * 64)>
// CHECK-DAG:   [[MAP_3_:#.+]] = affine_map<(d0) -> (d0 floordiv 64)>
// CHECK-DAG:   [[MAP_4_:#.+]] = affine_map<(d0) -> (d0 mod 64)>
// CHECK-DAG:   [[MAP_5_:#.+]] = affine_map<(d0) -> (d0 * -64 + 7)>
// CHECK-LABEL:  func.func @test_onnx_add_ztensor_sss
// CHECK-SAME:   ([[PARAM_0_:%.+]]: memref<?x3x5x7xf16, #map>, [[PARAM_1_:%.+]]: memref<?x3x5x1xf16, #map>) -> memref<?x3x5x7xf16, #map> {
// CHECK-DAG:       [[VAR_cst_:%.+]] = arith.constant dense<-8.57315738E+9> : vector<4xf32>
// CHECK-DAG:       [[VAR_cst_0_:%.+]] = arith.constant dense<8.57315738E+9> : vector<4xf32>
// CHECK-DAG:       [[CST_8_:%.+]] = arith.constant 8 : index
// CHECK-DAG:       [[CST_0_:%.+]] = arith.constant 0 : index
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:       [[VAR_dim_:%.+]] = memref.dim [[PARAM_0_]], [[CST_0_]] : memref<?x3x5x7xf16, #map>
// CHECK-DAG:       [[VAR_dim_1_:%.+]] = memref.dim [[PARAM_1_]], [[CST_0_]] : memref<?x3x5x1xf16, #map>
// CHECK:           [[VAR_0_:%.+]] = affine.max [[MAP_1_]](){{.}}[[VAR_dim_]], [[VAR_dim_1_]]{{.}}
// CHECK-DAG:       [[RES_:%.+]] = memref.alloc([[VAR_0_]]) {{.*}}: memref<?x3x5x7xf16, #map>
// CHECK-DAG:       [[VAR_reinterpret_cast_:%.+]] = memref.reinterpret_cast [[PARAM_0_]] to offset: [0], sizes: [2, 64], strides: [64, 1] : memref<?x3x5x7xf16, #map> to memref<2x64xf16>
// CHECK-DAG:       [[VAR_reinterpret_cast_2_:%.+]] = memref.reinterpret_cast [[PARAM_1_]] to offset: [0], sizes: [2, 64], strides: [64, 1] : memref<?x3x5x1xf16, #map> to memref<2x64xf16>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:       [[VAR_reinterpret_cast_3_:%.+]] = memref.reinterpret_cast [[RES_]] to offset: [0], sizes: [2, 64], strides: [64, 1] : memref<?x3x5x7xf16, #map> to memref<2x64xf16>
// CHECK-DAG:       [[LOOP_0_:%.+]] = krnl.define_loops 1
// CHECK:           krnl.iterate([[LOOP_0_]]) with ([[LOOP_0_]] -> [[I_0_:%.+]] = 0 to [[VAR_0_]]){
// CHECK-DAG:         [[VAR_2_:%.+]] = krnl.get_induction_var_value([[LOOP_0_]]) : (!krnl.loop) -> index
// CHECK-DAG:         [[LOOP_1_:%.+]] = krnl.define_loops 1
// CHECK:             krnl.iterate([[LOOP_1_]]) with ([[LOOP_1_]] -> [[I_1_:%.+]] = 0 to 3){
// CHECK-DAG:           [[VAR_4_:%.+]] = krnl.get_induction_var_value([[LOOP_1_]]) : (!krnl.loop) -> index
// CHECK-DAG:           [[LOOP_2_:%.+]] = krnl.define_loops 1
// CHECK:               krnl.iterate([[LOOP_2_]]) with ([[LOOP_2_]] -> [[I_2_:%.+]] = 0 to 5){
// CHECK-DAG:             [[VAR_6_:%.+]] = krnl.get_induction_var_value([[LOOP_2_]]) : (!krnl.loop) -> index
// CHECK-DAG:             [[LOOP_3_:%.+]] = krnl.define_loops 1
// CHECK:                 krnl.iterate([[LOOP_3_]]) with ([[LOOP_3_]] -> [[I_3_:%.+]] = 0 to 1){
// CHECK:                   [[VAR_8_:%.+]] = krnl.get_induction_var_value([[LOOP_3_]]) : (!krnl.loop) -> index
// CHECK:                   [[VAR_9_:%.+]] = affine.apply [[MAP_2_]]([[VAR_8_]])
// CHECK:                   [[VAR_10_:%.+]] = krnl.get_linear_offset_index [[PARAM_0_]] at {{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_9_]]{{.}} : memref<?x3x5x7xf16, #map>
// CHECK-DAG:               [[VAR_11_:%.+]] = affine.apply [[MAP_3_]]([[VAR_10_]])
// CHECK-DAG:               [[VAR_12_:%.+]] = krnl.get_linear_offset_index [[PARAM_1_]] at {{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[CST_0_]]{{.}} : memref<?x3x5x1xf16, #map>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:               [[VAR_13_:%.+]] = affine.apply [[MAP_3_]]([[VAR_12_]])
// CHECK-DAG:               [[VAR_14_:%.+]] = affine.apply [[MAP_4_]]([[VAR_12_]])
// CHECK:                   [[LOAD_VAR_reinterpret_cast_2_MEM_:%.+]] = krnl.load [[VAR_reinterpret_cast_2_]]{{.}}[[VAR_13_]], [[VAR_14_]]{{.}} : memref<2x64xf16>
// CHECK:                   [[VAR_16_:%.+]] = vector.broadcast [[LOAD_VAR_reinterpret_cast_2_MEM_]] : f16 to vector<8xf16>
// CHECK:                   [[VAR_output1_:%.+]], [[VAR_output2_:%.+]] = "zlow.vec_dlf16_to_f32"([[VAR_16_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK:                   [[VAR_17_:%.+]] = krnl.get_linear_offset_index [[RES_]] at {{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_9_]]{{.}} : memref<?x3x5x7xf16, #map>
// CHECK-DAG:               [[VAR_18_:%.+]] = affine.apply [[MAP_3_]]([[VAR_17_]])
// CHECK-DAG:               [[VAR_19_:%.+]] = affine.apply [[MAP_5_]]([[VAR_8_]])
// CHECK:                   scf.for [[I_4_:%.+]] = [[CST_0_]] to [[VAR_19_]] step [[CST_8_]] {
// CHECK:                     [[LOAD_VAR_reinterpret_cast_MEM_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_11_]], [[I_4_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[VAR_output1_4_:%.+]], [[VAR_output2_5_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:                 [[VAR_21_:%.+]] = arith.addf [[VAR_output1_4_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_22_:%.+]] = arith.addf [[VAR_output2_5_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_23_:%.+]] = arith.minnumf [[VAR_21_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_24_:%.+]] = arith.minnumf [[VAR_22_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_25_:%.+]] = arith.maxnumf [[VAR_23_]], [[VAR_cst_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_26_:%.+]] = arith.maxnumf [[VAR_24_]], [[VAR_cst_]] : vector<4xf32>
// CHECK:                     [[VAR_27_:%.+]] = "zlow.vec_f32_to_dlf16"([[VAR_25_]], [[VAR_26_]]) : (vector<4xf32>, vector<4xf32>) -> vector<8xf16>
// CHECK:                     vector.store [[VAR_27_]], [[VAR_reinterpret_cast_3_]]{{.}}[[VAR_18_]], [[I_4_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                   }
// CHECK:                 }
// CHECK:               }
// CHECK:             }
// CHECK:           }
// CHECK:           return [[RES_]] : memref<?x3x5x7xf16, #map>
// CHECK:         }
}

// -----

// Same; normal / stick inputs, stick output.

func.func @test_onnx_sub_ztensor_nss(%arg0: tensor<?x3x5x7xf32>, %arg1: tensor<?x3x5x1xf16, #zhigh.layout<{dataLayout = "4D"}>>) -> tensor<?x3x5x7xf16, #zhigh.layout<{dataLayout = "4D"}>> {
  %0 = "onnx.Sub"(%arg0, %arg1) : (tensor<?x3x5x7xf32>, tensor<?x3x5x1xf16, #zhigh.layout<{dataLayout = "4D"}>>) -> tensor<?x3x5x7xf16, #zhigh.layout<{dataLayout = "4D"}>>
  return %0 : tensor<?x3x5x7xf16, #zhigh.layout<{dataLayout = "4D"}>>

// mlir2FileCheck.py
// CHECK-DAG:   [[MAP_0_:#.+]] = affine_map<(d0, d1, d2, d3) -> (d0, d3 floordiv 64, d1, d2 floordiv 32, d2 mod 32, d3 mod 64)>
// CHECK-DAG:   [[MAP_1_:#.+]] = affine_map<()[s0, s1] -> (s1, s0)>
// CHECK-DAG:   [[MAP_2_:#.+]] = affine_map<(d0) -> (d0 * 64)>
// CHECK-DAG:   [[MAP_3_:#.+]] = affine_map<(d0) -> (d0 floordiv 64)>
// CHECK-DAG:   [[MAP_4_:#.+]] = affine_map<(d0) -> (d0 mod 64)>
// CHECK-DAG:   [[MAP_5_:#.+]] = affine_map<(d0) -> (d0 * -64 + 7)>
// CHECK-DAG:   [[MAP_6_:#.+]] = affine_map<(d0, d1) -> (d0 + d1 * 64)>
// CHECK-LABEL:  func.func @test_onnx_sub_ztensor_nss
// CHECK-SAME:   ([[PARAM_0_:%.+]]: memref<?x3x5x7xf32>, [[PARAM_1_:%.+]]: memref<?x3x5x1xf16, #map>) -> memref<?x3x5x7xf16, #map> {
// CHECK-DAG:       [[VAR_cst_:%.+]] = arith.constant dense<-8.57315738E+9> : vector<4xf32>
// CHECK-DAG:       [[VAR_cst_0_:%.+]] = arith.constant dense<8.57315738E+9> : vector<4xf32>
// CHECK-DAG:       [[CST_4_:%.+]] = arith.constant 4 : index
// CHECK-DAG:       [[CST_8_:%.+]] = arith.constant 8 : index
// CHECK-DAG:       [[CST_0_:%.+]] = arith.constant 0 : index
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:       [[VAR_dim_:%.+]] = memref.dim [[PARAM_0_]], [[CST_0_]] : memref<?x3x5x7xf32>
// CHECK-DAG:       [[VAR_dim_1_:%.+]] = memref.dim [[PARAM_1_]], [[CST_0_]] : memref<?x3x5x1xf16, #map>
// CHECK:           [[VAR_0_:%.+]] = affine.max [[MAP_1_]](){{.}}[[VAR_dim_]], [[VAR_dim_1_]]{{.}}
// CHECK-DAG:       [[RES_:%.+]] = memref.alloc([[VAR_0_]]) {{.*}}: memref<?x3x5x7xf16, #map>
// CHECK-DAG:       [[VAR_reinterpret_cast_:%.+]] = memref.reinterpret_cast [[PARAM_1_]] to offset: [0], sizes: [2, 64], strides: [64, 1] : memref<?x3x5x1xf16, #map> to memref<2x64xf16>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:       [[VAR_reinterpret_cast_2_:%.+]] = memref.reinterpret_cast [[RES_]] to offset: [0], sizes: [2, 64], strides: [64, 1] : memref<?x3x5x7xf16, #map> to memref<2x64xf16>
// CHECK-DAG:       [[LOOP_0_:%.+]] = krnl.define_loops 1
// CHECK:           krnl.iterate([[LOOP_0_]]) with ([[LOOP_0_]] -> [[I_0_:%.+]] = 0 to [[VAR_0_]]){
// CHECK-DAG:         [[VAR_2_:%.+]] = krnl.get_induction_var_value([[LOOP_0_]]) : (!krnl.loop) -> index
// CHECK-DAG:         [[LOOP_1_:%.+]] = krnl.define_loops 1
// CHECK:             krnl.iterate([[LOOP_1_]]) with ([[LOOP_1_]] -> [[I_1_:%.+]] = 0 to 3){
// CHECK-DAG:           [[VAR_4_:%.+]] = krnl.get_induction_var_value([[LOOP_1_]]) : (!krnl.loop) -> index
// CHECK-DAG:           [[LOOP_2_:%.+]] = krnl.define_loops 1
// CHECK:               krnl.iterate([[LOOP_2_]]) with ([[LOOP_2_]] -> [[I_2_:%.+]] = 0 to 5){
// CHECK-DAG:             [[VAR_6_:%.+]] = krnl.get_induction_var_value([[LOOP_2_]]) : (!krnl.loop) -> index
// CHECK-DAG:             [[LOOP_3_:%.+]] = krnl.define_loops 1
// CHECK:                 krnl.iterate([[LOOP_3_]]) with ([[LOOP_3_]] -> [[I_3_:%.+]] = 0 to 1){
// CHECK:                   [[VAR_8_:%.+]] = krnl.get_induction_var_value([[LOOP_3_]]) : (!krnl.loop) -> index
// CHECK-DAG:               [[VAR_9_:%.+]] = affine.apply [[MAP_2_]]([[VAR_8_]])
// CHECK-DAG:               [[VAR_10_:%.+]] = krnl.get_linear_offset_index [[PARAM_1_]] at {{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[CST_0_]]{{.}} : memref<?x3x5x1xf16, #map>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:               [[VAR_11_:%.+]] = affine.apply [[MAP_3_]]([[VAR_10_]])
// CHECK-DAG:               [[VAR_12_:%.+]] = affine.apply [[MAP_4_]]([[VAR_10_]])
// CHECK:                   [[LOAD_VAR_reinterpret_cast_MEM_:%.+]] = krnl.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_11_]], [[VAR_12_]]{{.}} : memref<2x64xf16>
// CHECK:                   [[VAR_14_:%.+]] = vector.broadcast [[LOAD_VAR_reinterpret_cast_MEM_]] : f16 to vector<8xf16>
// CHECK:                   [[VAR_output1_:%.+]], [[VAR_output2_:%.+]] = "zlow.vec_dlf16_to_f32"([[VAR_14_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK:                   [[VAR_15_:%.+]] = krnl.get_linear_offset_index [[RES_]] at {{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_9_]]{{.}} : memref<?x3x5x7xf16, #map>
// CHECK-DAG:               [[VAR_16_:%.+]] = affine.apply [[MAP_3_]]([[VAR_15_]])
// CHECK-DAG:               [[VAR_17_:%.+]] = affine.apply [[MAP_5_]]([[VAR_8_]])
// CHECK:                   scf.for [[I_4_:%.+]] = [[CST_0_]] to [[VAR_17_]] step [[CST_8_]] {
// CHECK:                     [[VAR_18_:%.+]] = affine.apply [[MAP_6_]]([[I_4_]], [[VAR_8_]])
// CHECK-DAG:                 [[LOAD_PARAM_0_MEM_:%.+]] = vector.load [[PARAM_0_]]{{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_18_]]{{.}} : memref<?x3x5x7xf32>, vector<4xf32>
// CHECK-DAG:                 [[VAR_20_:%.+]] = arith.addi [[VAR_18_]], [[CST_4_]] : index
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[LOAD_PARAM_0_MEM_1_:%.+]] = vector.load [[PARAM_0_]]{{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_20_]]{{.}} : memref<?x3x5x7xf32>, vector<4xf32>
// CHECK-DAG:                 [[VAR_22_:%.+]] = arith.subf [[LOAD_PARAM_0_MEM_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_23_:%.+]] = arith.subf [[LOAD_PARAM_0_MEM_1_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_24_:%.+]] = arith.minnumf [[VAR_22_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_25_:%.+]] = arith.minnumf [[VAR_23_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_26_:%.+]] = arith.maxnumf [[VAR_24_]], [[VAR_cst_]] : vector<4xf32>
// CHECK:                     [[VAR_27_:%.+]] = arith.maxnumf [[VAR_25_]], [[VAR_cst_]] : vector<4xf32>
// CHECK:                     [[VAR_28_:%.+]] = "zlow.vec_f32_to_dlf16"([[VAR_26_]], [[VAR_27_]]) : (vector<4xf32>, vector<4xf32>) -> vector<8xf16>
// CHECK:                     vector.store [[VAR_28_]], [[VAR_reinterpret_cast_2_]]{{.}}[[VAR_16_]], [[I_4_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                   }
// CHECK:                 }
// CHECK:               }
// CHECK:             }
// CHECK:           }
// CHECK:           return [[RES_]] : memref<?x3x5x7xf16, #map>
// CHECK:         }
}

// -----

// Same; stick / normal inputs, stick output.

func.func @test_onnx_mul_ztensor_sns(%arg0: tensor<?x3x5x7xf16, #zhigh.layout<{dataLayout = "4D"}>>, %arg1: tensor<?x3x5x1xf32>) -> tensor<?x3x5x7xf16, #zhigh.layout<{dataLayout = "4D"}>> {
  %0 = "onnx.Mul"(%arg0, %arg1) : (tensor<?x3x5x7xf16, #zhigh.layout<{dataLayout = "4D"}>>, tensor<?x3x5x1xf32>) -> tensor<?x3x5x7xf16, #zhigh.layout<{dataLayout = "4D"}>>
  return %0 : tensor<?x3x5x7xf16, #zhigh.layout<{dataLayout = "4D"}>>

// mlir2FileCheck.py
// CHECK-DAG:   [[MAP_0_:#.+]] = affine_map<(d0, d1, d2, d3) -> (d0, d3 floordiv 64, d1, d2 floordiv 32, d2 mod 32, d3 mod 64)>
// CHECK-DAG:   [[MAP_1_:#.+]] = affine_map<()[s0, s1] -> (s1, s0)>
// CHECK-DAG:   [[MAP_2_:#.+]] = affine_map<(d0) -> (d0 * 64)>
// CHECK-DAG:   [[MAP_3_:#.+]] = affine_map<(d0) -> (d0 floordiv 64)>
// CHECK-DAG:   [[MAP_4_:#.+]] = affine_map<(d0) -> (d0 * -64 + 7)>
// CHECK-LABEL:  func.func @test_onnx_mul_ztensor_sns
// CHECK-SAME:   ([[PARAM_0_:%.+]]: memref<?x3x5x7xf16, #map>, [[PARAM_1_:%.+]]: memref<?x3x5x1xf32>) -> memref<?x3x5x7xf16, #map> {
// CHECK-DAG:       [[VAR_cst_:%.+]] = arith.constant dense<-8.57315738E+9> : vector<4xf32>
// CHECK-DAG:       [[VAR_cst_0_:%.+]] = arith.constant dense<8.57315738E+9> : vector<4xf32>
// CHECK-DAG:       [[CST_8_:%.+]] = arith.constant 8 : index
// CHECK-DAG:       [[CST_0_:%.+]] = arith.constant 0 : index
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:       [[VAR_dim_:%.+]] = memref.dim [[PARAM_0_]], [[CST_0_]] : memref<?x3x5x7xf16, #map>
// CHECK-DAG:       [[VAR_dim_1_:%.+]] = memref.dim [[PARAM_1_]], [[CST_0_]] : memref<?x3x5x1xf32>
// CHECK:           [[VAR_0_:%.+]] = affine.max [[MAP_1_]](){{.}}[[VAR_dim_]], [[VAR_dim_]]_1]
// CHECK-DAG:       [[RES_:%.+]] = memref.alloc([[VAR_0_]]) {{.*}}: memref<?x3x5x7xf16, #map>
// CHECK-DAG:       [[VAR_reinterpret_cast_:%.+]] = memref.reinterpret_cast [[PARAM_0_]] to offset: [0], sizes: [2, 64], strides: [64, 1] : memref<?x3x5x7xf16, #map> to memref<2x64xf16>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:       [[VAR_reinterpret_cast_2_:%.+]] = memref.reinterpret_cast [[RES_]] to offset: [0], sizes: [2, 64], strides: [64, 1] : memref<?x3x5x7xf16, #map> to memref<2x64xf16>
// CHECK-DAG:       [[LOOP_0_:%.+]] = krnl.define_loops 1
// CHECK:           krnl.iterate([[LOOP_0_]]) with ([[LOOP_0_]] -> [[I_0_:%.+]] = 0 to [[VAR_0_]]){
// CHECK-DAG:         [[VAR_2_:%.+]] = krnl.get_induction_var_value([[LOOP_0_]]) : (!krnl.loop) -> index
// CHECK-DAG:         [[LOOP_1_:%.+]] = krnl.define_loops 1
// CHECK:             krnl.iterate([[LOOP_1_]]) with ([[LOOP_1_]] -> [[I_1_:%.+]] = 0 to 3){
// CHECK-DAG:           [[VAR_4_:%.+]] = krnl.get_induction_var_value([[LOOP_1_]]) : (!krnl.loop) -> index
// CHECK-DAG:           [[LOOP_2_:%.+]] = krnl.define_loops 1
// CHECK:               krnl.iterate([[LOOP_2_]]) with ([[LOOP_2_]] -> [[I_2_:%.+]] = 0 to 5){
// CHECK-DAG:             [[VAR_6_:%.+]] = krnl.get_induction_var_value([[LOOP_2_]]) : (!krnl.loop) -> index
// CHECK-DAG:             [[LOOP_3_:%.+]] = krnl.define_loops 1
// CHECK:                 krnl.iterate([[LOOP_3_]]) with ([[LOOP_3_]] -> [[I_3_:%.+]] = 0 to 1){
// CHECK:                   [[VAR_8_:%.+]] = krnl.get_induction_var_value([[LOOP_3_]]) : (!krnl.loop) -> index
// CHECK:                   [[VAR_9_:%.+]] = affine.apply [[MAP_2_]]([[VAR_8_]])
// CHECK:                   [[VAR_10_:%.+]] = krnl.get_linear_offset_index [[PARAM_0_]] at {{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_9_]]{{.}} : memref<?x3x5x7xf16, #map>
// CHECK-DAG:               [[VAR_11_:%.+]] = affine.apply [[MAP_3_]]([[VAR_10_]])
// CHECK-DAG:               [[LOAD_PARAM_1_MEM_:%.+]] = krnl.load [[PARAM_1_]]{{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[CST_0_]]{{.}} : memref<?x3x5x1xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:               [[VAR_13_:%.+]] = vector.broadcast [[LOAD_PARAM_1_MEM_]] : f32 to vector<4xf32>
// CHECK-DAG:               [[VAR_14_:%.+]] = krnl.get_linear_offset_index [[RES_]] at {{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_9_]]{{.}} : memref<?x3x5x7xf16, #map>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:               [[VAR_15_:%.+]] = affine.apply [[MAP_3_]]([[VAR_14_]])
// CHECK-DAG:               [[VAR_16_:%.+]] = affine.apply [[MAP_4_]]([[VAR_8_]])
// CHECK:                   scf.for [[I_4_:%.+]] = [[CST_0_]] to [[VAR_16_]] step [[CST_8_]] {
// CHECK:                     [[LOAD_VAR_reinterpret_cast_MEM_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_11_]], [[I_4_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[VAR_output1_:%.+]], [[VAR_output2_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:                 [[VAR_18_:%.+]] = arith.mulf [[VAR_output1_]], [[VAR_13_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_19_:%.+]] = arith.mulf [[VAR_output2_]], [[VAR_13_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_20_:%.+]] = arith.minnumf [[VAR_18_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_21_:%.+]] = arith.minnumf [[VAR_19_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_22_:%.+]] = arith.maxnumf [[VAR_20_]], [[VAR_cst_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_23_:%.+]] = arith.maxnumf [[VAR_21_]], [[VAR_cst_]] : vector<4xf32>
// CHECK:                     [[VAR_24_:%.+]] = "zlow.vec_f32_to_dlf16"([[VAR_22_]], [[VAR_23_]]) : (vector<4xf32>, vector<4xf32>) -> vector<8xf16>
// CHECK:                     vector.store [[VAR_24_]], [[VAR_reinterpret_cast_2_]]{{.}}[[VAR_15_]], [[I_4_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                   }
// CHECK:                 }
// CHECK:               }
// CHECK:             }
// CHECK:           }
// CHECK:           return [[RES_]] : memref<?x3x5x7xf16, #map>
// CHECK:         }
}

// -----

// Same; stick / stick inputs, normal output.

func.func @test_onnx_div_ztensor_ssn(%arg0: tensor<?x3x5x7xf16, #zhigh.layout<{dataLayout = "4D"}>>, %arg1: tensor<?x3x5x1xf16, #zhigh.layout<{dataLayout = "4D"}>>) -> tensor<?x3x5x7xf32> {
  %0 = "onnx.Div"(%arg0, %arg1) : (tensor<?x3x5x7xf16, #zhigh.layout<{dataLayout = "4D"}>>, tensor<?x3x5x1xf16, #zhigh.layout<{dataLayout = "4D"}>>) -> tensor<?x3x5x7xf32>
  return %0 : tensor<?x3x5x7xf32>

// mlir2FileCheck.py
// CHECK-DAG:   [[MAP_0_:#.+]] = affine_map<(d0, d1, d2, d3) -> (d0, d3 floordiv 64, d1, d2 floordiv 32, d2 mod 32, d3 mod 64)>
// CHECK-DAG:   [[MAP_1_:#.+]] = affine_map<()[s0, s1] -> (s1, s0)>
// CHECK-DAG:   [[MAP_2_:#.+]] = affine_map<(d0) -> (d0 * 64)>
// CHECK-DAG:   [[MAP_3_:#.+]] = affine_map<(d0) -> (d0 floordiv 64)>
// CHECK-DAG:   [[MAP_4_:#.+]] = affine_map<(d0) -> (d0 mod 64)>
// CHECK-DAG:   [[MAP_5_:#.+]] = affine_map<(d0) -> (d0 * -64)>
// CHECK-LABEL:  func.func @test_onnx_div_ztensor_ssn
// CHECK-SAME:   ([[PARAM_0_:%.+]]: memref<?x3x5x7xf16, #map>, [[PARAM_1_:%.+]]: memref<?x3x5x1xf16, #map>) -> memref<?x3x5x7xf32> {
// CHECK-DAG:       [[CST_4_:%.+]] = arith.constant 4 : index
// CHECK-DAG:       [[CST_7_:%.+]] = arith.constant 7 : index
// CHECK-DAG:       [[CST_1_:%.+]] = arith.constant 1 : index
// CHECK-DAG:       [[CST_0_:%.+]] = arith.constant 0 : index
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:       [[VAR_dim_:%.+]] = memref.dim [[PARAM_0_]], [[CST_0_]] : memref<?x3x5x7xf16, #map>
// CHECK-DAG:       [[VAR_dim_0_:%.+]] = memref.dim [[PARAM_1_]], [[CST_0_]] : memref<?x3x5x1xf16, #map>
// CHECK:           [[VAR_0_:%.+]] = affine.max [[MAP_1_]](){{.}}[[VAR_dim_]], [[VAR_dim_0_]]{{.}}
// CHECK-DAG:       [[RES_:%.+]] = memref.alloc([[VAR_0_]]) {{.*}}: memref<?x3x5x7xf32>
// CHECK-DAG:       [[VAR_reinterpret_cast_:%.+]] = memref.reinterpret_cast [[PARAM_0_]] to offset: [0], sizes: [2, 64], strides: [64, 1] : memref<?x3x5x7xf16, #map> to memref<2x64xf16>
// CHECK-DAG:       [[VAR_reinterpret_cast_1_:%.+]] = memref.reinterpret_cast [[PARAM_1_]] to offset: [0], sizes: [2, 64], strides: [64, 1] : memref<?x3x5x1xf16, #map> to memref<2x64xf16>
// CHECK-DAG:       [[LOOP_0_:%.+]] = krnl.define_loops 1
// CHECK:           krnl.iterate([[LOOP_0_]]) with ([[LOOP_0_]] -> [[I_0_:%.+]] = 0 to [[VAR_0_]]){
// CHECK-DAG:         [[VAR_2_:%.+]] = krnl.get_induction_var_value([[LOOP_0_]]) : (!krnl.loop) -> index
// CHECK-DAG:         [[LOOP_1_:%.+]] = krnl.define_loops 1
// CHECK:             krnl.iterate([[LOOP_1_]]) with ([[LOOP_1_]] -> [[I_1_:%.+]] = 0 to 3){
// CHECK-DAG:           [[VAR_4_:%.+]] = krnl.get_induction_var_value([[LOOP_1_]]) : (!krnl.loop) -> index
// CHECK-DAG:           [[LOOP_2_:%.+]] = krnl.define_loops 1
// CHECK:               krnl.iterate([[LOOP_2_]]) with ([[LOOP_2_]] -> [[I_2_:%.+]] = 0 to 5){
// CHECK-DAG:             [[VAR_6_:%.+]] = krnl.get_induction_var_value([[LOOP_2_]]) : (!krnl.loop) -> index
// CHECK-DAG:             [[LOOP_3_:%.+]] = krnl.define_loops 1
// CHECK:                 krnl.iterate([[LOOP_3_]]) with ([[LOOP_3_]] -> [[I_3_:%.+]] = 0 to 1){
// CHECK:                   [[VAR_8_:%.+]] = krnl.get_induction_var_value([[LOOP_3_]]) : (!krnl.loop) -> index
// CHECK:                   [[VAR_9_:%.+]] = affine.apply [[MAP_2_]]([[VAR_8_]])
// CHECK:                   [[VAR_10_:%.+]] = krnl.get_linear_offset_index [[PARAM_0_]] at {{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_9_]]{{.}} : memref<?x3x5x7xf16, #map>
// CHECK-DAG:               [[VAR_11_:%.+]] = affine.apply [[MAP_3_]]([[VAR_10_]])
// CHECK-DAG:               [[VAR_12_:%.+]] = krnl.get_linear_offset_index [[PARAM_1_]] at {{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[CST_0_]]{{.}} : memref<?x3x5x1xf16, #map>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:               [[VAR_13_:%.+]] = affine.apply [[MAP_3_]]([[VAR_12_]])
// CHECK-DAG:               [[VAR_14_:%.+]] = affine.apply [[MAP_4_]]([[VAR_12_]])
// CHECK:                   [[LOAD_VAR_reinterpret_cast_1_MEM_:%.+]] = krnl.load [[VAR_reinterpret_cast_1_]]{{.}}[[VAR_13_]], [[VAR_14_]]{{.}} : memref<2x64xf16>
// CHECK:                   [[VAR_16_:%.+]] = vector.broadcast [[LOAD_VAR_reinterpret_cast_1_MEM_]] : f16 to vector<8xf16>
// CHECK:                   [[VAR_output1_:%.+]], [[VAR_output2_:%.+]] = "zlow.vec_dlf16_to_f32"([[VAR_16_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:               [[RES_1_:%.+]] = memref.alloc() {{.*}}: memref<1x8xf32>
// CHECK-DAG:               [[VAR_17_:%.+]] = affine.apply [[MAP_5_]]([[VAR_8_]])
// CHECK:                   [[LOAD_VAR_reinterpret_cast_MEM_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_11_]], [[VAR_17_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                   [[VAR_output1_3_:%.+]], [[VAR_output2_4_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:               [[VAR_19_:%.+]] = arith.divf [[VAR_output1_3_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-DAG:               [[VAR_20_:%.+]] = arith.divf [[VAR_output2_4_]], [[VAR_output1_]] : vector<4xf32>
// CHECK:                   vector.store [[VAR_19_]], [[RES_1_]]{{.}}[[CST_0_]], [[CST_0_]]{{.}} : memref<1x8xf32>, vector<4xf32>
// CHECK:                   vector.store [[VAR_20_]], [[RES_1_]]{{.}}[[CST_0_]], [[CST_4_]]{{.}} : memref<1x8xf32>, vector<4xf32>
// CHECK:                   scf.for [[I_4_:%.+]] = [[CST_0_]] to [[CST_7_]] step [[CST_1_]] {
// CHECK:                     [[LOAD_RES_1_MEM_:%.+]] = krnl.load [[RES_1_]]{{.}}[[CST_0_]], [[I_4_]]{{.}} : memref<1x8xf32>
// CHECK:                     krnl.store [[LOAD_RES_1_MEM_]], [[RES_]]{{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[I_4_]]{{.}} : memref<?x3x5x7xf32>
// CHECK:                   }
// CHECK:                 }
// CHECK:               }
// CHECK:             }
// CHECK:           }
// CHECK:           return [[RES_]] : memref<?x3x5x7xf32>
// CHECK:         }
}

// -----

// Same; stick / stick inputs, normal output.

func.func @test_onnx_div_ztensor_ssn_s8(%arg0: tensor<?x3x5x8xf16, #zhigh.layout<{dataLayout = "4D"}>>, %arg1: tensor<?x3x5x1xf16, #zhigh.layout<{dataLayout = "4D"}>>) -> tensor<?x3x5x8xf32> {
  %0 = "onnx.Div"(%arg0, %arg1) : (tensor<?x3x5x8xf16, #zhigh.layout<{dataLayout = "4D"}>>, tensor<?x3x5x1xf16, #zhigh.layout<{dataLayout = "4D"}>>) -> tensor<?x3x5x8xf32>
  return %0 : tensor<?x3x5x8xf32>

// mlir2FileCheck.py
// CHECK-DAG:   [[MAP_0_:#.+]] = affine_map<(d0, d1, d2, d3) -> (d0, d3 floordiv 64, d1, d2 floordiv 32, d2 mod 32, d3 mod 64)>
// CHECK-DAG:   [[MAP_1_:#.+]] = affine_map<()[s0, s1] -> (s1, s0)>
// CHECK-DAG:   [[MAP_2_:#.+]] = affine_map<(d0) -> (d0 * 64)>
// CHECK-DAG:   [[MAP_3_:#.+]] = affine_map<(d0) -> (d0 floordiv 64)>
// CHECK-DAG:   [[MAP_4_:#.+]] = affine_map<(d0) -> (d0 mod 64)>
// CHECK-DAG:   [[MAP_5_:#.+]] = affine_map<(d0) -> (d0 * -64 + 1)>
// CHECK-DAG:   [[MAP_6_:#.+]] = affine_map<(d0, d1) -> (d0 + d1 * 64)>
// CHECK-LABEL:  func.func @test_onnx_div_ztensor_ssn_s8
// CHECK-SAME:   ([[PARAM_0_:%.+]]: memref<?x3x5x8xf16, #map>, [[PARAM_1_:%.+]]: memref<?x3x5x1xf16, #map>) -> memref<?x3x5x8xf32> {
// CHECK-DAG:       [[CST_4_:%.+]] = arith.constant 4 : index
// CHECK-DAG:       [[CST_8_:%.+]] = arith.constant 8 : index
// CHECK-DAG:       [[CST_0_:%.+]] = arith.constant 0 : index
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:       [[VAR_dim_:%.+]] = memref.dim [[PARAM_0_]], [[CST_0_]] : memref<?x3x5x8xf16, #map>
// CHECK-DAG:       [[VAR_dim_0_:%.+]] = memref.dim [[PARAM_1_]], [[CST_0_]] : memref<?x3x5x1xf16, #map>
// CHECK:           [[VAR_0_:%.+]] = affine.max [[MAP_1_]](){{.}}[[VAR_dim_]], [[VAR_dim_0_]]{{.}}
// CHECK-DAG:       [[RES_:%.+]] = memref.alloc([[VAR_0_]]) {{.*}}: memref<?x3x5x8xf32>
// CHECK-DAG:       [[VAR_reinterpret_cast_:%.+]] = memref.reinterpret_cast [[PARAM_0_]] to offset: [0], sizes: [2, 64], strides: [64, 1] : memref<?x3x5x8xf16, #map> to memref<2x64xf16>
// CHECK-DAG:       [[VAR_reinterpret_cast_1_:%.+]] = memref.reinterpret_cast [[PARAM_1_]] to offset: [0], sizes: [2, 64], strides: [64, 1] : memref<?x3x5x1xf16, #map> to memref<2x64xf16>
// CHECK-DAG:       [[LOOP_0_:%.+]] = krnl.define_loops 1
// CHECK:           krnl.iterate([[LOOP_0_]]) with ([[LOOP_0_]] -> [[I_0_:%.+]] = 0 to [[VAR_0_]]){
// CHECK-DAG:         [[VAR_2_:%.+]] = krnl.get_induction_var_value([[LOOP_0_]]) : (!krnl.loop) -> index
// CHECK-DAG:         [[LOOP_1_:%.+]] = krnl.define_loops 1
// CHECK:             krnl.iterate([[LOOP_1_]]) with ([[LOOP_1_]] -> [[I_1_:%.+]] = 0 to 3){
// CHECK-DAG:           [[VAR_4_:%.+]] = krnl.get_induction_var_value([[LOOP_1_]]) : (!krnl.loop) -> index
// CHECK-DAG:           [[LOOP_2_:%.+]] = krnl.define_loops 1
// CHECK:               krnl.iterate([[LOOP_2_]]) with ([[LOOP_2_]] -> [[I_2_:%.+]] = 0 to 5){
// CHECK-DAG:             [[VAR_6_:%.+]] = krnl.get_induction_var_value([[LOOP_2_]]) : (!krnl.loop) -> index
// CHECK-DAG:             [[LOOP_3_:%.+]] = krnl.define_loops 1
// CHECK:                 krnl.iterate([[LOOP_3_]]) with ([[LOOP_3_]] -> [[I_3_:%.+]] = 0 to 1){
// CHECK:                   [[VAR_8_:%.+]] = krnl.get_induction_var_value([[LOOP_3_]]) : (!krnl.loop) -> index
// CHECK:                   [[VAR_9_:%.+]] = affine.apply [[MAP_2_]]([[VAR_8_]])
// CHECK:                   [[VAR_10_:%.+]] = krnl.get_linear_offset_index [[PARAM_0_]] at {{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_9_]]{{.}} : memref<?x3x5x8xf16, #map>
// CHECK-DAG:               [[VAR_11_:%.+]] = affine.apply [[MAP_3_]]([[VAR_10_]])
// CHECK-DAG:               [[VAR_12_:%.+]] = krnl.get_linear_offset_index [[PARAM_1_]] at {{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[CST_0_]]{{.}} : memref<?x3x5x1xf16, #map>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:               [[VAR_13_:%.+]] = affine.apply [[MAP_3_]]([[VAR_12_]])
// CHECK-DAG:               [[VAR_14_:%.+]] = affine.apply [[MAP_4_]]([[VAR_12_]])
// CHECK:                   [[LOAD_VAR_reinterpret_cast_1_MEM_:%.+]] = krnl.load [[VAR_reinterpret_cast_1_]]{{.}}[[VAR_13_]], [[VAR_14_]]{{.}} : memref<2x64xf16>
// CHECK:                   [[VAR_16_:%.+]] = vector.broadcast [[LOAD_VAR_reinterpret_cast_1_MEM_]] : f16 to vector<8xf16>
// CHECK:                   [[VAR_output1_:%.+]], [[VAR_output2_:%.+]] = "zlow.vec_dlf16_to_f32"([[VAR_16_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK:                   [[VAR_17_:%.+]] = affine.apply [[MAP_5_]]([[VAR_8_]])
// CHECK:                   scf.for [[I_4_:%.+]] = [[CST_0_]] to [[VAR_17_]] step [[CST_8_]] {
// CHECK:                     [[LOAD_VAR_reinterpret_cast_MEM_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_11_]], [[I_4_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[VAR_output1_2_:%.+]], [[VAR_output2_3_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:                 [[VAR_19_:%.+]] = arith.divf [[VAR_output1_2_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_20_:%.+]] = arith.divf [[VAR_output2_3_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_21_:%.+]] = affine.apply [[MAP_6_]]([[I_4_]], [[VAR_8_]])
// CHECK:                     vector.store [[VAR_19_]], [[RES_]]{{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_21_]]{{.}} : memref<?x3x5x8xf32>, vector<4xf32>
// CHECK:                     [[VAR_22_:%.+]] = arith.addi [[VAR_21_]], [[CST_4_]] : index
// CHECK:                     vector.store [[VAR_20_]], [[RES_]]{{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_22_]]{{.}} : memref<?x3x5x8xf32>, vector<4xf32>
// CHECK:                   }
// CHECK:                 }
// CHECK:               }
// CHECK:             }
// CHECK:           }
// CHECK:           return [[RES_]] : memref<?x3x5x8xf32>
// CHECK:         }
}

// -----

// Same; stick / stick inputs, normal output.

func.func @test_onnx_div_ztensor_ssn_s9(%arg0: tensor<?x3x5x9xf16, #zhigh.layout<{dataLayout = "4D"}>>, %arg1: tensor<?x3x5x1xf16, #zhigh.layout<{dataLayout = "4D"}>>) -> tensor<?x3x5x9xf32> {
  %0 = "onnx.Div"(%arg0, %arg1) : (tensor<?x3x5x9xf16, #zhigh.layout<{dataLayout = "4D"}>>, tensor<?x3x5x1xf16, #zhigh.layout<{dataLayout = "4D"}>>) -> tensor<?x3x5x9xf32>
  return %0 : tensor<?x3x5x9xf32>

// mlir2FileCheck.py
// CHECK-DAG:   [[MAP_0_:#.+]] = affine_map<(d0, d1, d2, d3) -> (d0, d3 floordiv 64, d1, d2 floordiv 32, d2 mod 32, d3 mod 64)>
// CHECK-DAG:   [[MAP_1_:#.+]] = affine_map<()[s0, s1] -> (s1, s0)>
// CHECK-DAG:   [[MAP_2_:#.+]] = affine_map<(d0) -> (d0 * 64)>
// CHECK-DAG:   [[MAP_3_:#.+]] = affine_map<(d0) -> (d0 floordiv 64)>
// CHECK-DAG:   [[MAP_4_:#.+]] = affine_map<(d0) -> (d0 mod 64)>
// CHECK-DAG:   [[MAP_5_:#.+]] = affine_map<(d0) -> (d0 * -64 + 2)>
// CHECK-DAG:   [[MAP_6_:#.+]] = affine_map<(d0, d1) -> (d0 + d1 * 64)>
// CHECK-DAG:   [[MAP_7_:#.+]] = affine_map<(d0) -> (d0 * -64 + 8)>
// CHECK-LABEL:  func.func @test_onnx_div_ztensor_ssn_s9
// CHECK-SAME:   ([[PARAM_0_:%.+]]: memref<?x3x5x9xf16, #map>, [[PARAM_1_:%.+]]: memref<?x3x5x1xf16, #map>) -> memref<?x3x5x9xf32> {
// CHECK-DAG:       [[CST_4_:%.+]] = arith.constant 4 : index
// CHECK-DAG:       [[CST_8_:%.+]] = arith.constant 8 : index
// CHECK-DAG:       [[CST_0_:%.+]] = arith.constant 0 : index
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:       [[VAR_dim_:%.+]] = memref.dim [[PARAM_0_]], [[CST_0_]] : memref<?x3x5x9xf16, #map>
// CHECK-DAG:       [[VAR_dim_0_:%.+]] = memref.dim [[PARAM_1_]], [[CST_0_]] : memref<?x3x5x1xf16, #map>
// CHECK:           [[VAR_0_:%.+]] = affine.max [[MAP_1_]](){{.}}[[VAR_dim_]], [[VAR_dim_0_]]{{.}}
// CHECK-DAG:       [[RES_:%.+]] = memref.alloc([[VAR_0_]]) {{.*}}: memref<?x3x5x9xf32>
// CHECK-DAG:       [[VAR_reinterpret_cast_:%.+]] = memref.reinterpret_cast [[PARAM_0_]] to offset: [0], sizes: [2, 64], strides: [64, 1] : memref<?x3x5x9xf16, #map> to memref<2x64xf16>
// CHECK-DAG:       [[VAR_reinterpret_cast_1_:%.+]] = memref.reinterpret_cast [[PARAM_1_]] to offset: [0], sizes: [2, 64], strides: [64, 1] : memref<?x3x5x1xf16, #map> to memref<2x64xf16>
// CHECK-DAG:       [[LOOP_0_:%.+]] = krnl.define_loops 1
// CHECK:           krnl.iterate([[LOOP_0_]]) with ([[LOOP_0_]] -> [[I_0_:%.+]] = 0 to [[VAR_0_]]){
// CHECK-DAG:         [[VAR_2_:%.+]] = krnl.get_induction_var_value([[LOOP_0_]]) : (!krnl.loop) -> index
// CHECK-DAG:         [[LOOP_1_:%.+]] = krnl.define_loops 1
// CHECK:             krnl.iterate([[LOOP_1_]]) with ([[LOOP_1_]] -> [[I_1_:%.+]] = 0 to 3){
// CHECK-DAG:           [[VAR_4_:%.+]] = krnl.get_induction_var_value([[LOOP_1_]]) : (!krnl.loop) -> index
// CHECK-DAG:           [[LOOP_2_:%.+]] = krnl.define_loops 1
// CHECK:               krnl.iterate([[LOOP_2_]]) with ([[LOOP_2_]] -> [[I_2_:%.+]] = 0 to 5){
// CHECK-DAG:             [[VAR_6_:%.+]] = krnl.get_induction_var_value([[LOOP_2_]]) : (!krnl.loop) -> index
// CHECK-DAG:             [[LOOP_3_:%.+]] = krnl.define_loops 1
// CHECK:                 krnl.iterate([[LOOP_3_]]) with ([[LOOP_3_]] -> [[I_3_:%.+]] = 0 to 1){
// CHECK:                   [[VAR_8_:%.+]] = krnl.get_induction_var_value([[LOOP_3_]]) : (!krnl.loop) -> index
// CHECK:                   [[VAR_9_:%.+]] = affine.apply [[MAP_2_]]([[VAR_8_]])
// CHECK:                   [[VAR_10_:%.+]] = krnl.get_linear_offset_index [[PARAM_0_]] at {{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_9_]]{{.}} : memref<?x3x5x9xf16, #map>
// CHECK-DAG:               [[VAR_11_:%.+]] = affine.apply [[MAP_3_]]([[VAR_10_]])
// CHECK-DAG:               [[VAR_12_:%.+]] = krnl.get_linear_offset_index [[PARAM_1_]] at {{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[CST_0_]]{{.}} : memref<?x3x5x1xf16, #map>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:               [[VAR_13_:%.+]] = affine.apply [[MAP_3_]]([[VAR_12_]])
// CHECK-DAG:               [[VAR_14_:%.+]] = affine.apply [[MAP_4_]]([[VAR_12_]])
// CHECK:                   [[LOAD_VAR_reinterpret_cast_1_MEM_:%.+]] = krnl.load [[VAR_reinterpret_cast_1_]]{{.}}[[VAR_13_]], [[VAR_14_]]{{.}} : memref<2x64xf16>
// CHECK:                   [[VAR_16_:%.+]] = vector.broadcast [[LOAD_VAR_reinterpret_cast_1_MEM_]] : f16 to vector<8xf16>
// CHECK:                   [[VAR_output1_:%.+]], [[VAR_output2_:%.+]] = "zlow.vec_dlf16_to_f32"([[VAR_16_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:               [[RES_1_:%.+]] = memref.alloc() {{.*}}: memref<1x8xf32>
// CHECK-DAG:               [[VAR_17_:%.+]] = affine.apply [[MAP_5_]]([[VAR_8_]])
// CHECK:                   scf.for [[I_4_:%.+]] = [[CST_0_]] to [[VAR_17_]] step [[CST_8_]] {
// CHECK:                     [[LOAD_VAR_reinterpret_cast_MEM_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_11_]], [[I_4_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[VAR_output1_5_:%.+]], [[VAR_output2_6_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:                 [[VAR_24_:%.+]] = arith.divf [[VAR_output1_5_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_25_:%.+]] = arith.divf [[VAR_output2_6_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_26_:%.+]] = affine.apply [[MAP_6_]]([[I_4_]], [[VAR_8_]])
// CHECK:                     vector.store [[VAR_24_]], [[RES_]]{{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_26_]]{{.}} : memref<?x3x5x9xf32>, vector<4xf32>
// CHECK:                     [[VAR_27_:%.+]] = arith.addi [[VAR_26_]], [[CST_4_]] : index
// CHECK:                     vector.store [[VAR_25_]], [[RES_]]{{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_27_]]{{.}} : memref<?x3x5x9xf32>, vector<4xf32>
// CHECK:                   }
// CHECK:                   [[VAR_18_:%.+]] = affine.apply [[MAP_7_]]([[VAR_8_]])
// CHECK:                   [[LOAD_VAR_reinterpret_cast_MEM_1_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_11_]], [[VAR_18_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                   [[VAR_output1_3_:%.+]], [[VAR_output2_4_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_1_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:               [[VAR_20_:%.+]] = arith.divf [[VAR_output1_3_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-DAG:               [[VAR_21_:%.+]] = arith.divf [[VAR_output2_4_]], [[VAR_output1_]] : vector<4xf32>
// CHECK:                   vector.store [[VAR_20_]], [[RES_1_]]{{.}}[[CST_0_]], [[CST_0_]]{{.}} : memref<1x8xf32>, vector<4xf32>
// CHECK:                   vector.store [[VAR_21_]], [[RES_1_]]{{.}}[[CST_0_]], [[CST_4_]]{{.}} : memref<1x8xf32>, vector<4xf32>
// CHECK:                   [[LOAD_RES_1_MEM_:%.+]] = krnl.load [[RES_1_]]{{.}}[[CST_0_]], [[CST_0_]]{{.}} : memref<1x8xf32>
// CHECK:                   krnl.store [[LOAD_RES_1_MEM_]], [[RES_]]{{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[CST_8_]]{{.}} : memref<?x3x5x9xf32>
// CHECK:                 }
// CHECK:               }
// CHECK:             }
// CHECK:           }
// CHECK:           return [[RES_]] : memref<?x3x5x9xf32>
// CHECK:         }
}

// -----

// Same; stick / stick inputs, normal output.

func.func @test_onnx_div_ztensor_ssn_s19(%arg0: tensor<?x3x5x19xf16, #zhigh.layout<{dataLayout = "4D"}>>, %arg1: tensor<?x3x5x1xf16, #zhigh.layout<{dataLayout = "4D"}>>) -> tensor<?x3x5x19xf32> {
  %0 = "onnx.Div"(%arg0, %arg1) : (tensor<?x3x5x19xf16, #zhigh.layout<{dataLayout = "4D"}>>, tensor<?x3x5x1xf16, #zhigh.layout<{dataLayout = "4D"}>>) -> tensor<?x3x5x19xf32>
  return %0 : tensor<?x3x5x19xf32>

// mlir2FileCheck.py
// CHECK-DAG:   [[MAP_0_:#.+]] = affine_map<(d0, d1, d2, d3) -> (d0, d3 floordiv 64, d1, d2 floordiv 32, d2 mod 32, d3 mod 64)>
// CHECK-DAG:   [[MAP_1_:#.+]] = affine_map<()[s0, s1] -> (s1, s0)>
// CHECK-DAG:   [[MAP_2_:#.+]] = affine_map<(d0) -> (d0 * 64)>
// CHECK-DAG:   [[MAP_3_:#.+]] = affine_map<(d0) -> (d0 floordiv 64)>
// CHECK-DAG:   [[MAP_4_:#.+]] = affine_map<(d0) -> (d0 mod 64)>
// CHECK-DAG:   [[MAP_5_:#.+]] = affine_map<(d0) -> (d0 * -64 + 12)>
// CHECK-DAG:   [[MAP_6_:#.+]] = affine_map<(d0, d1) -> (d0 + d1 * 64)>
// CHECK-DAG:   [[MAP_7_:#.+]] = affine_map<(d0) -> (d0 * -64 + 16)>
// CHECK-DAG:   [[MAP_8_:#.+]] = affine_map<(d0) -> (d0 + 16)>
// CHECK-LABEL:  func.func @test_onnx_div_ztensor_ssn_s19
// CHECK-SAME:   ([[PARAM_0_:%.+]]: memref<?x3x5x19xf16, #map>, [[PARAM_1_:%.+]]: memref<?x3x5x1xf16, #map>) -> memref<?x3x5x19xf32> {
// CHECK-DAG:       [[CST_4_:%.+]] = arith.constant 4 : index
// CHECK-DAG:       [[CST_8_:%.+]] = arith.constant 8 : index
// CHECK-DAG:       [[CST_3_:%.+]] = arith.constant 3 : index
// CHECK-DAG:       [[CST_1_:%.+]] = arith.constant 1 : index
// CHECK-DAG:       [[CST_0_:%.+]] = arith.constant 0 : index
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:       [[VAR_dim_:%.+]] = memref.dim [[PARAM_0_]], [[CST_0_]] : memref<?x3x5x19xf16, #map>
// CHECK-DAG:       [[VAR_dim_0_:%.+]] = memref.dim [[PARAM_1_]], [[CST_0_]] : memref<?x3x5x1xf16, #map>
// CHECK:           [[VAR_0_:%.+]] = affine.max [[MAP_1_]](){{.}}[[VAR_dim_]], [[VAR_dim_0_]]{{.}}
// CHECK-DAG:       [[RES_:%.+]] = memref.alloc([[VAR_0_]]) {{.*}}: memref<?x3x5x19xf32>
// CHECK-DAG:       [[VAR_reinterpret_cast_:%.+]] = memref.reinterpret_cast [[PARAM_0_]] to offset: [0], sizes: [2, 64], strides: [64, 1] : memref<?x3x5x19xf16, #map> to memref<2x64xf16>
// CHECK-DAG:       [[VAR_reinterpret_cast_1_:%.+]] = memref.reinterpret_cast [[PARAM_1_]] to offset: [0], sizes: [2, 64], strides: [64, 1] : memref<?x3x5x1xf16, #map> to memref<2x64xf16>
// CHECK-DAG:       [[LOOP_0_:%.+]] = krnl.define_loops 1
// CHECK:           krnl.iterate([[LOOP_0_]]) with ([[LOOP_0_]] -> [[I_0_:%.+]] = 0 to [[VAR_0_]]){
// CHECK-DAG:         [[VAR_2_:%.+]] = krnl.get_induction_var_value([[LOOP_0_]]) : (!krnl.loop) -> index
// CHECK-DAG:         [[LOOP_1_:%.+]] = krnl.define_loops 1
// CHECK:             krnl.iterate([[LOOP_1_]]) with ([[LOOP_1_]] -> [[I_1_:%.+]] = 0 to 3){
// CHECK-DAG:           [[VAR_4_:%.+]] = krnl.get_induction_var_value([[LOOP_1_]]) : (!krnl.loop) -> index
// CHECK-DAG:           [[LOOP_2_:%.+]] = krnl.define_loops 1
// CHECK:               krnl.iterate([[LOOP_2_]]) with ([[LOOP_2_]] -> [[I_2_:%.+]] = 0 to 5){
// CHECK-DAG:             [[VAR_6_:%.+]] = krnl.get_induction_var_value([[LOOP_2_]]) : (!krnl.loop) -> index
// CHECK-DAG:             [[LOOP_3_:%.+]] = krnl.define_loops 1
// CHECK:                 krnl.iterate([[LOOP_3_]]) with ([[LOOP_3_]] -> [[I_3_:%.+]] = 0 to 1){
// CHECK:                   [[VAR_8_:%.+]] = krnl.get_induction_var_value([[LOOP_3_]]) : (!krnl.loop) -> index
// CHECK:                   [[VAR_9_:%.+]] = affine.apply [[MAP_2_]]([[VAR_8_]])
// CHECK:                   [[VAR_10_:%.+]] = krnl.get_linear_offset_index [[PARAM_0_]] at {{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_9_]]{{.}} : memref<?x3x5x19xf16, #map>
// CHECK-DAG:               [[VAR_11_:%.+]] = affine.apply [[MAP_3_]]([[VAR_10_]])
// CHECK-DAG:               [[VAR_12_:%.+]] = krnl.get_linear_offset_index [[PARAM_1_]] at {{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[CST_0_]]{{.}} : memref<?x3x5x1xf16, #map>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:               [[VAR_13_:%.+]] = affine.apply [[MAP_3_]]([[VAR_12_]])
// CHECK-DAG:               [[VAR_14_:%.+]] = affine.apply [[MAP_4_]]([[VAR_12_]])
// CHECK:                   [[LOAD_VAR_reinterpret_cast_1_MEM_:%.+]] = krnl.load [[VAR_reinterpret_cast_1_]]{{.}}[[VAR_13_]], [[VAR_14_]]{{.}} : memref<2x64xf16>
// CHECK:                   [[VAR_16_:%.+]] = vector.broadcast [[LOAD_VAR_reinterpret_cast_1_MEM_]] : f16 to vector<8xf16>
// CHECK:                   [[VAR_output1_:%.+]], [[VAR_output2_:%.+]] = "zlow.vec_dlf16_to_f32"([[VAR_16_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:               [[RES_1_:%.+]] = memref.alloc() {{.*}}: memref<1x8xf32>
// CHECK-DAG:               [[VAR_17_:%.+]] = affine.apply [[MAP_5_]]([[VAR_8_]])
// CHECK:                   scf.for [[I_4_:%.+]] = [[CST_0_]] to [[VAR_17_]] step [[CST_8_]] {
// CHECK:                     [[LOAD_VAR_reinterpret_cast_MEM_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_11_]], [[I_4_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[VAR_output1_5_:%.+]], [[VAR_output2_6_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:                 [[VAR_23_:%.+]] = arith.divf [[VAR_output1_5_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_24_:%.+]] = arith.divf [[VAR_output2_6_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_25_:%.+]] = affine.apply [[MAP_6_]]([[I_4_]], [[VAR_8_]])
// CHECK:                     vector.store [[VAR_23_]], [[RES_]]{{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_25_]]{{.}} : memref<?x3x5x19xf32>, vector<4xf32>
// CHECK:                     [[VAR_26_:%.+]] = arith.addi [[VAR_25_]], [[CST_4_]] : index
// CHECK:                     vector.store [[VAR_24_]], [[RES_]]{{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_26_]]{{.}} : memref<?x3x5x19xf32>, vector<4xf32>
// CHECK:                   }
// CHECK:                   [[VAR_18_:%.+]] = affine.apply [[MAP_7_]]([[VAR_8_]])
// CHECK:                   [[LOAD_VAR_reinterpret_cast_MEM_1_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_11_]], [[VAR_18_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                   [[VAR_output1_3_:%.+]], [[VAR_output2_4_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_1_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:               [[VAR_20_:%.+]] = arith.divf [[VAR_output1_3_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-DAG:               [[VAR_21_:%.+]] = arith.divf [[VAR_output2_4_]], [[VAR_output1_]] : vector<4xf32>
// CHECK:                   vector.store [[VAR_20_]], [[RES_1_]]{{.}}[[CST_0_]], [[CST_0_]]{{.}} : memref<1x8xf32>, vector<4xf32>
// CHECK:                   vector.store [[VAR_21_]], [[RES_1_]]{{.}}[[CST_0_]], [[CST_4_]]{{.}} : memref<1x8xf32>, vector<4xf32>
// CHECK:                   scf.for [[I_5_:%.+]] = [[CST_0_]] to [[CST_3_]] step [[CST_1_]] {
// CHECK-DAG:                 [[LOAD_VAR_reinterpret_cast_MEM_2_:%.+]] = krnl.load [[RES_1_]]{{.}}[[CST_0_]], [[I_5_]]{{.}} : memref<1x8xf32>
// CHECK-DAG:                 [[VAR_23_1_:%.+]] = affine.apply [[MAP_8_]]([[I_5_]])
// CHECK:                     krnl.store [[LOAD_VAR_reinterpret_cast_MEM_2_]], [[RES_]]{{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_23_1_]]{{.}} : memref<?x3x5x19xf32>
// CHECK:                   }
// CHECK:                 }
// CHECK:               }
// CHECK:             }
// CHECK:           }
// CHECK:           return [[RES_]] : memref<?x3x5x19xf32>
// CHECK:         }
}

// -----

// Same; stick / stick inputs, normal output.

func.func @test_onnx_div_ztensor_ssn_s77(%arg0: tensor<?x3x5x77xf16, #zhigh.layout<{dataLayout = "4D"}>>, %arg1: tensor<?x3x5x1xf16, #zhigh.layout<{dataLayout = "4D"}>>) -> tensor<?x3x5x77xf32> {
  %0 = "onnx.Div"(%arg0, %arg1) : (tensor<?x3x5x77xf16, #zhigh.layout<{dataLayout = "4D"}>>, tensor<?x3x5x1xf16, #zhigh.layout<{dataLayout = "4D"}>>) -> tensor<?x3x5x77xf32>
  return %0 : tensor<?x3x5x77xf32>

// mlir2FileCheck.py
// CHECK-DAG:   [[MAP_0_:#.+]] = affine_map<(d0, d1, d2, d3) -> (d0, d3 floordiv 64, d1, d2 floordiv 32, d2 mod 32, d3 mod 64)>
// CHECK-DAG:   [[MAP_1_:#.+]] = affine_map<()[s0, s1] -> (s1, s0)>
// CHECK-DAG:   [[MAP_2_:#.+]] = affine_map<(d0) -> (d0 * 64)>
// CHECK-DAG:   [[MAP_3_:#.+]] = affine_map<(d0) -> (d0 floordiv 64)>
// CHECK-DAG:   [[MAP_4_:#.+]] = affine_map<(d0) -> (d0 mod 64)>
// CHECK-DAG:   [[MAP_5_:#.+]] = affine_map<(d0) -> (d0 * -64 + 13)>
// CHECK-DAG:   [[MAP_6_:#.+]] = affine_map<(d0) -> (d0 * 64 + 8)>
// CHECK-DAG:   [[MAP_7_:#.+]] = affine_map<(d0) -> (d0 * 64 + 16)>
// CHECK-DAG:   [[MAP_8_:#.+]] = affine_map<(d0) -> (d0 * 64 + 24)>
// CHECK-DAG:   [[MAP_9_:#.+]] = affine_map<(d0) -> (d0 * 64 + 32)>
// CHECK-DAG:   [[MAP_10_:#.+]] = affine_map<(d0) -> (d0 * 64 + 40)>
// CHECK-DAG:   [[MAP_11_:#.+]] = affine_map<(d0) -> (d0 * 64 + 48)>
// CHECK-DAG:   [[MAP_12_:#.+]] = affine_map<(d0) -> (d0 * 64 + 56)>
// CHECK-DAG:   [[MAP_13_:#.+]] = affine_map<(d0) -> (d0 * -64 + 70)>
// CHECK-DAG:   [[MAP_14_:#.+]] = affine_map<(d0, d1) -> (d0 + d1 * 64)>
// CHECK-DAG:   [[MAP_15_:#.+]] = affine_map<(d0) -> (d0 * -64 + 72)>
// CHECK-DAG:   [[MAP_16_:#.+]] = affine_map<(d0) -> (d0 + 72)>
// CHECK-LABEL:  func.func @test_onnx_div_ztensor_ssn_s77
// CHECK-SAME:   ([[PARAM_0_:%.+]]: memref<?x3x5x77xf16, #map>, [[PARAM_1_:%.+]]: memref<?x3x5x1xf16, #map>) -> memref<?x3x5x77xf32> {
// CHECK-DAG:       [[CST_56_:%.+]] = arith.constant 56 : index
// CHECK-DAG:       [[CST_48_:%.+]] = arith.constant 48 : index
// CHECK-DAG:       [[CST_40_:%.+]] = arith.constant 40 : index
// CHECK-DAG:       [[CST_32_:%.+]] = arith.constant 32 : index
// CHECK-DAG:       [[CST_24_:%.+]] = arith.constant 24 : index
// CHECK-DAG:       [[CST_16_:%.+]] = arith.constant 16 : index
// CHECK-DAG:       [[CST_8_:%.+]] = arith.constant 8 : index
// CHECK-DAG:       [[CST_4_:%.+]] = arith.constant 4 : index
// CHECK-DAG:       [[CST_5_:%.+]] = arith.constant 5 : index
// CHECK-DAG:       [[CST_1_:%.+]] = arith.constant 1 : index
// CHECK-DAG:       [[CST_0_:%.+]] = arith.constant 0 : index
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:       [[VAR_dim_:%.+]] = memref.dim [[PARAM_0_]], [[CST_0_]] : memref<?x3x5x77xf16, #map>
// CHECK-DAG:       [[VAR_dim_0_:%.+]] = memref.dim [[PARAM_1_]], [[CST_0_]] : memref<?x3x5x1xf16, #map>
// CHECK:           [[VAR_0_:%.+]] = affine.max [[MAP_1_]](){{.}}[[VAR_dim_]], [[VAR_dim_0_]]{{.}}
// CHECK-DAG:       [[RES_:%.+]] = memref.alloc([[VAR_0_]]) {{.*}}: memref<?x3x5x77xf32>
// CHECK-DAG:       [[VAR_reinterpret_cast_:%.+]] = memref.reinterpret_cast [[PARAM_0_]] to offset: [0], sizes: [2, 64], strides: [64, 1] : memref<?x3x5x77xf16, #map> to memref<2x64xf16>
// CHECK-DAG:       [[VAR_reinterpret_cast_1_:%.+]] = memref.reinterpret_cast [[PARAM_1_]] to offset: [0], sizes: [2, 64], strides: [64, 1] : memref<?x3x5x1xf16, #map> to memref<2x64xf16>
// CHECK-DAG:       [[LOOP_0_:%.+]] = krnl.define_loops 1
// CHECK:           krnl.iterate([[LOOP_0_]]) with ([[LOOP_0_]] -> [[I_0_:%.+]] = 0 to [[VAR_0_]]){
// CHECK-DAG:         [[VAR_2_:%.+]] = krnl.get_induction_var_value([[LOOP_0_]]) : (!krnl.loop) -> index
// CHECK-DAG:         [[LOOP_1_:%.+]] = krnl.define_loops 1
// CHECK:             krnl.iterate([[LOOP_1_]]) with ([[LOOP_1_]] -> [[I_1_:%.+]] = 0 to 3){
// CHECK-DAG:           [[VAR_4_:%.+]] = krnl.get_induction_var_value([[LOOP_1_]]) : (!krnl.loop) -> index
// CHECK-DAG:           [[LOOP_2_:%.+]] = krnl.define_loops 1
// CHECK:               krnl.iterate([[LOOP_2_]]) with ([[LOOP_2_]] -> [[I_2_:%.+]] = 0 to 5){
// CHECK-DAG:             [[VAR_6_:%.+]] = krnl.get_induction_var_value([[LOOP_2_]]) : (!krnl.loop) -> index
// CHECK-DAG:             [[LOOP_3_:%.+]] = krnl.define_loops 1
// CHECK:                 krnl.iterate([[LOOP_3_]]) with ([[LOOP_3_]] -> [[I_3_:%.+]] = 0 to 2){
// CHECK:                   [[VAR_8_:%.+]] = krnl.get_induction_var_value([[LOOP_3_]]) : (!krnl.loop) -> index
// CHECK:                   [[VAR_9_:%.+]] = affine.apply [[MAP_2_]]([[VAR_8_]])
// CHECK:                   [[VAR_10_:%.+]] = krnl.get_linear_offset_index [[PARAM_0_]] at {{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_9_]]{{.}} : memref<?x3x5x77xf16, #map>
// CHECK-DAG:               [[VAR_11_:%.+]] = affine.apply [[MAP_3_]]([[VAR_10_]])
// CHECK-DAG:               [[VAR_12_:%.+]] = krnl.get_linear_offset_index [[PARAM_1_]] at {{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[CST_0_]]{{.}} : memref<?x3x5x1xf16, #map>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:               [[VAR_13_:%.+]] = affine.apply [[MAP_3_]]([[VAR_12_]])
// CHECK-DAG:               [[VAR_14_:%.+]] = affine.apply [[MAP_4_]]([[VAR_12_]])
// CHECK:                   [[LOAD_VAR_reinterpret_cast_1_MEM_:%.+]] = krnl.load [[VAR_reinterpret_cast_1_]]{{.}}[[VAR_13_]], [[VAR_14_]]{{.}} : memref<2x64xf16>
// CHECK:                   [[VAR_16_:%.+]] = vector.broadcast [[LOAD_VAR_reinterpret_cast_1_MEM_]] : f16 to vector<8xf16>
// CHECK:                   [[VAR_output1_:%.+]], [[VAR_output2_:%.+]] = "zlow.vec_dlf16_to_f32"([[VAR_16_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:               [[RES_1_:%.+]] = memref.alloc() {{.*}}: memref<1x8xf32>
// CHECK-DAG:               [[VAR_17_:%.+]] = affine.apply [[MAP_5_]]([[VAR_8_]])
// CHECK:                   [[VAR_18_:%.+]] = arith.cmpi sge, [[VAR_17_]], [[CST_0_]] : index
// CHECK:                   scf.if [[VAR_18_]] {
// CHECK:                     [[LOAD_VAR_reinterpret_cast_MEM_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_11_]], [[CST_0_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[VAR_output1_3_:%.+]], [[VAR_output2_4_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:                 [[VAR_20_:%.+]] = arith.divf [[VAR_output1_3_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_21_:%.+]] = arith.divf [[VAR_output2_4_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_22_:%.+]] = affine.apply [[MAP_2_]]([[VAR_8_]])
// CHECK:                     vector.store [[VAR_20_]], [[RES_]]{{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_22_]]{{.}} : memref<?x3x5x77xf32>, vector<4xf32>
// CHECK:                     [[VAR_23_:%.+]] = arith.addi [[VAR_22_]], [[CST_4_]] : index
// CHECK:                     vector.store [[VAR_21_]], [[RES_]]{{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_23_]]{{.}} : memref<?x3x5x77xf32>, vector<4xf32>
// CHECK:                     [[LOAD_VAR_reinterpret_cast_MEM_1_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_11_]], [[CST_8_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[VAR_output1_5_:%.+]], [[VAR_output2_6_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_1_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:                 [[VAR_25_:%.+]] = arith.divf [[VAR_output1_5_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_26_:%.+]] = arith.divf [[VAR_output2_6_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_27_:%.+]] = affine.apply [[MAP_6_]]([[VAR_8_]])
// CHECK:                     vector.store [[VAR_25_]], [[RES_]]{{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_27_]]{{.}} : memref<?x3x5x77xf32>, vector<4xf32>
// CHECK:                     [[VAR_28_:%.+]] = arith.addi [[VAR_27_]], [[CST_4_]] : index
// CHECK:                     vector.store [[VAR_26_]], [[RES_]]{{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_28_]]{{.}} : memref<?x3x5x77xf32>, vector<4xf32>
// CHECK:                     [[LOAD_VAR_reinterpret_cast_MEM_2_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_11_]], [[CST_16_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[VAR_output1_7_:%.+]], [[VAR_output2_8_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_2_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:                 [[VAR_30_:%.+]] = arith.divf [[VAR_output1_7_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_31_:%.+]] = arith.divf [[VAR_output2_8_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_32_:%.+]] = affine.apply [[MAP_7_]]([[VAR_8_]])
// CHECK:                     vector.store [[VAR_30_]], [[RES_]]{{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_32_]]{{.}} : memref<?x3x5x77xf32>, vector<4xf32>
// CHECK:                     [[VAR_33_:%.+]] = arith.addi [[VAR_32_]], [[CST_4_]] : index
// CHECK:                     vector.store [[VAR_31_]], [[RES_]]{{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_33_]]{{.}} : memref<?x3x5x77xf32>, vector<4xf32>
// CHECK:                     [[LOAD_VAR_reinterpret_cast_MEM_3_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_11_]], [[CST_24_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[VAR_output1_9_:%.+]], [[VAR_output2_10_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_3_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:                 [[VAR_35_:%.+]] = arith.divf [[VAR_output1_9_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_36_:%.+]] = arith.divf [[VAR_output2_10_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_37_:%.+]] = affine.apply [[MAP_8_]]([[VAR_8_]])
// CHECK:                     vector.store [[VAR_35_]], [[RES_]]{{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_37_]]{{.}} : memref<?x3x5x77xf32>, vector<4xf32>
// CHECK:                     [[VAR_38_:%.+]] = arith.addi [[VAR_37_]], [[CST_4_]] : index
// CHECK:                     vector.store [[VAR_36_]], [[RES_]]{{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_38_]]{{.}} : memref<?x3x5x77xf32>, vector<4xf32>
// CHECK:                     [[LOAD_VAR_reinterpret_cast_MEM_4_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_11_]], [[CST_32_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[VAR_output1_11_:%.+]], [[VAR_output2_12_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_4_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:                 [[VAR_40_:%.+]] = arith.divf [[VAR_output1_11_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_41_:%.+]] = arith.divf [[VAR_output2_12_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_42_:%.+]] = affine.apply [[MAP_9_]]([[VAR_8_]])
// CHECK:                     vector.store [[VAR_40_]], [[RES_]]{{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_42_]]{{.}} : memref<?x3x5x77xf32>, vector<4xf32>
// CHECK:                     [[VAR_43_:%.+]] = arith.addi [[VAR_42_]], [[CST_4_]] : index
// CHECK:                     vector.store [[VAR_41_]], [[RES_]]{{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_43_]]{{.}} : memref<?x3x5x77xf32>, vector<4xf32>
// CHECK:                     [[LOAD_VAR_reinterpret_cast_MEM_5_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_11_]], [[CST_40_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[VAR_output1_13_:%.+]], [[VAR_output2_14_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_5_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:                 [[VAR_45_:%.+]] = arith.divf [[VAR_output1_13_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_46_:%.+]] = arith.divf [[VAR_output2_14_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_47_:%.+]] = affine.apply [[MAP_10_]]([[VAR_8_]])
// CHECK:                     vector.store [[VAR_45_]], [[RES_]]{{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_47_]]{{.}} : memref<?x3x5x77xf32>, vector<4xf32>
// CHECK:                     [[VAR_48_:%.+]] = arith.addi [[VAR_47_]], [[CST_4_]] : index
// CHECK:                     vector.store [[VAR_46_]], [[RES_]]{{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_48_]]{{.}} : memref<?x3x5x77xf32>, vector<4xf32>
// CHECK:                     [[LOAD_VAR_reinterpret_cast_MEM_6_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_11_]], [[CST_48_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[VAR_output1_15_:%.+]], [[VAR_output2_16_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_6_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:                 [[VAR_50_:%.+]] = arith.divf [[VAR_output1_15_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_51_:%.+]] = arith.divf [[VAR_output2_16_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_52_:%.+]] = affine.apply [[MAP_11_]]([[VAR_8_]])
// CHECK:                     vector.store [[VAR_50_]], [[RES_]]{{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_52_]]{{.}} : memref<?x3x5x77xf32>, vector<4xf32>
// CHECK:                     [[VAR_53_:%.+]] = arith.addi [[VAR_52_]], [[CST_4_]] : index
// CHECK:                     vector.store [[VAR_51_]], [[RES_]]{{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_53_]]{{.}} : memref<?x3x5x77xf32>, vector<4xf32>
// CHECK:                     [[LOAD_VAR_reinterpret_cast_MEM_7_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_11_]], [[CST_56_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[VAR_output1_17_:%.+]], [[VAR_output2_18_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_7_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:                 [[VAR_55_:%.+]] = arith.divf [[VAR_output1_17_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_56_:%.+]] = arith.divf [[VAR_output2_18_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_57_:%.+]] = affine.apply [[MAP_12_]]([[VAR_8_]])
// CHECK:                     vector.store [[VAR_55_]], [[RES_]]{{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_57_]]{{.}} : memref<?x3x5x77xf32>, vector<4xf32>
// CHECK:                     [[VAR_58_:%.+]] = arith.addi [[VAR_57_]], [[CST_4_]] : index
// CHECK:                     vector.store [[VAR_56_]], [[RES_]]{{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_58_]]{{.}} : memref<?x3x5x77xf32>, vector<4xf32>
// CHECK:                   } else {
// CHECK:                     [[LOAD_VAR_reinterpret_cast_MEM_8_:%.+]] = affine.apply [[MAP_13_]]([[VAR_8_]])
// CHECK:                     scf.for [[I_4_:%.+]] = [[CST_0_]] to [[LOAD_VAR_reinterpret_cast_MEM_8_]] step [[CST_8_]] {
// CHECK:                       [[LOAD_VAR_reinterpret_cast_MEM_9_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_11_]], [[I_4_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                       [[VAR_output1_5_1_:%.+]], [[VAR_output2_6_1_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_9_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:                   [[VAR_25_1_:%.+]] = arith.divf [[VAR_output1_5_1_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-DAG:                   [[VAR_26_1_:%.+]] = arith.divf [[VAR_output2_6_1_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-DAG:                   [[VAR_27_1_:%.+]] = affine.apply [[MAP_14_]]([[I_4_]], [[VAR_8_]])
// CHECK:                       vector.store [[VAR_25_1_]], [[RES_]]{{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_27_1_]]{{.}} : memref<?x3x5x77xf32>, vector<4xf32>
// CHECK:                       [[VAR_28_1_:%.+]] = arith.addi [[VAR_27_1_]], [[CST_4_]] : index
// CHECK:                       vector.store [[VAR_26_1_]], [[RES_]]{{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_28_1_]]{{.}} : memref<?x3x5x77xf32>, vector<4xf32>
// CHECK:                     }
// CHECK:                     [[VAR_20_1_:%.+]] = affine.apply [[MAP_15_]]([[VAR_8_]])
// CHECK:                     [[LOAD_VAR_reinterpret_cast_MEM_10_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_11_]], [[VAR_20_1_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[VAR_output1_3_1_:%.+]], [[VAR_output2_4_1_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_10_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:                 [[VAR_22_1_:%.+]] = arith.divf [[VAR_output1_3_1_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_23_1_:%.+]] = arith.divf [[VAR_output2_4_1_]], [[VAR_output1_]] : vector<4xf32>
// CHECK:                     vector.store [[VAR_22_1_]], [[RES_1_]]{{.}}[[CST_0_]], [[CST_0_]]{{.}} : memref<1x8xf32>, vector<4xf32>
// CHECK:                     vector.store [[VAR_23_1_]], [[RES_1_]]{{.}}[[CST_0_]], [[CST_4_]]{{.}} : memref<1x8xf32>, vector<4xf32>
// CHECK:                     scf.for [[I_5_:%.+]] = [[CST_0_]] to [[CST_5_]] step [[CST_1_]] {
// CHECK-DAG:                   [[LOAD_VAR_reinterpret_cast_MEM_9_:%.+]] = krnl.load [[RES_1_]]{{.}}[[CST_0_]], [[I_5_]]{{.}} : memref<1x8xf32>
// CHECK-DAG:                   [[VAR_25_2_:%.+]] = affine.apply [[MAP_16_]]([[I_5_]])
// CHECK:                       krnl.store [[LOAD_VAR_reinterpret_cast_MEM_9_]], [[RES_]]{{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_25_2_]]{{.}} : memref<?x3x5x77xf32>
// CHECK:                     }
// CHECK:                   }
// CHECK:                 }
// CHECK:               }
// CHECK:             }
// CHECK:           }
// CHECK:           return [[RES_]] : memref<?x3x5x77xf32>
// CHECK:         }
}

// -----

// Same; normal / normal inputs, stick output.
func.func @test_onnx_max_ztensor_nns(%arg0: tensor<?x3x5x7xf32>, %arg1: tensor<?x3x5x1xf32>) -> tensor<?x3x5x7xf16, #zhigh.layout<{dataLayout = "4D"}>> {
  %0 = "onnx.Max"(%arg0, %arg1) : (tensor<?x3x5x7xf32>, tensor<?x3x5x1xf32>) -> tensor<?x3x5x7xf16, #zhigh.layout<{dataLayout = "4D"}>>
  return %0 : tensor<?x3x5x7xf16, #zhigh.layout<{dataLayout = "4D"}>>

// mlir2FileCheck.py
// CHECK-DAG:   [[MAP_0_:#.+]] = affine_map<(d0, d1, d2, d3) -> (d0, d3 floordiv 64, d1, d2 floordiv 32, d2 mod 32, d3 mod 64)>
// CHECK-DAG:   [[MAP_1_:#.+]] = affine_map<()[s0, s1] -> (s1, s0)>
// CHECK-DAG:   [[MAP_2_:#.+]] = affine_map<(d0) -> (d0 * 64)>
// CHECK-DAG:   [[MAP_3_:#.+]] = affine_map<(d0) -> (d0 floordiv 64)>
// CHECK-DAG:   [[MAP_4_:#.+]] = affine_map<(d0) -> (d0 * -64 + 7)>
// CHECK-DAG:   [[MAP_5_:#.+]] = affine_map<(d0, d1) -> (d0 + d1 * 64)>
// CHECK-LABEL:  func.func @test_onnx_max_ztensor_nns
}

// -----

// Test where the last dim has 2 64 iters, 1 8 iter, and one 1 iter.

func.func @test_onnx_min_ztensor_sss_big(%arg0: tensor<?x3x5x137xf16, #zhigh.layout<{dataLayout = "4D"}>>, %arg1: tensor<?x3x5x1xf16, #zhigh.layout<{dataLayout = "4D"}>>) -> tensor<?x3x5x137xf16, #zhigh.layout<{dataLayout = "4D"}>> {
  %0 = "onnx.Min"(%arg0, %arg1) : (tensor<?x3x5x137xf16, #zhigh.layout<{dataLayout = "4D"}>>, tensor<?x3x5x1xf16, #zhigh.layout<{dataLayout = "4D"}>>) -> tensor<?x3x5x137xf16, #zhigh.layout<{dataLayout = "4D"}>>
  return %0 : tensor<?x3x5x137xf16, #zhigh.layout<{dataLayout = "4D"}>>

// mlir2FileCheck.py
// CHECK-DAG:   [[MAP_0_:#.+]] = affine_map<(d0, d1, d2, d3) -> (d0, d3 floordiv 64, d1, d2 floordiv 32, d2 mod 32, d3 mod 64)>
// CHECK-DAG:   [[MAP_1_:#.+]] = affine_map<()[s0, s1] -> (s1, s0)>
// CHECK-DAG:   [[MAP_2_:#.+]] = affine_map<(d0) -> (d0 * 64)>
// CHECK-DAG:   [[MAP_3_:#.+]] = affine_map<(d0) -> (d0 floordiv 64)>
// CHECK-DAG:   [[MAP_4_:#.+]] = affine_map<(d0) -> (d0 mod 64)>
// CHECK-DAG:   [[MAP_5_:#.+]] = affine_map<(d0) -> (d0 * -64 + 73)>
// CHECK-DAG:   [[MAP_6_:#.+]] = affine_map<(d0) -> (d0 * -64 + 137)>
// CHECK-LABEL:  func.func @test_onnx_min_ztensor_sss_big
// CHECK-SAME:   ([[PARAM_0_:%.+]]: memref<?x3x5x137xf16, #map>, [[PARAM_1_:%.+]]: memref<?x3x5x1xf16, #map>) -> memref<?x3x5x137xf16, #map> {
// CHECK-DAG:       [[CST_56_:%.+]] = arith.constant 56 : index
// CHECK-DAG:       [[CST_48_:%.+]] = arith.constant 48 : index
// CHECK-DAG:       [[CST_40_:%.+]] = arith.constant 40 : index
// CHECK-DAG:       [[CST_32_:%.+]] = arith.constant 32 : index
// CHECK-DAG:       [[CST_24_:%.+]] = arith.constant 24 : index
// CHECK-DAG:       [[CST_16_:%.+]] = arith.constant 16 : index
// CHECK-DAG:       [[VAR_cst_:%.+]] = arith.constant dense<-8.57315738E+9> : vector<4xf32>
// CHECK-DAG:       [[VAR_cst_0_:%.+]] = arith.constant dense<8.57315738E+9> : vector<4xf32>
// CHECK-DAG:       [[CST_8_:%.+]] = arith.constant 8 : index
// CHECK-DAG:       [[CST_0_:%.+]] = arith.constant 0 : index
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:       [[VAR_dim_:%.+]] = memref.dim [[PARAM_0_]], [[CST_0_]] : memref<?x3x5x137xf16, #map>
// CHECK-DAG:       [[VAR_dim_1_:%.+]] = memref.dim [[PARAM_1_]], [[CST_0_]] : memref<?x3x5x1xf16, #map>
// CHECK:           [[VAR_0_:%.+]] = affine.max [[MAP_1_]](){{.}}[[VAR_dim_]], [[VAR_dim_1_]]{{.}}
// CHECK-DAG:       [[RES_:%.+]] = memref.alloc([[VAR_0_]]) {{.*}}: memref<?x3x5x137xf16, #map>
// CHECK-DAG:       [[VAR_reinterpret_cast_:%.+]] = memref.reinterpret_cast [[PARAM_0_]] to offset: [0], sizes: [2, 64], strides: [64, 1] : memref<?x3x5x137xf16, #map> to memref<2x64xf16>
// CHECK-DAG:       [[VAR_reinterpret_cast_2_:%.+]] = memref.reinterpret_cast [[PARAM_1_]] to offset: [0], sizes: [2, 64], strides: [64, 1] : memref<?x3x5x1xf16, #map> to memref<2x64xf16>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:       [[VAR_reinterpret_cast_3_:%.+]] = memref.reinterpret_cast [[RES_]] to offset: [0], sizes: [2, 64], strides: [64, 1] : memref<?x3x5x137xf16, #map> to memref<2x64xf16>
// CHECK-DAG:       [[LOOP_0_:%.+]] = krnl.define_loops 1
// CHECK:           krnl.iterate([[LOOP_0_]]) with ([[LOOP_0_]] -> [[I_0_:%.+]] = 0 to [[VAR_0_]]){
// CHECK-DAG:         [[VAR_2_:%.+]] = krnl.get_induction_var_value([[LOOP_0_]]) : (!krnl.loop) -> index
// CHECK-DAG:         [[LOOP_1_:%.+]] = krnl.define_loops 1
// CHECK:             krnl.iterate([[LOOP_1_]]) with ([[LOOP_1_]] -> [[I_1_:%.+]] = 0 to 3){
// CHECK-DAG:           [[VAR_4_:%.+]] = krnl.get_induction_var_value([[LOOP_1_]]) : (!krnl.loop) -> index
// CHECK-DAG:           [[LOOP_2_:%.+]] = krnl.define_loops 1
// CHECK:               krnl.iterate([[LOOP_2_]]) with ([[LOOP_2_]] -> [[I_2_:%.+]] = 0 to 5){
// CHECK-DAG:             [[VAR_6_:%.+]] = krnl.get_induction_var_value([[LOOP_2_]]) : (!krnl.loop) -> index
// CHECK-DAG:             [[LOOP_3_:%.+]] = krnl.define_loops 1
// CHECK:                 krnl.iterate([[LOOP_3_]]) with ([[LOOP_3_]] -> [[I_3_:%.+]] = 0 to 3){
// CHECK:                   [[VAR_8_:%.+]] = krnl.get_induction_var_value([[LOOP_3_]]) : (!krnl.loop) -> index
// CHECK:                   [[VAR_9_:%.+]] = affine.apply [[MAP_2_]]([[VAR_8_]])
// CHECK:                   [[VAR_10_:%.+]] = krnl.get_linear_offset_index [[PARAM_0_]] at {{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_9_]]{{.}} : memref<?x3x5x137xf16, #map>
// CHECK-DAG:               [[VAR_11_:%.+]] = affine.apply [[MAP_3_]]([[VAR_10_]])
// CHECK-DAG:               [[VAR_12_:%.+]] = krnl.get_linear_offset_index [[PARAM_1_]] at {{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[CST_0_]]{{.}} : memref<?x3x5x1xf16, #map>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:               [[VAR_13_:%.+]] = affine.apply [[MAP_3_]]([[VAR_12_]])
// CHECK-DAG:               [[VAR_14_:%.+]] = affine.apply [[MAP_4_]]([[VAR_12_]])
// CHECK:                   [[LOAD_VAR_reinterpret_cast_2_MEM_:%.+]] = krnl.load [[VAR_reinterpret_cast_2_]]{{.}}[[VAR_13_]], [[VAR_14_]]{{.}} : memref<2x64xf16>
// CHECK:                   [[VAR_16_:%.+]] = vector.broadcast [[LOAD_VAR_reinterpret_cast_2_MEM_]] : f16 to vector<8xf16>
// CHECK:                   [[VAR_output1_:%.+]], [[VAR_output2_:%.+]] = "zlow.vec_dlf16_to_f32"([[VAR_16_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK:                   [[VAR_17_:%.+]] = krnl.get_linear_offset_index [[RES_]] at {{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_9_]]{{.}} : memref<?x3x5x137xf16, #map>
// CHECK-DAG:               [[VAR_18_:%.+]] = affine.apply [[MAP_3_]]([[VAR_17_]])
// CHECK-DAG:               [[VAR_19_:%.+]] = affine.apply [[MAP_5_]]([[VAR_8_]])
// CHECK:                   [[VAR_20_:%.+]] = arith.cmpi sge, [[VAR_19_]], [[CST_0_]] : index
// CHECK:                   scf.if [[VAR_20_]] {
// CHECK:                     [[LOAD_VAR_reinterpret_cast_MEM_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_11_]], [[CST_0_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[VAR_output1_4_:%.+]], [[VAR_output2_5_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:                 [[VAR_22_:%.+]] = arith.minnumf [[VAR_output1_4_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_23_:%.+]] = arith.minnumf [[VAR_output2_5_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_24_:%.+]] = arith.minnumf [[VAR_22_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_25_:%.+]] = arith.minnumf [[VAR_23_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_26_:%.+]] = arith.maxnumf [[VAR_24_]], [[VAR_cst_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_27_:%.+]] = arith.maxnumf [[VAR_25_]], [[VAR_cst_]] : vector<4xf32>
// CHECK:                     [[VAR_28_:%.+]] = "zlow.vec_f32_to_dlf16"([[VAR_26_]], [[VAR_27_]]) : (vector<4xf32>, vector<4xf32>) -> vector<8xf16>
// CHECK:                     vector.store [[VAR_28_]], [[VAR_reinterpret_cast_3_]]{{.}}[[VAR_18_]], [[CST_0_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[LOAD_VAR_reinterpret_cast_MEM_1_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_11_]], [[CST_8_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[VAR_output1_6_:%.+]], [[VAR_output2_7_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_1_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:                 [[VAR_30_:%.+]] = arith.minnumf [[VAR_output1_6_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_31_:%.+]] = arith.minnumf [[VAR_output2_7_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_32_:%.+]] = arith.minnumf [[VAR_30_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_33_:%.+]] = arith.minnumf [[VAR_31_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_34_:%.+]] = arith.maxnumf [[VAR_32_]], [[VAR_cst_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_35_:%.+]] = arith.maxnumf [[VAR_33_]], [[VAR_cst_]] : vector<4xf32>
// CHECK:                     [[VAR_36_:%.+]] = "zlow.vec_f32_to_dlf16"([[VAR_34_]], [[VAR_35_]]) : (vector<4xf32>, vector<4xf32>) -> vector<8xf16>
// CHECK:                     vector.store [[VAR_36_]], [[VAR_reinterpret_cast_3_]]{{.}}[[VAR_18_]], [[CST_8_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[LOAD_VAR_reinterpret_cast_MEM_2_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_11_]], [[CST_16_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[VAR_output1_8_:%.+]], [[VAR_output2_9_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_2_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:                 [[VAR_38_:%.+]] = arith.minnumf [[VAR_output1_8_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_39_:%.+]] = arith.minnumf [[VAR_output2_9_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_40_:%.+]] = arith.minnumf [[VAR_38_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_41_:%.+]] = arith.minnumf [[VAR_39_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_42_:%.+]] = arith.maxnumf [[VAR_40_]], [[VAR_cst_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_43_:%.+]] = arith.maxnumf [[VAR_41_]], [[VAR_cst_]] : vector<4xf32>
// CHECK:                     [[VAR_44_:%.+]] = "zlow.vec_f32_to_dlf16"([[VAR_42_]], [[VAR_43_]]) : (vector<4xf32>, vector<4xf32>) -> vector<8xf16>
// CHECK:                     vector.store [[VAR_44_]], [[VAR_reinterpret_cast_3_]]{{.}}[[VAR_18_]], [[CST_16_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[LOAD_VAR_reinterpret_cast_MEM_3_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_11_]], [[CST_24_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[VAR_output1_10_:%.+]], [[VAR_output2_11_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_3_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:                 [[VAR_46_:%.+]] = arith.minnumf [[VAR_output1_10_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_47_:%.+]] = arith.minnumf [[VAR_output2_11_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_48_:%.+]] = arith.minnumf [[VAR_46_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_49_:%.+]] = arith.minnumf [[VAR_47_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_50_:%.+]] = arith.maxnumf [[VAR_48_]], [[VAR_cst_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_51_:%.+]] = arith.maxnumf [[VAR_49_]], [[VAR_cst_]] : vector<4xf32>
// CHECK:                     [[VAR_52_:%.+]] = "zlow.vec_f32_to_dlf16"([[VAR_50_]], [[VAR_51_]]) : (vector<4xf32>, vector<4xf32>) -> vector<8xf16>
// CHECK:                     vector.store [[VAR_52_]], [[VAR_reinterpret_cast_3_]]{{.}}[[VAR_18_]], [[CST_24_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[LOAD_VAR_reinterpret_cast_MEM_4_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_11_]], [[CST_32_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[VAR_output1_12_:%.+]], [[VAR_output2_13_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_4_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:                 [[VAR_54_:%.+]] = arith.minnumf [[VAR_output1_12_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_55_:%.+]] = arith.minnumf [[VAR_output2_13_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_56_:%.+]] = arith.minnumf [[VAR_54_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_57_:%.+]] = arith.minnumf [[VAR_55_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_58_:%.+]] = arith.maxnumf [[VAR_56_]], [[VAR_cst_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_59_:%.+]] = arith.maxnumf [[VAR_57_]], [[VAR_cst_]] : vector<4xf32>
// CHECK:                     [[VAR_60_:%.+]] = "zlow.vec_f32_to_dlf16"([[VAR_58_]], [[VAR_59_]]) : (vector<4xf32>, vector<4xf32>) -> vector<8xf16>
// CHECK:                     vector.store [[VAR_60_]], [[VAR_reinterpret_cast_3_]]{{.}}[[VAR_18_]], [[CST_32_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[LOAD_VAR_reinterpret_cast_MEM_5_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_11_]], [[CST_40_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[VAR_output1_14_:%.+]], [[VAR_output2_15_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_5_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:                 [[VAR_62_:%.+]] = arith.minnumf [[VAR_output1_14_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_63_:%.+]] = arith.minnumf [[VAR_output2_15_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_64_:%.+]] = arith.minnumf [[VAR_62_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_65_:%.+]] = arith.minnumf [[VAR_63_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_66_:%.+]] = arith.maxnumf [[VAR_64_]], [[VAR_cst_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_67_:%.+]] = arith.maxnumf [[VAR_65_]], [[VAR_cst_]] : vector<4xf32>
// CHECK:                     [[VAR_68_:%.+]] = "zlow.vec_f32_to_dlf16"([[VAR_66_]], [[VAR_67_]]) : (vector<4xf32>, vector<4xf32>) -> vector<8xf16>
// CHECK:                     vector.store [[VAR_68_]], [[VAR_reinterpret_cast_3_]]{{.}}[[VAR_18_]], [[CST_40_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[LOAD_VAR_reinterpret_cast_MEM_6_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_11_]], [[CST_48_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[VAR_output1_16_:%.+]], [[VAR_output2_17_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_6_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:                 [[VAR_70_:%.+]] = arith.minnumf [[VAR_output1_16_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_71_:%.+]] = arith.minnumf [[VAR_output2_17_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_72_:%.+]] = arith.minnumf [[VAR_70_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_73_:%.+]] = arith.minnumf [[VAR_71_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_74_:%.+]] = arith.maxnumf [[VAR_72_]], [[VAR_cst_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_75_:%.+]] = arith.maxnumf [[VAR_73_]], [[VAR_cst_]] : vector<4xf32>
// CHECK:                     [[VAR_76_:%.+]] = "zlow.vec_f32_to_dlf16"([[VAR_74_]], [[VAR_75_]]) : (vector<4xf32>, vector<4xf32>) -> vector<8xf16>
// CHECK:                     vector.store [[VAR_76_]], [[VAR_reinterpret_cast_3_]]{{.}}[[VAR_18_]], [[CST_48_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[LOAD_VAR_reinterpret_cast_MEM_7_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_11_]], [[CST_56_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[VAR_output1_18_:%.+]], [[VAR_output2_19_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_7_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:                 [[VAR_78_:%.+]] = arith.minnumf [[VAR_output1_18_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_79_:%.+]] = arith.minnumf [[VAR_output2_19_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_80_:%.+]] = arith.minnumf [[VAR_78_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_81_:%.+]] = arith.minnumf [[VAR_79_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_82_:%.+]] = arith.maxnumf [[VAR_80_]], [[VAR_cst_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_83_:%.+]] = arith.maxnumf [[VAR_81_]], [[VAR_cst_]] : vector<4xf32>
// CHECK:                     [[VAR_84_:%.+]] = "zlow.vec_f32_to_dlf16"([[VAR_82_]], [[VAR_83_]]) : (vector<4xf32>, vector<4xf32>) -> vector<8xf16>
// CHECK:                     vector.store [[VAR_84_]], [[VAR_reinterpret_cast_3_]]{{.}}[[VAR_18_]], [[CST_56_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                   } else {
// CHECK:                     [[LOAD_VAR_reinterpret_cast_MEM_8_:%.+]] = affine.apply [[MAP_6_]]([[VAR_8_]])
// CHECK:                     scf.for [[I_4_:%.+]] = [[CST_0_]] to [[LOAD_VAR_reinterpret_cast_MEM_8_]] step [[CST_8_]] {
// CHECK:                       [[LOAD_VAR_reinterpret_cast_MEM_9_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_11_]], [[I_4_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                       [[VAR_output1_4_1_:%.+]], [[VAR_output2_5_1_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_9_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:                   [[VAR_23_1_:%.+]] = arith.minnumf [[VAR_output1_4_1_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-DAG:                   [[VAR_24_1_:%.+]] = arith.minnumf [[VAR_output2_5_1_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                   [[VAR_25_1_:%.+]] = arith.minnumf [[VAR_23_1_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-DAG:                   [[VAR_26_1_:%.+]] = arith.minnumf [[VAR_24_1_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                   [[VAR_27_1_:%.+]] = arith.maxnumf [[VAR_25_1_]], [[VAR_cst_]] : vector<4xf32>
// CHECK-DAG:                   [[VAR_28_1_:%.+]] = arith.maxnumf [[VAR_26_1_]], [[VAR_cst_]] : vector<4xf32>
// CHECK:                       [[LOAD_VAR_reinterpret_cast_MEM_1_:%.+]] = "zlow.vec_f32_to_dlf16"([[VAR_27_1_]], [[VAR_28_1_]]) : (vector<4xf32>, vector<4xf32>) -> vector<8xf16>
// CHECK:                       vector.store [[LOAD_VAR_reinterpret_cast_MEM_1_]], [[VAR_reinterpret_cast_3_]]{{.}}[[VAR_18_]], [[I_4_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     }
// CHECK:                   }
// CHECK:                 }
// CHECK:               }
// CHECK:             }
// CHECK:           }
// CHECK:           return [[RES_]] : memref<?x3x5x137xf16, #map>
// CHECK:         }
}

// -----

// Same as above, but normal output

func.func @test_onnx_mod_ztensor_ssn_big(%arg0: tensor<?x3x5x137xf16, #zhigh.layout<{dataLayout = "4D"}>>, %arg1: tensor<?x3x5x1xf16, #zhigh.layout<{dataLayout = "4D"}>>) -> tensor<?x3x5x137xf32> {
  %0 = "onnx.Mod"(%arg0, %arg1)  {fmod = 1 : si64} : (tensor<?x3x5x137xf16, #zhigh.layout<{dataLayout = "4D"}>>, tensor<?x3x5x1xf16, #zhigh.layout<{dataLayout = "4D"}>>) -> tensor<?x3x5x137xf32>
  return %0 : tensor<?x3x5x137xf32>

// mlir2FileCheck.py
// CHECK-DAG:   [[MAP_0_:#.+]] = affine_map<(d0, d1, d2, d3) -> (d0, d3 floordiv 64, d1, d2 floordiv 32, d2 mod 32, d3 mod 64)>
// CHECK-DAG:   [[MAP_1_:#.+]] = affine_map<()[s0, s1] -> (s1, s0)>
// CHECK-DAG:   [[MAP_2_:#.+]] = affine_map<(d0) -> (d0 * 64)>
// CHECK-DAG:   [[MAP_3_:#.+]] = affine_map<(d0) -> (d0 floordiv 64)>
// CHECK-DAG:   [[MAP_4_:#.+]] = affine_map<(d0) -> (d0 mod 64)>
// CHECK-DAG:   [[MAP_5_:#.+]] = affine_map<(d0) -> (d0 * -64 + 73)>
// CHECK-DAG:   [[MAP_6_:#.+]] = affine_map<(d0) -> (d0 * 64 + 8)>
// CHECK-DAG:   [[MAP_7_:#.+]] = affine_map<(d0) -> (d0 * 64 + 16)>
// CHECK-DAG:   [[MAP_8_:#.+]] = affine_map<(d0) -> (d0 * 64 + 24)>
// CHECK-DAG:   [[MAP_9_:#.+]] = affine_map<(d0) -> (d0 * 64 + 32)>
// CHECK-DAG:   [[MAP_10_:#.+]] = affine_map<(d0) -> (d0 * 64 + 40)>
// CHECK-DAG:   [[MAP_11_:#.+]] = affine_map<(d0) -> (d0 * 64 + 48)>
// CHECK-DAG:   [[MAP_12_:#.+]] = affine_map<(d0) -> (d0 * 64 + 56)>
// CHECK-DAG:   [[MAP_13_:#.+]] = affine_map<(d0) -> (d0 * -64 + 130)>
// CHECK-DAG:   [[MAP_14_:#.+]] = affine_map<(d0, d1) -> (d0 + d1 * 64)>
// CHECK-DAG:   [[MAP_15_:#.+]] = affine_map<(d0) -> (d0 * -64 + 136)>
// CHECK-LABEL:  func.func @test_onnx_mod_ztensor_ssn_big
// CHECK-SAME:   ([[PARAM_0_:%.+]]: memref<?x3x5x137xf16, #map>, [[PARAM_1_:%.+]]: memref<?x3x5x1xf16, #map>) -> memref<?x3x5x137xf32> {
// CHECK-DAG:       [[CST_136_:%.+]] = arith.constant 136 : index
// CHECK-DAG:       [[CST_56_:%.+]] = arith.constant 56 : index
// CHECK-DAG:       [[CST_48_:%.+]] = arith.constant 48 : index
// CHECK-DAG:       [[CST_40_:%.+]] = arith.constant 40 : index
// CHECK-DAG:       [[CST_32_:%.+]] = arith.constant 32 : index
// CHECK-DAG:       [[CST_24_:%.+]] = arith.constant 24 : index
// CHECK-DAG:       [[CST_16_:%.+]] = arith.constant 16 : index
// CHECK-DAG:       [[CST_8_:%.+]] = arith.constant 8 : index
// CHECK-DAG:       [[CST_4_:%.+]] = arith.constant 4 : index
// CHECK-DAG:       [[CST_0_:%.+]] = arith.constant 0 : index
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:       [[VAR_dim_:%.+]] = memref.dim [[PARAM_0_]], [[CST_0_]] : memref<?x3x5x137xf16, #map>
// CHECK-DAG:       [[VAR_dim_0_:%.+]] = memref.dim [[PARAM_1_]], [[CST_0_]] : memref<?x3x5x1xf16, #map>
// CHECK:           [[VAR_0_:%.+]] = affine.max [[MAP_1_]](){{.}}[[VAR_dim_]], [[VAR_dim_0_]]{{.}}
// CHECK-DAG:       [[RES_:%.+]] = memref.alloc([[VAR_0_]]) {{.*}}: memref<?x3x5x137xf32>
// CHECK-DAG:       [[VAR_reinterpret_cast_:%.+]] = memref.reinterpret_cast [[PARAM_0_]] to offset: [0], sizes: [2, 64], strides: [64, 1] : memref<?x3x5x137xf16, #map> to memref<2x64xf16>
// CHECK-DAG:       [[VAR_reinterpret_cast_1_:%.+]] = memref.reinterpret_cast [[PARAM_1_]] to offset: [0], sizes: [2, 64], strides: [64, 1] : memref<?x3x5x1xf16, #map> to memref<2x64xf16>
// CHECK-DAG:       [[LOOP_0_:%.+]] = krnl.define_loops 1
// CHECK:           krnl.iterate([[LOOP_0_]]) with ([[LOOP_0_]] -> [[I_0_:%.+]] = 0 to [[VAR_0_]]){
// CHECK-DAG:         [[VAR_2_:%.+]] = krnl.get_induction_var_value([[LOOP_0_]]) : (!krnl.loop) -> index
// CHECK-DAG:         [[LOOP_1_:%.+]] = krnl.define_loops 1
// CHECK:             krnl.iterate([[LOOP_1_]]) with ([[LOOP_1_]] -> [[I_1_:%.+]] = 0 to 3){
// CHECK-DAG:           [[VAR_4_:%.+]] = krnl.get_induction_var_value([[LOOP_1_]]) : (!krnl.loop) -> index
// CHECK-DAG:           [[LOOP_2_:%.+]] = krnl.define_loops 1
// CHECK:               krnl.iterate([[LOOP_2_]]) with ([[LOOP_2_]] -> [[I_2_:%.+]] = 0 to 5){
// CHECK-DAG:             [[VAR_6_:%.+]] = krnl.get_induction_var_value([[LOOP_2_]]) : (!krnl.loop) -> index
// CHECK-DAG:             [[LOOP_3_:%.+]] = krnl.define_loops 1
// CHECK:                 krnl.iterate([[LOOP_3_]]) with ([[LOOP_3_]] -> [[I_3_:%.+]] = 0 to 3){
// CHECK:                   [[VAR_8_:%.+]] = krnl.get_induction_var_value([[LOOP_3_]]) : (!krnl.loop) -> index
// CHECK:                   [[VAR_9_:%.+]] = affine.apply [[MAP_2_]]([[VAR_8_]])
// CHECK:                   [[VAR_10_:%.+]] = krnl.get_linear_offset_index [[PARAM_0_]] at {{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_9_]]{{.}} : memref<?x3x5x137xf16, #map>
// CHECK-DAG:               [[VAR_11_:%.+]] = affine.apply [[MAP_3_]]([[VAR_10_]])
// CHECK-DAG:               [[VAR_12_:%.+]] = krnl.get_linear_offset_index [[PARAM_1_]] at {{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[CST_0_]]{{.}} : memref<?x3x5x1xf16, #map>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:               [[VAR_13_:%.+]] = affine.apply [[MAP_3_]]([[VAR_12_]])
// CHECK-DAG:               [[VAR_14_:%.+]] = affine.apply [[MAP_4_]]([[VAR_12_]])
// CHECK:                   [[LOAD_VAR_reinterpret_cast_1_MEM_:%.+]] = krnl.load [[VAR_reinterpret_cast_1_]]{{.}}[[VAR_13_]], [[VAR_14_]]{{.}} : memref<2x64xf16>
// CHECK:                   [[VAR_16_:%.+]] = vector.broadcast [[LOAD_VAR_reinterpret_cast_1_MEM_]] : f16 to vector<8xf16>
// CHECK:                   [[VAR_output1_:%.+]], [[VAR_output2_:%.+]] = "zlow.vec_dlf16_to_f32"([[VAR_16_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK-DAG:               [[RES_1_:%.+]] = memref.alloc() {{.*}}: memref<1x8xf32>
// CHECK-DAG:               [[VAR_17_:%.+]] = affine.apply [[MAP_5_]]([[VAR_8_]])
// CHECK:                   [[VAR_18_:%.+]] = arith.cmpi sge, [[VAR_17_]], [[CST_0_]] : index
// CHECK:                   scf.if [[VAR_18_]] {
// CHECK:                     [[LOAD_VAR_reinterpret_cast_MEM_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_11_]], [[CST_0_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[VAR_output1_3_:%.+]], [[VAR_output2_4_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK:                     [[VAR_20_:%.+]] = arith.remf [[VAR_output1_3_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_21_:%.+]] = math.copysign [[VAR_20_]], [[VAR_output1_3_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_22_:%.+]] = arith.remf [[VAR_output2_4_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_23_:%.+]] = math.copysign [[VAR_22_]], [[VAR_output2_4_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_24_:%.+]] = affine.apply [[MAP_2_]]([[VAR_8_]])
// CHECK:                     vector.store [[VAR_21_]], [[RES_]]{{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_24_]]{{.}} : memref<?x3x5x137xf32>, vector<4xf32>
// CHECK:                     [[VAR_25_:%.+]] = arith.addi [[VAR_24_]], [[CST_4_]] : index
// CHECK:                     vector.store [[VAR_23_]], [[RES_]]{{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_25_]]{{.}} : memref<?x3x5x137xf32>, vector<4xf32>
// CHECK:                     [[LOAD_VAR_reinterpret_cast_MEM_1_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_11_]], [[CST_8_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[VAR_output1_5_:%.+]], [[VAR_output2_6_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_1_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK:                     [[VAR_27_:%.+]] = arith.remf [[VAR_output1_5_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_28_:%.+]] = math.copysign [[VAR_27_]], [[VAR_output1_5_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_29_:%.+]] = arith.remf [[VAR_output2_6_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_30_:%.+]] = math.copysign [[VAR_29_]], [[VAR_output2_6_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_31_:%.+]] = affine.apply [[MAP_6_]]([[VAR_8_]])
// CHECK:                     vector.store [[VAR_28_]], [[RES_]]{{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_31_]]{{.}} : memref<?x3x5x137xf32>, vector<4xf32>
// CHECK:                     [[VAR_32_:%.+]] = arith.addi [[VAR_31_]], [[CST_4_]] : index
// CHECK:                     vector.store [[VAR_30_]], [[RES_]]{{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_32_]]{{.}} : memref<?x3x5x137xf32>, vector<4xf32>
// CHECK:                     [[LOAD_VAR_reinterpret_cast_MEM_2_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_11_]], [[CST_16_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[VAR_output1_7_:%.+]], [[VAR_output2_8_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_2_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK:                     [[VAR_34_:%.+]] = arith.remf [[VAR_output1_7_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_35_:%.+]] = math.copysign [[VAR_34_]], [[VAR_output1_7_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_36_:%.+]] = arith.remf [[VAR_output2_8_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_37_:%.+]] = math.copysign [[VAR_36_]], [[VAR_output2_8_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_38_:%.+]] = affine.apply [[MAP_7_]]([[VAR_8_]])
// CHECK:                     vector.store [[VAR_35_]], [[RES_]]{{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_38_]]{{.}} : memref<?x3x5x137xf32>, vector<4xf32>
// CHECK:                     [[VAR_39_:%.+]] = arith.addi [[VAR_38_]], [[CST_4_]] : index
// CHECK:                     vector.store [[VAR_37_]], [[RES_]]{{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_39_]]{{.}} : memref<?x3x5x137xf32>, vector<4xf32>
// CHECK:                     [[LOAD_VAR_reinterpret_cast_MEM_3_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_11_]], [[CST_24_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[VAR_output1_9_:%.+]], [[VAR_output2_10_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_3_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK:                     [[VAR_41_:%.+]] = arith.remf [[VAR_output1_9_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_42_:%.+]] = math.copysign [[VAR_41_]], [[VAR_output1_9_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_43_:%.+]] = arith.remf [[VAR_output2_10_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_44_:%.+]] = math.copysign [[VAR_43_]], [[VAR_output2_10_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_45_:%.+]] = affine.apply [[MAP_8_]]([[VAR_8_]])
// CHECK:                     vector.store [[VAR_42_]], [[RES_]]{{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_45_]]{{.}} : memref<?x3x5x137xf32>, vector<4xf32>
// CHECK:                     [[VAR_46_:%.+]] = arith.addi [[VAR_45_]], [[CST_4_]] : index
// CHECK:                     vector.store [[VAR_44_]], [[RES_]]{{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_46_]]{{.}} : memref<?x3x5x137xf32>, vector<4xf32>
// CHECK:                     [[LOAD_VAR_reinterpret_cast_MEM_4_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_11_]], [[CST_32_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[VAR_output1_11_:%.+]], [[VAR_output2_12_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_4_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK:                     [[VAR_48_:%.+]] = arith.remf [[VAR_output1_11_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_49_:%.+]] = math.copysign [[VAR_48_]], [[VAR_output1_11_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_50_:%.+]] = arith.remf [[VAR_output2_12_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_51_:%.+]] = math.copysign [[VAR_50_]], [[VAR_output2_12_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_52_:%.+]] = affine.apply [[MAP_9_]]([[VAR_8_]])
// CHECK:                     vector.store [[VAR_49_]], [[RES_]]{{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_52_]]{{.}} : memref<?x3x5x137xf32>, vector<4xf32>
// CHECK:                     [[VAR_53_:%.+]] = arith.addi [[VAR_52_]], [[CST_4_]] : index
// CHECK:                     vector.store [[VAR_51_]], [[RES_]]{{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_53_]]{{.}} : memref<?x3x5x137xf32>, vector<4xf32>
// CHECK:                     [[LOAD_VAR_reinterpret_cast_MEM_5_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_11_]], [[CST_40_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[VAR_output1_13_:%.+]], [[VAR_output2_14_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_5_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK:                     [[VAR_55_:%.+]] = arith.remf [[VAR_output1_13_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_56_:%.+]] = math.copysign [[VAR_55_]], [[VAR_output1_13_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_57_:%.+]] = arith.remf [[VAR_output2_14_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_58_:%.+]] = math.copysign [[VAR_57_]], [[VAR_output2_14_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_59_:%.+]] = affine.apply [[MAP_10_]]([[VAR_8_]])
// CHECK:                     vector.store [[VAR_56_]], [[RES_]]{{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_59_]]{{.}} : memref<?x3x5x137xf32>, vector<4xf32>
// CHECK:                     [[VAR_60_:%.+]] = arith.addi [[VAR_59_]], [[CST_4_]] : index
// CHECK:                     vector.store [[VAR_58_]], [[RES_]]{{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_60_]]{{.}} : memref<?x3x5x137xf32>, vector<4xf32>
// CHECK:                     [[LOAD_VAR_reinterpret_cast_MEM_6_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_11_]], [[CST_48_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[VAR_output1_15_:%.+]], [[VAR_output2_16_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_6_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK:                     [[VAR_62_:%.+]] = arith.remf [[VAR_output1_15_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_63_:%.+]] = math.copysign [[VAR_62_]], [[VAR_output1_15_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_64_:%.+]] = arith.remf [[VAR_output2_16_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_65_:%.+]] = math.copysign [[VAR_64_]], [[VAR_output2_16_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_66_:%.+]] = affine.apply [[MAP_11_]]([[VAR_8_]])
// CHECK:                     vector.store [[VAR_63_]], [[RES_]]{{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_66_]]{{.}} : memref<?x3x5x137xf32>, vector<4xf32>
// CHECK:                     [[VAR_67_:%.+]] = arith.addi [[VAR_66_]], [[CST_4_]] : index
// CHECK:                     vector.store [[VAR_65_]], [[RES_]]{{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_67_]]{{.}} : memref<?x3x5x137xf32>, vector<4xf32>
// CHECK:                     [[LOAD_VAR_reinterpret_cast_MEM_7_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_11_]], [[CST_56_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[VAR_output1_17_:%.+]], [[VAR_output2_18_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_7_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK:                     [[VAR_69_:%.+]] = arith.remf [[VAR_output1_17_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_70_:%.+]] = math.copysign [[VAR_69_]], [[VAR_output1_17_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_71_:%.+]] = arith.remf [[VAR_output2_18_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                 [[VAR_72_:%.+]] = math.copysign [[VAR_71_]], [[VAR_output2_18_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_73_:%.+]] = affine.apply [[MAP_12_]]([[VAR_8_]])
// CHECK:                     vector.store [[VAR_70_]], [[RES_]]{{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_73_]]{{.}} : memref<?x3x5x137xf32>, vector<4xf32>
// CHECK:                     [[VAR_74_:%.+]] = arith.addi [[VAR_73_]], [[CST_4_]] : index
// CHECK:                     vector.store [[VAR_72_]], [[RES_]]{{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_74_]]{{.}} : memref<?x3x5x137xf32>, vector<4xf32>
// CHECK:                   } else {
// CHECK:                     [[LOAD_VAR_reinterpret_cast_MEM_8_:%.+]] = affine.apply [[MAP_13_]]([[VAR_8_]])
// CHECK:                     scf.for [[I_4_:%.+]] = [[CST_0_]] to [[LOAD_VAR_reinterpret_cast_MEM_8_]] step [[CST_8_]] {
// CHECK:                       [[LOAD_VAR_reinterpret_cast_MEM_9_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_11_]], [[I_4_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                       [[VAR_output1_5_1_:%.+]], [[VAR_output2_6_1_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_9_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK:                       [[VAR_28_1_:%.+]] = arith.remf [[VAR_output1_5_1_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-DAG:                   [[VAR_29_1_:%.+]] = math.copysign [[VAR_28_1_]], [[VAR_output1_5_1_]] : vector<4xf32>
// CHECK-DAG:                   [[VAR_30_1_:%.+]] = arith.remf [[VAR_output2_6_1_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:                   [[VAR_31_1_:%.+]] = math.copysign [[VAR_30_1_]], [[VAR_output2_6_1_]] : vector<4xf32>
// CHECK-DAG:                   [[VAR_32_1_:%.+]] = affine.apply [[MAP_14_]]([[I_4_]], [[VAR_8_]])
// CHECK:                       vector.store [[VAR_29_1_]], [[RES_]]{{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[VAR_32_1_]]{{.}} : memref<?x3x5x137xf32>, vector<4xf32>
// CHECK:                       [[LOAD_VAR_reinterpret_cast_MEM_2_:%.+]] = arith.addi [[VAR_32_1_]], [[CST_4_]] : index
// CHECK:                       vector.store [[VAR_31_1_]], [[RES_]]{{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[LOAD_VAR_reinterpret_cast_MEM_2_]]{{.}} : memref<?x3x5x137xf32>, vector<4xf32>
// CHECK:                     }
// CHECK:                     [[VAR_20_1_:%.+]] = affine.apply [[MAP_15_]]([[VAR_8_]])
// CHECK:                     [[LOAD_VAR_reinterpret_cast_MEM_10_:%.+]] = vector.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_11_]], [[VAR_20_1_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                     [[VAR_output1_3_1_:%.+]], [[VAR_output2_4_1_:%.+]] = "zlow.vec_dlf16_to_f32"([[LOAD_VAR_reinterpret_cast_MEM_10_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK:                     [[VAR_22_1_:%.+]] = arith.remf [[VAR_output1_3_1_]], [[VAR_output1_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_23_1_:%.+]] = math.copysign [[VAR_22_1_]], [[VAR_output1_3_1_]] : vector<4xf32>
// CHECK-DAG:                 [[VAR_24_1_:%.+]] = arith.remf [[VAR_output2_4_1_]], [[VAR_output1_]] : vector<4xf32>
// CHECK:                     [[VAR_25_1_:%.+]] = math.copysign [[VAR_24_1_]], [[VAR_output2_4_1_]] : vector<4xf32>
// CHECK:                     vector.store [[VAR_23_1_]], [[RES_1_]]{{.}}[[CST_0_]], [[CST_0_]]{{.}} : memref<1x8xf32>, vector<4xf32>
// CHECK:                     vector.store [[VAR_25_1_]], [[RES_1_]]{{.}}[[CST_0_]], [[CST_4_]]{{.}} : memref<1x8xf32>, vector<4xf32>
// CHECK:                     [[LOAD_VAR_reinterpret_cast_MEM_1_:%.+]] = krnl.load [[RES_1_]]{{.}}[[CST_0_]], [[CST_0_]]{{.}} : memref<1x8xf32>
// CHECK:                     krnl.store [[LOAD_VAR_reinterpret_cast_MEM_1_]], [[RES_]]{{.}}[[VAR_2_]], [[VAR_4_]], [[VAR_6_]], [[CST_136_]]{{.}} : memref<?x3x5x137xf32>
// CHECK:                   }
// CHECK:                 }
// CHECK:               }
// CHECK:             }
// CHECK:           }
// CHECK:           return [[RES_]] : memref<?x3x5x137xf32>
// CHECK:         }
}

// -----


func.func @test_add_with_scalar(%arg0: tensor<256x32x1xf32>, %arg1: tensor<f32>) -> tensor<256x32x1xf32> {
  %0 = "zhigh.Stick"(%arg0) {layout = "3DS"} : (tensor<256x32x1xf32>) -> tensor<256x32x1xf16, #zhigh.layout<{dataLayout = "3DS"}>>
  %1 = "zhigh.Add"(%0, %0) : (tensor<256x32x1xf16, #zhigh.layout<{dataLayout = "3DS"}>>, tensor<256x32x1xf16, #zhigh.layout<{dataLayout = "3DS"}>>) -> tensor<256x32x1xf16, #zhigh.layout<{dataLayout = "3DS"}>>
  %2 = "onnx.Add"(%1, %arg1) {onnx_node_name = "onnx.Add_1"} : (tensor<256x32x1xf16, #zhigh.layout<{dataLayout = "3DS"}>>, tensor<f32>) -> tensor<256x32x1xf16, #zhigh.layout<{dataLayout = "3DS"}>>
  %3 = "zhigh.Add"(%2, %0) : (tensor<256x32x1xf16, #zhigh.layout<{dataLayout = "3DS"}>>, tensor<256x32x1xf16, #zhigh.layout<{dataLayout = "3DS"}>>) -> tensor<256x32x1xf16, #zhigh.layout<{dataLayout = "3DS"}>>
  %4 = "zhigh.Unstick"(%3) : (tensor<256x32x1xf16, #zhigh.layout<{dataLayout = "3DS"}>>) -> tensor<256x32x1xf32>
  return %4 : tensor<256x32x1xf32>

// mlir2FileCheck.py
// CHECK-DAG:   [[MAP_0_:#.+]] = affine_map<(d0, d1, d2) -> (d0, d2 floordiv 64, 0, d1 floordiv 32, d1 mod 32, d2 mod 64)>
// CHECK-DAG:   [[MAP_1_:#.+]] = affine_map<(d0) -> (d0 floordiv 64)>
// CHECK-DAG:   [[MAP_2_:#.+]] = affine_map<(d0) -> (d0 mod 64)>
// CHECK-DAG:   [[MAP_3_:#.+]] = affine_map<(d0) -> (d0 * -64 + 1)>
// CHECK-LABEL:  func.func @test_add_with_scalar
// CHECK-SAME:   ([[PARAM_0_:%.+]]: memref<256x32x1xf32>, [[PARAM_1_:%.+]]: memref<f32>) -> memref<256x32x1xf32> {
// CHECK-DAG:       [[VAR_cst_:%.+]] = arith.constant dense<-8.57315738E+9> : vector<4xf32>
// CHECK-DAG:       [[VAR_cst_0_:%.+]] = arith.constant dense<8.57315738E+9> : vector<4xf32>
// CHECK-DAG:       [[CST_1_:%.+]] = arith.constant 1 : i64
// CHECK-DAG:       [[CST_32_:%.+]] = arith.constant 32 : i64
// CHECK-DAG:       [[CST_256_:%.+]] = arith.constant 256 : i64
// CHECK-DAG:       [[CST_8_:%.+]] = arith.constant 8 : index
// CHECK-DAG:       [[CST_2_:%.+]] = arith.constant 2 : index
// CHECK-DAG:       [[CST_0_:%.+]] = arith.constant 0 : index
// CHECK-DAG:       [[CST_1_1_:%.+]] = arith.constant 1 : index
// CHECK-DAG:       [[RES_:%.+]] = memref.alloc() {{.*}}: memref<256x32x1xf16, #map>
// CHECK:           "zlow.stick"([[PARAM_0_]], [[RES_]]) <{layout = "3DS"}> : (memref<256x32x1xf32>, memref<256x32x1xf16, #map>) -> ()
// CHECK-DAG:       [[RES_1_:%.+]] = memref.alloc() {{.*}}: memref<256x32x1xf16, #map>
// CHECK-DAG:       [[RES_2_:%.+]] = memref.alloc() {{.*}}: memref<3xi64>
// CHECK:           krnl.store [[CST_256_]], [[RES_2_]]{{.}}[[CST_0_]]{{.}} : memref<3xi64>
// CHECK:           krnl.store [[CST_32_]], [[RES_2_]]{{.}}[[CST_1_1_]]{{.}} : memref<3xi64>
// CHECK:           krnl.store [[CST_1_]], [[RES_2_]]{{.}}[[CST_2_]]{{.}} : memref<3xi64>
// CHECK:           "zlow.add"([[RES_]], [[RES_]], [[RES_2_]], [[RES_1_]]) <{layout = "3DS"}> : (memref<256x32x1xf16, #map>, memref<256x32x1xf16, #map>, memref<3xi64>, memref<256x32x1xf16, #map>) -> ()
// CHECK-DAG:       [[RES_3_:%.+]] = memref.alloc() {{.*}}: memref<256x32x1xf16, #map>
// CHECK-DAG:       [[VAR_reinterpret_cast_:%.+]] = memref.reinterpret_cast [[RES_1_]] to offset: [0], sizes: [2, 64], strides: [64, 1] : memref<256x32x1xf16, #map> to memref<2x64xf16>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:       [[VAR_reinterpret_cast_4_:%.+]] = memref.reinterpret_cast [[RES_3_]] to offset: [0], sizes: [2, 64], strides: [64, 1] : memref<256x32x1xf16, #map> to memref<2x64xf16>
// CHECK-DAG:       [[LOOP_0_:%.+]] = krnl.define_loops 1
// CHECK:           krnl.iterate([[LOOP_0_]]) with ([[LOOP_0_]] -> [[I_0_:%.+]] = 0 to 256){
// CHECK-DAG:         [[VAR_1_:%.+]] = krnl.get_induction_var_value([[LOOP_0_]]) : (!krnl.loop) -> index
// CHECK-DAG:         [[LOOP_1_:%.+]] = krnl.define_loops 1
// CHECK:             krnl.iterate([[LOOP_1_]]) with ([[LOOP_1_]] -> [[I_1_:%.+]] = 0 to 32){
// CHECK-DAG:           [[VAR_3_:%.+]] = krnl.get_induction_var_value([[LOOP_1_]]) : (!krnl.loop) -> index
// CHECK-DAG:           [[LOOP_2_:%.+]] = krnl.define_loops 1
// CHECK:               krnl.iterate([[LOOP_2_]]) with ([[LOOP_2_]] -> [[I_2_:%.+]] = 0 to 1){
// CHECK-DAG:             [[VAR_5_:%.+]] = krnl.get_induction_var_value([[LOOP_2_]]) : (!krnl.loop) -> index
// CHECK-DAG:             [[VAR_6_:%.+]] = krnl.get_linear_offset_index [[RES_1_]] at {{.}}[[VAR_1_]], [[VAR_3_]], [[CST_0_]]{{.}} : memref<256x32x1xf16, #map>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:             [[VAR_7_:%.+]] = affine.apply [[MAP_1_]]([[VAR_6_]])
// CHECK-DAG:             [[VAR_8_:%.+]] = affine.apply [[MAP_2_]]([[VAR_6_]])
// CHECK:                 [[LOAD_VAR_reinterpret_cast_MEM_:%.+]] = krnl.load [[VAR_reinterpret_cast_]]{{.}}[[VAR_7_]], [[VAR_8_]]{{.}} : memref<2x64xf16>
// CHECK:                 [[VAR_10_:%.+]] = vector.broadcast [[LOAD_VAR_reinterpret_cast_MEM_]] : f16 to vector<8xf16>
// CHECK:                 [[VAR_output1_:%.+]], [[VAR_output2_:%.+]] = "zlow.vec_dlf16_to_f32"([[VAR_10_]]) : (vector<8xf16>) -> (vector<4xf32>, vector<4xf32>)
// CHECK:                 [[LOAD_PARAM_1_MEM_:%.+]] = krnl.load [[PARAM_1_]][] : memref<f32>
// CHECK-DAG:             [[VAR_12_:%.+]] = vector.broadcast [[LOAD_PARAM_1_MEM_]] : f32 to vector<4xf32>
// CHECK-DAG:             [[VAR_13_:%.+]] = krnl.get_linear_offset_index [[RES_3_]] at {{.}}[[VAR_1_]], [[VAR_3_]], [[CST_0_]]{{.}} : memref<256x32x1xf16, #map>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:             [[VAR_14_:%.+]] = affine.apply [[MAP_1_]]([[VAR_13_]])
// CHECK-DAG:             [[VAR_15_:%.+]] = affine.apply [[MAP_3_]]([[VAR_5_]])
// CHECK:                 scf.for [[I_3_:%.+]] = [[CST_0_]] to [[VAR_15_]] step [[CST_8_]] {
// CHECK-DAG:               [[VAR_16_:%.+]] = arith.addf [[VAR_output1_]], [[VAR_12_]] : vector<4xf32>
// CHECK-DAG:               [[VAR_17_:%.+]] = arith.addf [[VAR_output1_]], [[VAR_12_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:               [[VAR_18_:%.+]] = arith.minnumf [[VAR_16_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-DAG:               [[VAR_19_:%.+]] = arith.minnumf [[VAR_17_]], [[VAR_cst_0_]] : vector<4xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:               [[VAR_20_:%.+]] = arith.maxnumf [[VAR_18_]], [[VAR_cst_]] : vector<4xf32>
// CHECK-DAG:               [[VAR_21_:%.+]] = arith.maxnumf [[VAR_19_]], [[VAR_cst_]] : vector<4xf32>
// CHECK:                   [[VAR_22_:%.+]] = "zlow.vec_f32_to_dlf16"([[VAR_20_]], [[VAR_21_]]) : (vector<4xf32>, vector<4xf32>) -> vector<8xf16>
// CHECK:                   vector.store [[VAR_22_]], [[VAR_reinterpret_cast_4_]]{{.}}[[VAR_14_]], [[I_3_]]{{.}} : memref<2x64xf16>, vector<8xf16>
// CHECK:                 }
// CHECK:               }
// CHECK:             }
// CHECK:           }
// CHECK-DAG:       [[RES_4_:%.+]] = memref.alloc() {{.*}}: memref<256x32x1xf16, #map>
// CHECK-DAG:       [[RES_5_:%.+]] = memref.alloc() {{.*}}: memref<3xi64>
// CHECK:           krnl.store [[CST_256_]], [[RES_5_]]{{.}}[[CST_0_]]{{.}} : memref<3xi64>
// CHECK:           krnl.store [[CST_32_]], [[RES_5_]]{{.}}[[CST_1_1_]]{{.}} : memref<3xi64>
// CHECK:           krnl.store [[CST_1_]], [[RES_5_]]{{.}}[[CST_2_]]{{.}} : memref<3xi64>
// CHECK:           "zlow.add"([[RES_3_]], [[RES_]], [[RES_5_]], [[RES_4_]]) <{layout = "3DS"}> : (memref<256x32x1xf16, #map>, memref<256x32x1xf16, #map>, memref<3xi64>, memref<256x32x1xf16, #map>) -> ()
// CHECK:           [[RES_6_:%.+]] = memref.alloc() {{.*}}: memref<256x32x1xf32>
// CHECK:           "zlow.unstick"([[RES_4_]], [[RES_6_]]) <{layout = "3DS"}> : (memref<256x32x1xf16, #map>, memref<256x32x1xf32>) -> ()
// CHECK:           return [[RES_6_]] : memref<256x32x1xf32>
// CHECK:         }
}

