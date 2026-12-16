// RUN: onnx-mlir-opt --march=z17 --maccel=NNPA --nnpa-cpu-dql-scale --canonicalize %s -split-input-file | FileCheck %s

// With --nnpa-cpu-dql-scale, a dlfloat16 zhigh.QuantizedStick of an unstick
// takes the zTensor directly, for 3D and 3DS layouts only: its lowering reads
// the zTensor with the compiler generated stick code, which has no 2DS support.

// -----

func.func @test_qstick_unstick_3ds(%arg0: tensor<?x16x100xf16, #zhigh.layout<{dataLayout = "3DS"}>>) -> tensor<?x16x100xf16, #zhigh.layout<{dataLayout = "3DS", quantizedType = "DLFLOAT16"}>> {
  %none = "onnx.NoValue"() {value} : () -> none
  %0 = "zhigh.Unstick"(%arg0) : (tensor<?x16x100xf16, #zhigh.layout<{dataLayout = "3DS"}>>) -> tensor<?x16x100xf32>
  %1:3 = "zhigh.QuantizedStick"(%0, %none, %none) {layout = "3DS", quantized_type = "DLFLOAT16", sym_mode = 0 : i64} : (tensor<?x16x100xf32>, none, none) -> (tensor<?x16x100xf16, #zhigh.layout<{dataLayout = "3DS", quantizedType = "DLFLOAT16"}>>, tensor<f32>, tensor<f32>)
  return %1#0 : tensor<?x16x100xf16, #zhigh.layout<{dataLayout = "3DS", quantizedType = "DLFLOAT16"}>>

// CHECK-LABEL:  func.func @test_qstick_unstick_3ds
// CHECK-NOT:       zhigh.Unstick
// CHECK:           "zhigh.QuantizedStick"(%arg0
}

// -----

func.func @test_qstick_unstick_2ds(%arg0: tensor<?x100xf16, #zhigh.layout<{dataLayout = "2DS"}>>) -> tensor<?x100xf16, #zhigh.layout<{dataLayout = "2DS", quantizedType = "DLFLOAT16"}>> {
  %none = "onnx.NoValue"() {value} : () -> none
  %0 = "zhigh.Unstick"(%arg0) : (tensor<?x100xf16, #zhigh.layout<{dataLayout = "2DS"}>>) -> tensor<?x100xf32>
  %1:3 = "zhigh.QuantizedStick"(%0, %none, %none) {layout = "2DS", quantized_type = "DLFLOAT16", sym_mode = 0 : i64} : (tensor<?x100xf32>, none, none) -> (tensor<?x100xf16, #zhigh.layout<{dataLayout = "2DS", quantizedType = "DLFLOAT16"}>>, tensor<f32>, tensor<f32>)
  return %1#0 : tensor<?x100xf16, #zhigh.layout<{dataLayout = "2DS", quantizedType = "DLFLOAT16"}>>

// CHECK-LABEL:  func.func @test_qstick_unstick_2ds
// CHECK:           [[VAR_0_:%.+]] = "zhigh.Unstick"(%arg0)
// CHECK:           "zhigh.QuantizedStick"([[VAR_0_]]
}
