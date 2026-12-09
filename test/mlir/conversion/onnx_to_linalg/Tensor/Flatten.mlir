// RUN: onnx-mlir-opt --convert-onnx-to-linalg='linalg-ops=onnx.Flatten' %s -split-input-file | FileCheck %s
// GROUND-ALL: -r=--O0 -t="--O0 --linalg-ops=onnx.Flatten" --rtol=0 --atol=0

// -----

func.func @flatten_default_axis(%arg0: tensor<2x3x4xf32>)
    -> tensor<2x12xf32> {
  %0 = "onnx.Flatten"(%arg0) : (tensor<2x3x4xf32>) -> tensor<2x12xf32>
  return %0 : tensor<2x12xf32>

// CHECK-LABEL:  func.func @flatten_default_axis
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<2x3x4xf32>) -> tensor<2x12xf32> {
// CHECK:           [[VAR_collapsed_:%.+]] = tensor.collapse_shape [[PARAM_0_]] {{.}}[0], [1, 2]{{.}} : tensor<2x3x4xf32> into tensor<2x12xf32>
// CHECK:           return [[VAR_collapsed_]] : tensor<2x12xf32>
// CHECK:         }

}

// -----

// GROUND-THIS: --shape-info=0:2x3x5
func.func @flatten_negative_axis(%arg0: tensor<2x?x5xf32>)
    -> tensor<?x5xf32> {
  %0 = "onnx.Flatten"(%arg0) {axis = -1 : si64}
      : (tensor<2x?x5xf32>) -> tensor<?x5xf32>
  return %0 : tensor<?x5xf32>

// CHECK-LABEL:  func.func @flatten_negative_axis
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<2x?x5xf32>) -> tensor<?x5xf32> {
// CHECK:           [[VAR_collapsed_:%.+]] = tensor.collapse_shape [[PARAM_0_]] {{.}}[0, 1], [2]{{.}} : tensor<2x?x5xf32> into tensor<?x5xf32>
// CHECK:           return [[VAR_collapsed_]] : tensor<?x5xf32>
// CHECK:         }

}

// -----

// GROUND-THIS: --shape-info=0:2x3x4x5
func.func @flatten_dynamic(%arg0: tensor<?x?x?x?xf32>)
    -> tensor<?x?xf32> {
  %0 = "onnx.Flatten"(%arg0) {axis = 2 : si64}
      : (tensor<?x?x?x?xf32>) -> tensor<?x?xf32>
  return %0 : tensor<?x?xf32>

// CHECK-LABEL:  func.func @flatten_dynamic
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<?x?x?x?xf32>) -> tensor<?x?xf32> {
// CHECK:           [[VAR_collapsed_:%.+]] = tensor.collapse_shape [[PARAM_0_]] {{.}}[0, 1], [2, 3]{{.}} : tensor<?x?x?x?xf32> into tensor<?x?xf32>
// CHECK:           return [[VAR_collapsed_]] : tensor<?x?xf32>
// CHECK:         }

}

// -----

func.func @flatten_axis_zero(%arg0: tensor<2x3xi64>) -> tensor<1x6xi64> {
  %0 = "onnx.Flatten"(%arg0) {axis = 0 : si64}
      : (tensor<2x3xi64>) -> tensor<1x6xi64>
  return %0 : tensor<1x6xi64>

// CHECK-LABEL:  func.func @flatten_axis_zero
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<2x3xi64>) -> tensor<1x6xi64> {
// CHECK:           [[VAR_collapsed_:%.+]] = tensor.collapse_shape [[PARAM_0_]] {{.}}[0, 1]{{.}} : tensor<2x3xi64> into tensor<6xi64>
// CHECK:           [[VAR_expanded_:%.+]] = tensor.expand_shape [[VAR_collapsed_]] {{.}}[0, 1]{{.}} output_shape [1, 6] : tensor<6xi64> into tensor<1x6xi64>
// CHECK:           return [[VAR_expanded_]] : tensor<1x6xi64>
// CHECK:         }

}

// -----

// GROUND-THIS: --shape-info=0:2x3
func.func @flatten_axis_rank(%arg0: tensor<?x3xf32>) -> tensor<?x1xf32> {
  %0 = "onnx.Flatten"(%arg0) {axis = 2 : si64}
      : (tensor<?x3xf32>) -> tensor<?x1xf32>
  return %0 : tensor<?x1xf32>

// CHECK-LABEL:  func.func @flatten_axis_rank
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<?x3xf32>) -> tensor<?x1xf32> {
// CHECK-DAG:       [[CST_0_:%.+]] = arith.constant 0 : index
// CHECK-DAG:       [[VAR_collapsed_:%.+]] = tensor.collapse_shape [[PARAM_0_]] {{.}}[0, 1]{{.}} : tensor<?x3xf32> into tensor<?xf32>
// CHECK:           [[VAR_dim_:%.+]] = tensor.dim [[VAR_collapsed_]], [[CST_0_]] : tensor<?xf32>
// CHECK:           [[VAR_expanded_:%.+]] = tensor.expand_shape [[VAR_collapsed_]] {{.}}[0, 1]{{.}} output_shape {{.}}[[VAR_dim_]], 1] : tensor<?xf32> into tensor<?x1xf32>
// CHECK:           return [[VAR_expanded_]] : tensor<?x1xf32>
// CHECK:         }

}

// -----

func.func @flatten_rank_one_axis_zero(%arg0: tensor<7xf32>) -> tensor<1x7xf32> {
  %0 = "onnx.Flatten"(%arg0) {axis = 0 : si64}
      : (tensor<7xf32>) -> tensor<1x7xf32>
  return %0 : tensor<1x7xf32>

// CHECK-LABEL:  func.func @flatten_rank_one_axis_zero
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<7xf32>) -> tensor<1x7xf32> {
// CHECK-NOT:       tensor.collapse_shape
// CHECK:           [[VAR_expanded_:%.+]] = tensor.expand_shape [[PARAM_0_]] {{.}}[0, 1]{{.}} output_shape [1, 7] : tensor<7xf32> into tensor<1x7xf32>
// CHECK:           return [[VAR_expanded_]] : tensor<1x7xf32>
// CHECK:         }

}

// -----

func.func @flatten_rank_one_axis_one(%arg0: tensor<7xf32>) -> tensor<7x1xf32> {
  %0 = "onnx.Flatten"(%arg0) {axis = 1 : si64}
      : (tensor<7xf32>) -> tensor<7x1xf32>
  return %0 : tensor<7x1xf32>

// CHECK-LABEL:  func.func @flatten_rank_one_axis_one
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<7xf32>) -> tensor<7x1xf32> {
// CHECK-NOT:       tensor.collapse_shape
// CHECK:           [[VAR_expanded_:%.+]] = tensor.expand_shape [[PARAM_0_]] {{.}}[0, 1]{{.}} output_shape [7, 1] : tensor<7xf32> into tensor<7x1xf32>
// CHECK:           return [[VAR_expanded_]] : tensor<7x1xf32>
// CHECK:         }

}

// -----

func.func @flatten_rank_two_identity(%arg0: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %0 = "onnx.Flatten"(%arg0) {axis = 1 : si64}
      : (tensor<2x3xf32>) -> tensor<2x3xf32>
  return %0 : tensor<2x3xf32>

// CHECK-LABEL:  func.func @flatten_rank_two_identity
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<2x3xf32>) -> tensor<2x3xf32> {
// CHECK-NOT:       tensor.
// CHECK-NOT:       onnx.Flatten
// CHECK:           return [[PARAM_0_]] : tensor<2x3xf32>
// CHECK:         }

}

// -----

func.func @flatten_scalar(%arg0: tensor<f32>) -> tensor<1x1xf32> {
  %0 = "onnx.Flatten"(%arg0) {axis = 0 : si64}
      : (tensor<f32>) -> tensor<1x1xf32>
  return %0 : tensor<1x1xf32>

// CHECK-LABEL:  func.func @flatten_scalar
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<f32>) -> tensor<1x1xf32> {
// CHECK:           [[VAR_expanded_:%.+]] = tensor.expand_shape [[PARAM_0_]] [] output_shape [1, 1] : tensor<f32> into tensor<1x1xf32>
// CHECK:           return [[VAR_expanded_]] : tensor<1x1xf32>
// CHECK:         }

}

// -----

func.func @flatten_zero_extent(%arg0: tensor<2x0x4xf32>)
    -> tensor<2x0xf32> {
  %0 = "onnx.Flatten"(%arg0) {axis = 1 : si64}
      : (tensor<2x0x4xf32>) -> tensor<2x0xf32>
  return %0 : tensor<2x0xf32>

// CHECK-LABEL:  func.func @flatten_zero_extent
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<2x0x4xf32>) -> tensor<2x0xf32> {
// CHECK:           [[VAR_collapsed_:%.+]] = tensor.collapse_shape [[PARAM_0_]] {{.}}[0], [1, 2]{{.}} : tensor<2x0x4xf32> into tensor<2x0xf32>
// CHECK:           return [[VAR_collapsed_]] : tensor<2x0xf32>
// CHECK:         }

}

// -----

// GROUND-THIS: --shape-info=0:2x3x4
func.func @flatten_static_result(%arg0: tensor<2x?x4xf32>)
    -> tensor<2x12xf32> {
  %0 = "onnx.Flatten"(%arg0) {axis = 1 : si64}
      : (tensor<2x?x4xf32>) -> tensor<2x12xf32>
  return %0 : tensor<2x12xf32>

// CHECK-LABEL:  func.func @flatten_static_result
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<2x?x4xf32>) -> tensor<2x12xf32> {
// CHECK:           [[VAR_collapsed_:%.+]] = tensor.collapse_shape [[PARAM_0_]] {{.}}[0], [1, 2]{{.}} : tensor<2x?x4xf32> into tensor<2x?xf32>
// CHECK:           [[VAR_cast_:%.+]] = tensor.cast [[VAR_collapsed_]] : tensor<2x?xf32> to tensor<2x12xf32>
// CHECK:           return [[VAR_cast_]] : tensor<2x12xf32>
// CHECK:         }

}

// -----

func.func @flatten_dynamic_result(%arg0: tensor<2x3xf32>) -> tensor<2x?xf32> {
  %0 = "onnx.Flatten"(%arg0) {axis = 1 : si64}
      : (tensor<2x3xf32>) -> tensor<2x?xf32>
  return %0 : tensor<2x?xf32>

// CHECK-LABEL:  func.func @flatten_dynamic_result
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<2x3xf32>) -> tensor<2x?xf32> {
// CHECK:           [[VAR_cast_:%.+]] = tensor.cast [[PARAM_0_]] : tensor<2x3xf32> to tensor<2x?xf32>
// CHECK:           return [[VAR_cast_]] : tensor<2x?xf32>
// CHECK:         }

}

// -----

func.func @flatten_unranked(%arg0: tensor<*xf32>) -> tensor<?x?xf32> {
  %0 = "onnx.Flatten"(%arg0) : (tensor<*xf32>) -> tensor<?x?xf32>
  return %0 : tensor<?x?xf32>

// CHECK-LABEL:  func.func @flatten_unranked
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<*xf32>) -> tensor<?x?xf32> {
// CHECK:           [[VAR_0_:%.+]] = "onnx.Flatten"([[PARAM_0_]]) <{axis = 1 : si64}> : (tensor<*xf32>) -> tensor<?x?xf32>
// CHECK:           return [[VAR_0_]] : tensor<?x?xf32>
// CHECK:         }

}

// -----

func.func @flatten_incompatible_result(%arg0: tensor<2x3x4xf32>)
    -> tensor<6x4xf32> {
  %0 = "onnx.Flatten"(%arg0) : (tensor<2x3x4xf32>) -> tensor<6x4xf32>
  return %0 : tensor<6x4xf32>

// CHECK-LABEL:  func.func @flatten_incompatible_result
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<2x3x4xf32>) -> tensor<6x4xf32> {
// CHECK:           [[VAR_0_:%.+]] = "onnx.Flatten"([[PARAM_0_]]) <{axis = 1 : si64}> : (tensor<2x3x4xf32>) -> tensor<6x4xf32>
// CHECK:           return [[VAR_0_]] : tensor<6x4xf32>
// CHECK:         }

}
