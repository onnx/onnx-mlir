// RUN: onnx-mlir-opt --convert-onnx-to-linalg='linalg-ops=onnx.Expand' %s -split-input-file -verify-diagnostics | FileCheck %s
// RUN: onnx-mlir-opt --convert-onnx-to-linalg='linalg-ops=NONE' %s -split-input-file -verify-diagnostics | FileCheck %s --check-prefix=DISABLED

func.func @expand_rank(%input: tensor<3xf32>) -> tensor<2x3xf32> {
  %shape = "onnx.Constant"() {
    value = dense<[2, 3]> : tensor<2xi64>
  } : () -> tensor<2xi64>
  %result = "onnx.Expand"(%input, %shape) :
      (tensor<3xf32>, tensor<2xi64>) -> tensor<2x3xf32>
  return %result : tensor<2x3xf32>

  // CHECK-LABEL: func.func @expand_rank(
  // CHECK-SAME: [[INPUT:%.*]]: tensor<3xf32>
  // CHECK: [[EMPTY:%.+]] = tensor.empty() : tensor<2x3xf32>
  // CHECK-NEXT: [[RESULT:%.+]] = linalg.broadcast
  // CHECK-SAME: ins([[INPUT]] : tensor<3xf32>)
  // CHECK-SAME: outs([[EMPTY]] : tensor<2x3xf32>) dimensions = [0]
  // CHECK-NEXT: return [[RESULT]] : tensor<2x3xf32>

  // DISABLED-LABEL: func.func @expand_rank(
  // DISABLED-SAME: [[INPUT:%.*]]: tensor<3xf32>
  // DISABLED: [[SHAPE:%.+]] = onnx.Constant dense<[2, 3]> : tensor<2xi64>
  // DISABLED-NEXT: [[RESULT:%.+]] = "onnx.Expand"([[INPUT]], [[SHAPE]])
  // DISABLED-SAME: : (tensor<3xf32>, tensor<2xi64>) -> tensor<2x3xf32>
  // DISABLED-NEXT: return [[RESULT]] : tensor<2x3xf32>
}

// -----

func.func @expand_singleton(
    %input: tensor<3x1xf32>) -> tensor<2x3x4xf32> {
  %shape = "onnx.Constant"() {
    value = dense<[2, 3, 4]> : tensor<3xi64>
  } : () -> tensor<3xi64>
  %result = "onnx.Expand"(%input, %shape) :
      (tensor<3x1xf32>, tensor<3xi64>) -> tensor<2x3x4xf32>
  return %result : tensor<2x3x4xf32>

  // CHECK-LABEL: func.func @expand_singleton(
  // CHECK-SAME: [[INPUT:%.*]]: tensor<3x1xf32>
  // CHECK: [[COLLAPSED:%.+]] = tensor.collapse_shape [[INPUT]]
  // CHECK-SAME: {{\[}}[0, 1]] : tensor<3x1xf32> into tensor<3xf32>
  // CHECK-NEXT: [[EMPTY:%.+]] = tensor.empty() : tensor<2x3x4xf32>
  // CHECK-NEXT: [[RESULT:%.+]] = linalg.broadcast
  // CHECK-SAME: ins([[COLLAPSED]] : tensor<3xf32>)
  // CHECK-SAME: outs([[EMPTY]] : tensor<2x3x4xf32>) dimensions = [0, 2]
  // CHECK-NEXT: return [[RESULT]] : tensor<2x3x4xf32>
}

// -----

func.func @expand_multiple_singletons(
    %input: tensor<1x3x1x4x1xf32>) -> tensor<2x3x5x4x6xf32> {
  %shape = "onnx.Constant"() {
    value = dense<[2, 3, 5, 4, 6]> : tensor<5xi64>
  } : () -> tensor<5xi64>
  %result = "onnx.Expand"(%input, %shape) :
      (tensor<1x3x1x4x1xf32>, tensor<5xi64>) ->
      tensor<2x3x5x4x6xf32>
  return %result : tensor<2x3x5x4x6xf32>

  // CHECK-LABEL: func.func @expand_multiple_singletons(
  // CHECK-SAME: [[INPUT:%.*]]: tensor<1x3x1x4x1xf32>
  // CHECK: [[COLLAPSED:%.+]] = tensor.collapse_shape [[INPUT]]
  // CHECK-SAME: {{\[}}[0, 1, 2], [3, 4]]
  // CHECK-SAME: tensor<1x3x1x4x1xf32> into tensor<3x4xf32>
  // CHECK-NEXT: [[EMPTY:%.+]] = tensor.empty() : tensor<2x3x5x4x6xf32>
  // CHECK-NEXT: [[RESULT:%.+]] = linalg.broadcast
  // CHECK-SAME: dimensions = [0, 2, 4]
  // CHECK-NEXT: return [[RESULT]] : tensor<2x3x5x4x6xf32>
}

// -----

func.func @expand_all_singletons(
    %input: tensor<1x1xf32>) -> tensor<2x3xf32> {
  %shape = "onnx.Constant"() {
    value = dense<[2, 3]> : tensor<2xi64>
  } : () -> tensor<2xi64>
  %result = "onnx.Expand"(%input, %shape) :
      (tensor<1x1xf32>, tensor<2xi64>) -> tensor<2x3xf32>
  return %result : tensor<2x3xf32>

  // CHECK-LABEL: func.func @expand_all_singletons(
  // CHECK-SAME: [[INPUT:%.*]]: tensor<1x1xf32>
  // CHECK: [[COLLAPSED:%.+]] = tensor.collapse_shape [[INPUT]] []
  // CHECK-SAME: tensor<1x1xf32> into tensor<f32>
  // CHECK-NEXT: [[EMPTY:%.+]] = tensor.empty() : tensor<2x3xf32>
  // CHECK-NEXT: [[RESULT:%.+]] = linalg.broadcast
  // CHECK-SAME: ins([[COLLAPSED]] : tensor<f32>)
  // CHECK-SAME: dimensions = [0, 1]
  // CHECK-NEXT: return [[RESULT]] : tensor<2x3xf32>
}

// -----

func.func @expand_dynamic_leading(%input: tensor<3xf32>,
    %shape: tensor<2xi64>) -> tensor<?x3xf32> {
  %result = "onnx.Expand"(%input, %shape) :
      (tensor<3xf32>, tensor<2xi64>) -> tensor<?x3xf32>
  return %result : tensor<?x3xf32>

  // CHECK-LABEL: func.func @expand_dynamic_leading(
  // CHECK-SAME: [[INPUT:%.*]]: tensor<3xf32>, [[SHAPE:%.*]]: tensor<2xi64>
  // CHECK-DAG: [[C0:%.+]] = arith.constant 0 : index
  // CHECK: [[EXTENT_I64:%.+]] = tensor.extract [[SHAPE]]{{\[}}[[C0]]{{\]}}
  // CHECK-NEXT: [[EXTENT:%.+]] = arith.index_cast [[EXTENT_I64]]
  // CHECK-SAME: : i64 to index
  // CHECK-NEXT: [[EMPTY:%.+]] = tensor.empty([[EXTENT]])
  // CHECK-SAME: : tensor<?x3xf32>
  // CHECK-NEXT: [[RESULT:%.+]] = linalg.broadcast
  // CHECK-SAME: ins([[INPUT]] : tensor<3xf32>)
  // CHECK-SAME: dimensions = [0]
  // CHECK-NEXT: return [[RESULT]] : tensor<?x3xf32>
}

// -----

func.func @expand_dynamic_retained(
    %input: tensor<?x3xf32>) -> tensor<?x3xf32> {
  %shape = "onnx.Constant"() {
    value = dense<[1, 3]> : tensor<2xi64>
  } : () -> tensor<2xi64>
  %result = "onnx.Expand"(%input, %shape) :
      (tensor<?x3xf32>, tensor<2xi64>) -> tensor<?x3xf32>
  return %result : tensor<?x3xf32>

  // CHECK-LABEL: func.func @expand_dynamic_retained(
  // CHECK-SAME: [[INPUT:%.*]]: tensor<?x3xf32>
  // CHECK-DAG: [[C0:%.+]] = arith.constant 0 : index
  // CHECK: [[EXTENT:%.+]] = tensor.dim [[INPUT]], [[C0]]
  // CHECK-NEXT: [[EMPTY:%.+]] = tensor.empty([[EXTENT]])
  // CHECK-SAME: : tensor<?x3xf32>
  // CHECK-NEXT: [[RESULT:%.+]] = linalg.broadcast
  // CHECK-SAME: dimensions = []
  // CHECK-NEXT: return [[RESULT]] : tensor<?x3xf32>
}

// -----

func.func @expand_shorter_shape(
    %input: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %shape = "onnx.Constant"() {
    value = dense<[3]> : tensor<1xi64>
  } : () -> tensor<1xi64>
  %result = "onnx.Expand"(%input, %shape) :
      (tensor<2x3xf32>, tensor<1xi64>) -> tensor<2x3xf32>
  return %result : tensor<2x3xf32>

  // CHECK-LABEL: func.func @expand_shorter_shape(
  // CHECK-SAME: [[INPUT:%.*]]: tensor<2x3xf32>
  // CHECK: [[EMPTY:%.+]] = tensor.empty() : tensor<2x3xf32>
  // CHECK-NEXT: [[RESULT:%.+]] = linalg.broadcast
  // CHECK-SAME: ins([[INPUT]] : tensor<2x3xf32>)
  // CHECK-SAME: dimensions = []
  // CHECK-NEXT: return [[RESULT]] : tensor<2x3xf32>
}

// -----

func.func @expand_runtime_singleton_not_lowered(
    %input: tensor<?x3xf32>) -> tensor<4x3xf32> {
  %shape = "onnx.Constant"() {
    value = dense<[4, 3]> : tensor<2xi64>
  } : () -> tensor<2xi64>
  %result = "onnx.Expand"(%input, %shape) :
      (tensor<?x3xf32>, tensor<2xi64>) -> tensor<4x3xf32>
  return %result : tensor<4x3xf32>

  // CHECK-LABEL: func.func @expand_runtime_singleton_not_lowered(
  // CHECK: onnx.Expand
  // CHECK-NOT: linalg.broadcast
}

// -----

// A dynamically sized shape vector does not provide the static output-rank
// information required by linalg.broadcast's dimensions attribute.
func.func @expand_dynamic_shape_length_not_lowered(
    %input: tensor<3xf32>, %shape: tensor<?xi64>) -> tensor<?x3xf32> {
  %result = "onnx.Expand"(%input, %shape) :
      (tensor<3xf32>, tensor<?xi64>) -> tensor<?x3xf32>
  return %result : tensor<?x3xf32>

  // CHECK-LABEL: func.func @expand_dynamic_shape_length_not_lowered(
  // CHECK: onnx.Expand
  // CHECK-NOT: linalg.broadcast
}

// -----

func.func @expand_scalar(%input: tensor<f32>) -> tensor<2x3xf32> {
  %shape = "onnx.Constant"() {
    value = dense<[2, 3]> : tensor<2xi64>
  } : () -> tensor<2xi64>
  %result = "onnx.Expand"(%input, %shape) :
      (tensor<f32>, tensor<2xi64>) -> tensor<2x3xf32>
  return %result : tensor<2x3xf32>

  // CHECK-LABEL: func.func @expand_scalar(
  // CHECK-SAME: [[INPUT:%.*]]: tensor<f32>
  // CHECK: [[EMPTY:%.+]] = tensor.empty() : tensor<2x3xf32>
  // CHECK-NEXT: [[RESULT:%.+]] = linalg.broadcast
  // CHECK-SAME: ins([[INPUT]] : tensor<f32>)
  // CHECK-SAME: dimensions = [0, 1]
  // CHECK-NEXT: return [[RESULT]] : tensor<2x3xf32>
}

// -----

func.func @expand_singleton_unchanged(
    %input: tensor<1x3xf32>) -> tensor<1x3xf32> {
  %shape = "onnx.Constant"() {
    value = dense<[1, 3]> : tensor<2xi64>
  } : () -> tensor<2xi64>
  %result = "onnx.Expand"(%input, %shape) :
      (tensor<1x3xf32>, tensor<2xi64>) -> tensor<1x3xf32>
  return %result : tensor<1x3xf32>

  // CHECK-LABEL: func.func @expand_singleton_unchanged(
  // CHECK-SAME: [[INPUT:%.*]]: tensor<1x3xf32>
  // CHECK-NOT: tensor.collapse_shape
  // CHECK: [[EMPTY:%.+]] = tensor.empty() : tensor<1x3xf32>
  // CHECK-NEXT: [[RESULT:%.+]] = linalg.broadcast
  // CHECK-SAME: ins([[INPUT]] : tensor<1x3xf32>)
  // CHECK-SAME: dimensions = []
  // CHECK-NEXT: return [[RESULT]] : tensor<1x3xf32>
}

// -----

func.func @expand_dynamic_singleton(%input: tensor<1x3xf32>,
    %shape: tensor<2xi64>) -> tensor<?x3xf32> {
  %result = "onnx.Expand"(%input, %shape) :
      (tensor<1x3xf32>, tensor<2xi64>) -> tensor<?x3xf32>
  return %result : tensor<?x3xf32>

  // CHECK-LABEL: func.func @expand_dynamic_singleton(
  // CHECK-SAME: [[INPUT:%.*]]: tensor<1x3xf32>,
  // CHECK-SAME: [[SHAPE:%.*]]: tensor<2xi64>
  // CHECK-DAG: [[C0:%.+]] = arith.constant 0 : index
  // CHECK: [[COLLAPSED:%.+]] = tensor.collapse_shape [[INPUT]]
  // CHECK-SAME: {{\[}}[0, 1]] : tensor<1x3xf32> into tensor<3xf32>
  // CHECK: [[EXTENT_I64:%.+]] = tensor.extract [[SHAPE]]{{\[}}[[C0]]{{\]}}
  // CHECK-NEXT: [[EXTENT:%.+]] = arith.index_cast [[EXTENT_I64]]
  // CHECK-SAME: : i64 to index
  // CHECK-NEXT: [[EMPTY:%.+]] = tensor.empty([[EXTENT]])
  // CHECK-SAME: : tensor<?x3xf32>
  // CHECK-NEXT: [[RESULT:%.+]] = linalg.broadcast
  // CHECK-SAME: ins([[COLLAPSED]] : tensor<3xf32>)
  // CHECK-SAME: dimensions = [0]
  // CHECK-NEXT: return [[RESULT]] : tensor<?x3xf32>
}

// -----

func.func @expand_shape_operand(%input: tensor<1x3xf32>,
    %shape_source: tensor<?x3xf32>) -> tensor<?x3xf32> {
  %shape = "onnx.Shape"(%shape_source) :
      (tensor<?x3xf32>) -> tensor<2xi64>
  %result = "onnx.Expand"(%input, %shape) :
      (tensor<1x3xf32>, tensor<2xi64>) -> tensor<?x3xf32>
  return %result : tensor<?x3xf32>

  // CHECK-LABEL: func.func @expand_shape_operand(
  // CHECK-SAME: [[INPUT:%.*]]: tensor<1x3xf32>,
  // CHECK-SAME: [[SHAPE_SOURCE:%.*]]: tensor<?x3xf32>
  // CHECK-DAG: [[C0:%.+]] = arith.constant 0 : index
  // CHECK: [[SHAPE:%.+]] = "onnx.Shape"([[SHAPE_SOURCE]])
  // CHECK: [[COLLAPSED:%.+]] = tensor.collapse_shape [[INPUT]]
  // CHECK-SAME: {{\[}}[0, 1]] : tensor<1x3xf32> into tensor<3xf32>
  // CHECK: [[EXTENT_I64:%.+]] = tensor.extract [[SHAPE]]{{\[}}[[C0]]{{\]}}
  // CHECK-NEXT: [[EXTENT:%.+]] = arith.index_cast [[EXTENT_I64]]
  // CHECK-NEXT: [[EMPTY:%.+]] = tensor.empty([[EXTENT]])
  // CHECK-NEXT: [[RESULT:%.+]] = linalg.broadcast
  // CHECK-SAME: dimensions = [0]
  // CHECK-NEXT: return [[RESULT]] : tensor<?x3xf32>
}

// -----

func.func @expand_conflicting_result_type(
    %input: tensor<1xf32>) -> tensor<1xf32> {
  %shape = "onnx.Constant"() {
    value = dense<[4]> : tensor<1xi64>
  } : () -> tensor<1xi64>
  %result = "onnx.Expand"(%input, %shape) :
      (tensor<1xf32>, tensor<1xi64>) -> tensor<1xf32>
  return %result : tensor<1xf32>

  // CHECK-LABEL: func.func @expand_conflicting_result_type(
  // CHECK: onnx.Expand
  // CHECK-NOT: linalg.broadcast
}

// -----

func.func @expand_shorter_runtime_shape(%input: tensor<2x3x1xf32>,
    %shape: tensor<1xi64>) -> tensor<2x3x?xf32> {
  %result = "onnx.Expand"(%input, %shape) :
      (tensor<2x3x1xf32>, tensor<1xi64>) -> tensor<2x3x?xf32>
  return %result : tensor<2x3x?xf32>

  // CHECK-LABEL: func.func @expand_shorter_runtime_shape(
  // CHECK-SAME: [[INPUT:%.*]]: tensor<2x3x1xf32>, [[SHAPE:%.*]]: tensor<1xi64>
  // CHECK-DAG: [[C0:%.+]] = arith.constant 0 : index
  // CHECK-DAG: [[COLLAPSED:%.+]] = tensor.collapse_shape [[INPUT]]
  // CHECK: [[EXTENT_I64:%.+]] = tensor.extract [[SHAPE]]{{\[}}[[C0]]{{\]}}
  // CHECK-NEXT: [[EXTENT:%.+]] = arith.index_cast [[EXTENT_I64]] : i64 to index
  // CHECK-NEXT: [[EMPTY:%.+]] = tensor.empty([[EXTENT]]) : tensor<2x3x?xf32>
  // CHECK-NEXT: [[RESULT:%.+]] = linalg.broadcast
  // CHECK-SAME: ins([[COLLAPSED]] : tensor<2x3xf32>)
  // CHECK-SAME: outs([[EMPTY]] : tensor<2x3x?xf32>) dimensions = [2]
  // CHECK-NEXT: return [[RESULT]] : tensor<2x3x?xf32>
}

// -----

func.func @expand_static_retained_dynamic_result(%input: tensor<3xf32>)
    -> tensor<2x?xf32> {
  %shape = onnx.Constant dense<[2, 3]> : tensor<2xi64>
  %result = "onnx.Expand"(%input, %shape) :
      (tensor<3xf32>, tensor<2xi64>) -> tensor<2x?xf32>
  return %result : tensor<2x?xf32>

  // CHECK-LABEL: func.func @expand_static_retained_dynamic_result(
  // CHECK-SAME: [[INPUT:%.*]]: tensor<3xf32>
  // CHECK: [[EMPTY:%.+]] = tensor.empty() : tensor<2x3xf32>
  // CHECK-NEXT: [[BROADCAST:%.+]] = linalg.broadcast
  // CHECK-SAME: ins([[INPUT]] : tensor<3xf32>)
  // CHECK-SAME: outs([[EMPTY]] : tensor<2x3xf32>) dimensions = [0]
  // CHECK-NEXT: [[RESULT:%.+]] = tensor.cast [[BROADCAST]] : tensor<2x3xf32> to tensor<2x?xf32>
  // CHECK-NEXT: return [[RESULT]] : tensor<2x?xf32>
}

// -----

func.func @expand_dynamic_retained_static_result(%input: tensor<?x3xf32>)
    -> tensor<4x3xf32> {
  %shape = onnx.Constant dense<[1, 3]> : tensor<2xi64>
  %result = "onnx.Expand"(%input, %shape) :
      (tensor<?x3xf32>, tensor<2xi64>) -> tensor<4x3xf32>
  return %result : tensor<4x3xf32>

  // CHECK-LABEL: func.func @expand_dynamic_retained_static_result(
  // CHECK-SAME: [[INPUT:%.*]]: tensor<?x3xf32>
  // CHECK: [[C0:%.+]] = arith.constant 0 : index
  // CHECK-NEXT: [[EXTENT:%.+]] = tensor.dim [[INPUT]], [[C0]] : tensor<?x3xf32>
  // CHECK-NEXT: [[EMPTY:%.+]] = tensor.empty([[EXTENT]]) : tensor<?x3xf32>
  // CHECK-NEXT: [[BROADCAST:%.+]] = linalg.broadcast
  // CHECK-SAME: ins([[INPUT]] : tensor<?x3xf32>)
  // CHECK-SAME: outs([[EMPTY]] : tensor<?x3xf32>) dimensions = []
  // CHECK-NEXT: [[RESULT:%.+]] = tensor.cast [[BROADCAST]] : tensor<?x3xf32> to tensor<4x3xf32>
  // CHECK-NEXT: return [[RESULT]] : tensor<4x3xf32>
}

// -----

func.func @expand_empty_shape(%input: tensor<?x3xf32>) -> tensor<?x3xf32> {
  %shape = onnx.Constant dense<> : tensor<0xi64>
  %result = "onnx.Expand"(%input, %shape) :
      (tensor<?x3xf32>, tensor<0xi64>) -> tensor<?x3xf32>
  return %result : tensor<?x3xf32>

  // CHECK-LABEL: func.func @expand_empty_shape(
  // CHECK-SAME: [[INPUT:%.*]]: tensor<?x3xf32>
  // CHECK: [[C0:%.+]] = arith.constant 0 : index
  // CHECK-NEXT: [[EXTENT:%.+]] = tensor.dim [[INPUT]], [[C0]] : tensor<?x3xf32>
  // CHECK-NEXT: [[EMPTY:%.+]] = tensor.empty([[EXTENT]]) : tensor<?x3xf32>
  // CHECK-NEXT: [[RESULT:%.+]] = linalg.broadcast
  // CHECK-SAME: ins([[INPUT]] : tensor<?x3xf32>)
  // CHECK-SAME: outs([[EMPTY]] : tensor<?x3xf32>) dimensions = []
  // CHECK-NEXT: return [[RESULT]] : tensor<?x3xf32>
}
