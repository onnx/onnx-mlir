// RUN: onnx-mlir-opt --convert-onnx-to-linalg='linalg-ops=onnx.ConstantOfShape' %s -split-input-file | FileCheck %s
// RUN: onnx-mlir-opt --convert-onnx-to-linalg='linalg-ops=NONE' %s -split-input-file | FileCheck %s --check-prefix=DISABLED

// -----

func.func @constant_of_shape_dynamic(
    %shape: tensor<3xi64>) -> tensor<?x?x?xf32> {
  %0 = "onnx.ConstantOfShape"(%shape) {
    value = dense<[1.5]> : tensor<1xf32>
  } : (tensor<3xi64>) -> tensor<?x?x?xf32>
  return %0 : tensor<?x?x?xf32>

  // CHECK-LABEL: func.func @constant_of_shape_dynamic(
  // CHECK-SAME: [[SHAPE:%.*]]: tensor<3xi64>
  // CHECK-DAG: [[VALUE:%.+]] = arith.constant 1.500000e+00 : f32
  // CHECK-DAG: [[C0:%.+]] = arith.constant 0 : index
  // CHECK-DAG: [[C1:%.+]] = arith.constant 1 : index
  // CHECK-DAG: [[C2:%.+]] = arith.constant 2 : index
  // CHECK: [[D0_I64:%.+]] = tensor.extract [[SHAPE]]{{\[}}[[C0]]{{\]}}
  // CHECK-SAME: : tensor<3xi64>
  // CHECK-NEXT: [[D0:%.+]] = arith.index_cast [[D0_I64]] : i64 to index
  // CHECK-NEXT: [[D1_I64:%.+]] = tensor.extract [[SHAPE]]{{\[}}[[C1]]{{\]}}
  // CHECK-SAME: : tensor<3xi64>
  // CHECK-NEXT: [[D1:%.+]] = arith.index_cast [[D1_I64]] : i64 to index
  // CHECK-NEXT: [[D2_I64:%.+]] = tensor.extract [[SHAPE]]{{\[}}[[C2]]{{\]}}
  // CHECK-SAME: : tensor<3xi64>
  // CHECK-NEXT: [[D2:%.+]] = arith.index_cast [[D2_I64]] : i64 to index
  // CHECK-NEXT: [[EMPTY:%.+]] = tensor.empty([[D0]], [[D1]], [[D2]])
  // CHECK-SAME: : tensor<?x?x?xf32>
  // CHECK-NEXT: [[RESULT:%.+]] = linalg.fill ins([[VALUE]] : f32)
  // CHECK-SAME: outs([[EMPTY]] : tensor<?x?x?xf32>) -> tensor<?x?x?xf32>
  // CHECK-NEXT: return [[RESULT]] : tensor<?x?x?xf32>

  // DISABLED-LABEL: func.func @constant_of_shape_dynamic(
  // DISABLED-SAME: [[SHAPE:%.*]]: tensor<3xi64>
  // DISABLED-NEXT: [[RESULT:%.+]] = onnx.ConstantOfShape([[SHAPE]])
  // DISABLED-SAME: {value = dense<1.500000e+00> : tensor<1xf32>}
  // DISABLED-SAME: : (tensor<3xi64>) -> tensor<?x?x?xf32>
  // DISABLED-NEXT: return [[RESULT]] : tensor<?x?x?xf32>
}

// -----

func.func @constant_of_shape_mixed(
    %shape: tensor<3xi64>) -> tensor<2x?x4xf32> {
  %0 = "onnx.ConstantOfShape"(%shape) {
    value = dense<[-2.0]> : tensor<1xf32>
  } : (tensor<3xi64>) -> tensor<2x?x4xf32>
  return %0 : tensor<2x?x4xf32>

  // CHECK-LABEL: func.func @constant_of_shape_mixed(
  // CHECK-SAME: [[SHAPE:%.*]]: tensor<3xi64>
  // CHECK-DAG: [[VALUE:%.+]] = arith.constant -2.000000e+00 : f32
  // CHECK-DAG: [[C1:%.+]] = arith.constant 1 : index
  // CHECK-NOT: tensor.extract
  // CHECK: [[DIM_I64:%.+]] = tensor.extract [[SHAPE]]{{\[}}[[C1]]{{\]}}
  // CHECK-SAME: : tensor<3xi64>
  // CHECK-NEXT: [[DIM:%.+]] = arith.index_cast [[DIM_I64]] : i64 to index
  // CHECK-NOT: tensor.extract
  // CHECK-NEXT: [[EMPTY:%.+]] = tensor.empty([[DIM]]) : tensor<2x?x4xf32>
  // CHECK-NEXT: [[RESULT:%.+]] = linalg.fill ins([[VALUE]] : f32)
  // CHECK-SAME: outs([[EMPTY]] : tensor<2x?x4xf32>) -> tensor<2x?x4xf32>
  // CHECK-NEXT: return [[RESULT]] : tensor<2x?x4xf32>
}

// -----

func.func @constant_of_shape_default(
    %shape: tensor<2xi64>) -> tensor<2x3xf32> {
  %0 = "onnx.ConstantOfShape"(%shape) :
      (tensor<2xi64>) -> tensor<2x3xf32>
  return %0 : tensor<2x3xf32>

  // CHECK-LABEL: func.func @constant_of_shape_default(
  // CHECK: [[ZERO:%.+]] = arith.constant 0.000000e+00 : f32
  // CHECK-NOT: tensor.extract
  // CHECK-NEXT: [[EMPTY:%.+]] = tensor.empty() : tensor<2x3xf32>
  // CHECK-NEXT: [[RESULT:%.+]] = linalg.fill ins([[ZERO]] : f32)
  // CHECK-SAME: outs([[EMPTY]] : tensor<2x3xf32>) -> tensor<2x3xf32>
  // CHECK-NEXT: return [[RESULT]] : tensor<2x3xf32>
}

// -----

func.func @constant_of_shape_integer(
    %shape: tensor<2xi64>) -> tensor<?x?xi64> {
  %0 = "onnx.ConstantOfShape"(%shape) {
    value = dense<[7]> : tensor<1xi64>
  } : (tensor<2xi64>) -> tensor<?x?xi64>
  return %0 : tensor<?x?xi64>

  // CHECK-LABEL: func.func @constant_of_shape_integer(
  // CHECK-SAME: [[SHAPE:%.*]]: tensor<2xi64>
  // CHECK-DAG: [[VALUE:%.+]] = arith.constant 7 : i64
  // CHECK-DAG: [[C0:%.+]] = arith.constant 0 : index
  // CHECK-DAG: [[C1:%.+]] = arith.constant 1 : index
  // CHECK: [[D0_I64:%.+]] = tensor.extract [[SHAPE]]{{\[}}[[C0]]{{\]}}
  // CHECK-NEXT: [[D0:%.+]] = arith.index_cast [[D0_I64]] : i64 to index
  // CHECK-NEXT: [[D1_I64:%.+]] = tensor.extract [[SHAPE]]{{\[}}[[C1]]{{\]}}
  // CHECK-NEXT: [[D1:%.+]] = arith.index_cast [[D1_I64]] : i64 to index
  // CHECK-NEXT: [[EMPTY:%.+]] = tensor.empty([[D0]], [[D1]])
  // CHECK-SAME: : tensor<?x?xi64>
  // CHECK-NEXT: [[RESULT:%.+]] = linalg.fill ins([[VALUE]] : i64)
  // CHECK-SAME: outs([[EMPTY]] : tensor<?x?xi64>) -> tensor<?x?xi64>
  // CHECK-NEXT: return [[RESULT]] : tensor<?x?xi64>
}

// -----

func.func @constant_of_shape_unsigned(%shape: tensor<1xi64>) -> tensor<?xui8> {
  %0 = "onnx.ConstantOfShape"(%shape) {value = dense<255> : tensor<1xui8>}
      : (tensor<1xi64>) -> tensor<?xui8>
  return %0 : tensor<?xui8>

  // CHECK-LABEL: func.func @constant_of_shape_unsigned(
  // CHECK-SAME: [[SHAPE:%.*]]: tensor<1xi64>
  // CHECK-DAG: [[SIGNLESS:%.+]] = arith.constant -1 : i8
  // CHECK-DAG: [[C0:%.+]] = arith.constant 0 : index
  // CHECK: [[DIM_I64:%.+]] = tensor.extract [[SHAPE]]{{\[}}[[C0]]{{\]}}
  // CHECK-SAME: : tensor<1xi64>
  // CHECK-NEXT: [[DIM:%.+]] = arith.index_cast [[DIM_I64]] : i64 to index
  // CHECK-DAG: [[EMPTY:%.+]] = tensor.empty([[DIM]]) : tensor<?xui8>
  // CHECK-DAG: [[VALUE:%.+]] = builtin.unrealized_conversion_cast [[SIGNLESS]] : i8 to ui8
  // CHECK: [[RESULT:%.+]] = linalg.fill ins([[VALUE]] : ui8)
  // CHECK-SAME: outs([[EMPTY]] : tensor<?xui8>) -> tensor<?xui8>
  // CHECK-NEXT: return [[RESULT]] : tensor<?xui8>
}

// -----

func.func @constant_of_shape_boolean(
    %shape: tensor<1xi64>) -> tensor<4xi1> {
  %0 = "onnx.ConstantOfShape"(%shape) {
    value = dense<[true]> : tensor<1xi1>
  } : (tensor<1xi64>) -> tensor<4xi1>
  return %0 : tensor<4xi1>

  // CHECK-LABEL: func.func @constant_of_shape_boolean(
  // CHECK: [[VALUE:%.+]] = arith.constant true
  // CHECK-NOT: tensor.extract
  // CHECK-NEXT: [[EMPTY:%.+]] = tensor.empty() : tensor<4xi1>
  // CHECK-NEXT: [[RESULT:%.+]] = linalg.fill ins([[VALUE]] : i1)
  // CHECK-SAME: outs([[EMPTY]] : tensor<4xi1>) -> tensor<4xi1>
  // CHECK-NEXT: return [[RESULT]] : tensor<4xi1>
}

// -----

func.func @constant_of_shape_scalar(
    %shape: tensor<0xi64>) -> tensor<f32> {
  %0 = "onnx.ConstantOfShape"(%shape) {
    value = dense<[2.0]> : tensor<1xf32>
  } : (tensor<0xi64>) -> tensor<f32>
  return %0 : tensor<f32>

  // CHECK-LABEL: func.func @constant_of_shape_scalar(
  // CHECK: [[VALUE:%.+]] = arith.constant 2.000000e+00 : f32
  // CHECK-NOT: tensor.extract
  // CHECK-NEXT: [[EMPTY:%.+]] = tensor.empty() : tensor<f32>
  // CHECK-NEXT: [[RESULT:%.+]] = linalg.fill ins([[VALUE]] : f32)
  // CHECK-SAME: outs([[EMPTY]] : tensor<f32>) -> tensor<f32>
  // CHECK-NEXT: return [[RESULT]] : tensor<f32>
}

// -----

func.func @constant_of_shape_dynamic_input_length(
    %shape: tensor<?xi64>) -> tensor<?x?xf32> {
  %0 = "onnx.ConstantOfShape"(%shape) {
    value = dense<[3.0]> : tensor<1xf32>
  } : (tensor<?xi64>) -> tensor<?x?xf32>
  return %0 : tensor<?x?xf32>

  // CHECK-LABEL: func.func @constant_of_shape_dynamic_input_length(
  // CHECK-SAME: [[SHAPE:%.*]]: tensor<?xi64>
  // CHECK-DAG: [[VALUE:%.+]] = arith.constant 3.000000e+00 : f32
  // CHECK-DAG: [[C0:%.+]] = arith.constant 0 : index
  // CHECK-DAG: [[C1:%.+]] = arith.constant 1 : index
  // CHECK: [[D0_I64:%.+]] = tensor.extract [[SHAPE]]{{\[}}[[C0]]{{\]}}
  // CHECK-NEXT: [[D0:%.+]] = arith.index_cast [[D0_I64]] : i64 to index
  // CHECK-NEXT: [[D1_I64:%.+]] = tensor.extract [[SHAPE]]{{\[}}[[C1]]{{\]}}
  // CHECK-NEXT: [[D1:%.+]] = arith.index_cast [[D1_I64]] : i64 to index
  // CHECK-NEXT: [[EMPTY:%.+]] = tensor.empty([[D0]], [[D1]])
  // CHECK-SAME: : tensor<?x?xf32>
  // CHECK-NEXT: [[RESULT:%.+]] = linalg.fill ins([[VALUE]] : f32)
  // CHECK-SAME: outs([[EMPTY]] : tensor<?x?xf32>) -> tensor<?x?xf32>
  // CHECK-NEXT: return [[RESULT]] : tensor<?x?xf32>
}

// -----

func.func @constant_of_shape_unranked_result(
    %shape: tensor<?xi64>) -> tensor<*xf32> {
  %0 = "onnx.ConstantOfShape"(%shape) {
    value = dense<[1.0]> : tensor<1xf32>
  } : (tensor<?xi64>) -> tensor<*xf32>
  return %0 : tensor<*xf32>

  // CHECK-LABEL: func.func @constant_of_shape_unranked_result(
  // CHECK: onnx.ConstantOfShape
  // CHECK-NOT: linalg.fill
}
