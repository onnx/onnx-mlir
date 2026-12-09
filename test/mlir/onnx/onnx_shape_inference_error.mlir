// RUN: onnx-mlir-opt --shape-inference %s -split-input-file -verify-diagnostics

//===----------------------------------------------------------------------===//
/// Unsupported configurations for ONNXConvOp.
//===----------------------------------------------------------------------===//

// -----

// Error found in the valid tests, so fails before reaching shape inference.
func.func @unsupport_conv_bad_kernel_shape_attr(%arg0 : tensor<1x2x32x32xf32>, %arg1 : tensor<5x2x7x7xf32>) -> tensor<*xf32> {
  %cst = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{Bad kernel_shape value: must be strictly positive}}
  %0 = "onnx.Conv"(%arg0, %arg1, %cst) {auto_pad = "NOTSET", group = 1 : si64, kernel_shape = [-1, 7]} : (tensor<1x2x32x32xf32>, tensor<5x2x7x7xf32>, none) -> tensor<*xf32>
  "onnx.Return"(%0) : (tensor<*xf32>) -> ()
}

// -----

// Error found in the valid tests, so fails before reaching shape inference.
func.func @unsupport_conv_bad_kernel_shape(%arg0 : tensor<1x2x32x32xf32>, %arg1 : tensor<5x2x0x7xf32>) -> tensor<*xf32> {
  %cst = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{Bad spatial filter size: cannot be zero}}
  %0 = "onnx.Conv"(%arg0, %arg1, %cst) {auto_pad = "NOTSET", group = 1 : si64} : (tensor<1x2x32x32xf32>, tensor<5x2x0x7xf32>, none) -> tensor<*xf32>
  "onnx.Return"(%0) : (tensor<*xf32>) -> ()
}

// -----

//===----------------------------------------------------------------------===//
/// Unsupported configurations for ONNXMaxPoolOp.
//===----------------------------------------------------------------------===//

func.func @unsupport_maxpool_column_storage(%arg0 : tensor<5x5x32x32xf32>) -> tensor<*xf32> {
  // expected-error @+1 {{Column major storage order not implemented yet}}
  %0 = "onnx.MaxPoolSingleOut"(%arg0) {auto_pad = "VALID", ceil_mode = 0 : si64, kernel_shape = [3, 3], storage_order = 1 : si64} : (tensor<5x5x32x32xf32>) -> tensor<*xf32>
  "onnx.Return"(%0) : (tensor<*xf32>) -> ()
}

// -----

//===----------------------------------------------------------------------===//
/// Unsupported configurations for ONNXPowOp.
//===----------------------------------------------------------------------===//

func.func @test_reshape_2D_shape(%arg0 : tensor<5x5x1x32xf32>, %arg1 : tensor<1x2xi64>) -> tensor<*xf32> {
  // expected-error @+1 {{Shape tensor must have rank one}}
  %0 = "onnx.Reshape"(%arg0, %arg1) : (tensor<5x5x1x32xf32>, tensor<1x2xi64>) -> tensor<*xf32>
  "onnx.Return"(%0) : (tensor<*xf32>) -> ()
}

// -----

//===----------------------------------------------------------------------===//
/// Errors with RNNOps. Take ONNXLSTMOp as an example.
//===----------------------------------------------------------------------===//

func.func @test_lstm_not_3D_input(%arg0: tensor<4x3xf32>, %arg1: tensor<1x12x2xf32>, %arg2: tensor<1x12x3xf32>) -> tensor<*xf32> {
  %cst = "onnx.NoValue"() {value} : () -> none
  // expected-error @+3 {{The first input tensor must have rank 3}}
  // expected-error @+2 {{Failed to scan parameters successfully}}
  // expected-error @+1 {{shape inference failed}}
  %Y, %Y_h, %Y_c = "onnx.LSTM"(%arg0, %arg1, %arg2, %cst, %cst, %cst, %cst, %cst) {hidden_size = 3 : si64} : (tensor<4x3xf32>, tensor<1x12x2xf32>, tensor<1x12x3xf32>, none, none, none, none, none) -> (tensor<*xf32>, tensor<*xf32>, tensor<*xf32>)
  onnx.Return %Y_h : tensor<*xf32>
}

// -----

func.func @test_lstm_not_3D_weight(%arg0: tensor<4x3x2xf32>, %arg1: tensor<12x2xf32>, %arg2: tensor<1x12x3xf32>) -> tensor<*xf32> {
  %cst = "onnx.NoValue"() {value} : () -> none
  // expected-error @+3 {{The second input tensor must have rank 3}}
  // expected-error @+2 {{Failed to scan parameters successfully}}
  // expected-error @+1 {{shape inference failed}}
  %Y, %Y_h, %Y_c = "onnx.LSTM"(%arg0, %arg1, %arg2, %cst, %cst, %cst, %cst, %cst) {hidden_size = 3 : si64} : (tensor<4x3x2xf32>, tensor<12x2xf32>, tensor<1x12x3xf32>, none, none, none, none, none) -> (tensor<*xf32>, tensor<*xf32>, tensor<*xf32>)
  onnx.Return %Y_h : tensor<*xf32>
}

// -----

func.func @test_lstm_not_3D_recurrent(%arg0: tensor<4x3x2xf32>, %arg1: tensor<1x12x2xf32>, %arg2: tensor<12x3xf32>) -> tensor<*xf32> {
  %cst = "onnx.NoValue"() {value} : () -> none
  // expected-error @+3 {{The third input tensor must have rank 3}}
  // expected-error @+2 {{Failed to scan parameters successfully}}
  // expected-error @+1 {{shape inference failed}}
  %Y, %Y_h, %Y_c = "onnx.LSTM"(%arg0, %arg1, %arg2, %cst, %cst, %cst, %cst, %cst) {hidden_size = 3 : si64} : (tensor<4x3x2xf32>, tensor<1x12x2xf32>, tensor<12x3xf32>, none, none, none, none, none) -> (tensor<*xf32>, tensor<*xf32>, tensor<*xf32>)
  onnx.Return %Y_h : tensor<*xf32>
}

// -----

func.func @test_lstm_wrong_direction(%arg0: tensor<4x3x2xf32>, %arg1: tensor<1x12x2xf32>, %arg2: tensor<1x12x3xf32>) -> tensor<*xf32> {
  %cst = "onnx.NoValue"() {value} : () -> none
  // expected-error @+3 {{direction attribute must be one of the strings: forward, reverse, and bidirectional}}
  // expected-error @+2 {{Failed to scan parameters successfully}}
  // expected-error @+1 {{shape inference failed}}
  %Y, %Y_h, %Y_c = "onnx.LSTM"(%arg0, %arg1, %arg2, %cst, %cst, %cst, %cst, %cst) {hidden_size = 3 : si64, direction="forwadr"} : (tensor<4x3x2xf32>, tensor<1x12x2xf32>, tensor<1x12x3xf32>, none, none, none, none, none) -> (tensor<*xf32>, tensor<*xf32>, tensor<*xf32>)
  onnx.Return %Y_h : tensor<*xf32>
}

// -----

//===----------------------------------------------------------------------===//
/// Unsupported configurations for ONNXCategoryMapperOp.
//===----------------------------------------------------------------------===//

func.func @test_category_mapper_diff_size_attrs (%arg0: tensor<20x1xi64>) -> tensor<*x!onnx.String> {
  // expected-error @+1 {{cats_int64 and cats_strings should have the same size}}      
  %0 = "onnx.CategoryMapper"(%arg0) {cats_int64s = [1, 2], cats_strings = ["dog"]} : (tensor<20x1xi64>) -> tensor<*x!onnx.String>
  "onnx.Return"(%0) : (tensor<*x!onnx.String>) -> ()
}

// -----

func.func @test_category_mapper_diff_size_attrs (%arg0: tensor<20x1xi32>) -> tensor<*x!onnx.String> {
  // expected-error @+1 {{'onnx.CategoryMapper' op operand #0 must be tensor of string type values or tensor of 64-bit signless integer values, but got 'tensor<20x1xi32>'}}      
  %0 = "onnx.CategoryMapper"(%arg0) {cats_int64s = [1], cats_strings = ["cat"]} : (tensor<20x1xi32>) -> tensor<*x!onnx.String>
  "onnx.Return"(%0) : (tensor<*x!onnx.String>) -> ()
}

// -----

func.func @test_det_non_square(%arg0 : tensor<2x3xf32>) -> tensor<*xf32> {
  // expected-error @+3 {{Det: the innermost two dimensions must form a square matrix}}
  // expected-error @+2 {{Failed to scan parameters successfully}}
  // expected-error @+1 {{'onnx.Det' op shape inference failed}}
  %0 = "onnx.Det"(%arg0) : (tensor<2x3xf32>) -> tensor<*xf32>
  "onnx.Return"(%0) : (tensor<*xf32>) -> ()
}

// -----

func.func @test_split_sizes_do_not_sum_to_axis_dim(%arg0 : tensor<16x32x64xf32>) -> tensor<*xf32> {
  %split = onnx.Constant dense<[2, 20]> : tensor<2xi64>
  // expected-error @+3 {{Split sizes must sum up to the dimension at the split axis}}
  // expected-error @+2 {{Failed to scan parameters successfully}}
  // expected-error @+1 {{'onnx.Split' op shape inference failed}}
  %0, %1 = "onnx.Split"(%arg0, %split) {axis = 1 : si64} : (tensor<16x32x64xf32>, tensor<2xi64>) -> (tensor<*xf32>, tensor<*xf32>)
  "onnx.Return"(%0) : (tensor<*xf32>) -> ()
}

// -----

//===----------------------------------------------------------------------===//
/// Unsupported and invalid configurations for ONNXSliceOp.
//===----------------------------------------------------------------------===//

func.func @test_slice_dynamic_control_length(%data: tensor<2x4xf32>,
    %starts: tensor<?xi64>, %ends: tensor<?xi64>,
    %steps: tensor<?xi64>) -> tensor<*xf32> {
  %axes = onnx.Constant dense<[0]> : tensor<1xi64>
  // expected-error @+3 {{starts must have a statically known length}}
  // expected-error @+2 {{Failed to scan parameters successfully}}
  // expected-error @+1 {{shape inference failed}}
  %result = "onnx.Slice"(%data, %starts, %ends, %axes, %steps) :
      (tensor<2x4xf32>, tensor<?xi64>, tensor<?xi64>, tensor<1xi64>,
      tensor<?xi64>) -> tensor<*xf32>
  return %result : tensor<*xf32>
}

// -----

func.func @test_slice_dynamic_control_length_without_axes(
    %data: tensor<2x4xf32>, %starts: tensor<?xi64>,
    %ends: tensor<?xi64>, %steps: tensor<?xi64>) -> tensor<*xf32> {
  %none = "onnx.NoValue"() {value} : () -> none
  // expected-error @+3 {{starts must have a statically known length}}
  // expected-error @+2 {{Failed to scan parameters successfully}}
  // expected-error @+1 {{shape inference failed}}
  %result = "onnx.Slice"(%data, %starts, %ends, %none, %steps) :
      (tensor<2x4xf32>, tensor<?xi64>, tensor<?xi64>, none,
      tensor<?xi64>) -> tensor<*xf32>
  return %result : tensor<*xf32>
}

// -----

func.func @test_slice_dynamic_control_length_without_steps(
    %data: tensor<2x4xf32>, %starts: tensor<?xi64>,
    %ends: tensor<?xi64>) -> tensor<*xf32> {
  %axes = onnx.Constant dense<[0]> : tensor<1xi64>
  %none = "onnx.NoValue"() {value} : () -> none
  // expected-error @+3 {{starts must have a statically known length}}
  // expected-error @+2 {{Failed to scan parameters successfully}}
  // expected-error @+1 {{shape inference failed}}
  %result = "onnx.Slice"(%data, %starts, %ends, %axes, %none) :
      (tensor<2x4xf32>, tensor<?xi64>, tensor<?xi64>, tensor<1xi64>,
      none) -> tensor<*xf32>
  return %result : tensor<*xf32>
}

// -----

func.func @test_slice_starts_longer_than_rank(
    %data: tensor<2xf32>) -> tensor<*xf32> {
  %starts = onnx.Constant dense<[0, 0]> : tensor<2xi64>
  %ends = onnx.Constant dense<[1, 1]> : tensor<2xi64>
  %axes = onnx.Constant dense<[0, 0]> : tensor<2xi64>
  %steps = onnx.Constant dense<[1, 1]> : tensor<2xi64>
  // expected-error @+3 {{starts length must not exceed the data rank}}
  // expected-error @+2 {{Failed to scan parameters successfully}}
  // expected-error @+1 {{shape inference failed}}
  %result = "onnx.Slice"(%data, %starts, %ends, %axes, %steps) :
      (tensor<2xf32>, tensor<2xi64>, tensor<2xi64>, tensor<2xi64>,
      tensor<2xi64>) -> tensor<*xf32>
  return %result : tensor<*xf32>
}

// -----

func.func @test_slice_mismatched_ends(
    %data: tensor<2x4xf32>) -> tensor<*xf32> {
  %starts = onnx.Constant dense<[0]> : tensor<1xi64>
  %ends = onnx.Constant dense<[2, 4]> : tensor<2xi64>
  %axes = onnx.Constant dense<[0]> : tensor<1xi64>
  %steps = onnx.Constant dense<[1]> : tensor<1xi64>
  // expected-error @+3 {{starts and ends must have the same length}}
  // expected-error @+2 {{Failed to scan parameters successfully}}
  // expected-error @+1 {{shape inference failed}}
  %result = "onnx.Slice"(%data, %starts, %ends, %axes, %steps) :
      (tensor<2x4xf32>, tensor<1xi64>, tensor<2xi64>, tensor<1xi64>,
      tensor<1xi64>) -> tensor<*xf32>
  return %result : tensor<*xf32>
}

// -----

func.func @test_slice_mismatched_axes(
    %data: tensor<2x4xf32>) -> tensor<*xf32> {
  %starts = onnx.Constant dense<[0]> : tensor<1xi64>
  %ends = onnx.Constant dense<[2]> : tensor<1xi64>
  %axes = onnx.Constant dense<[0, 1]> : tensor<2xi64>
  %steps = onnx.Constant dense<[1]> : tensor<1xi64>
  // expected-error @+3 {{starts and axes must have the same length}}
  // expected-error @+2 {{Failed to scan parameters successfully}}
  // expected-error @+1 {{shape inference failed}}
  %result = "onnx.Slice"(%data, %starts, %ends, %axes, %steps) :
      (tensor<2x4xf32>, tensor<1xi64>, tensor<1xi64>, tensor<2xi64>,
      tensor<1xi64>) -> tensor<*xf32>
  return %result : tensor<*xf32>
}

// -----

func.func @test_slice_mismatched_steps(
    %data: tensor<2x4xf32>) -> tensor<*xf32> {
  %starts = onnx.Constant dense<[0]> : tensor<1xi64>
  %ends = onnx.Constant dense<[2]> : tensor<1xi64>
  %axes = onnx.Constant dense<[0]> : tensor<1xi64>
  %steps = onnx.Constant dense<[1, 1]> : tensor<2xi64>
  // expected-error @+3 {{starts and steps must have the same length}}
  // expected-error @+2 {{Failed to scan parameters successfully}}
  // expected-error @+1 {{shape inference failed}}
  %result = "onnx.Slice"(%data, %starts, %ends, %axes, %steps) :
      (tensor<2x4xf32>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>,
      tensor<2xi64>) -> tensor<*xf32>
  return %result : tensor<*xf32>
}

// -----

func.func @test_slice_dynamic_ends(%data: tensor<2x4xf32>,
    %starts: tensor<1xi64>, %ends: tensor<?xi64>) -> tensor<*xf32> {
  %axes = onnx.Constant dense<[0]> : tensor<1xi64>
  %none = "onnx.NoValue"() {value} : () -> none
  // expected-error @+3 {{end input parameter could not be processed}}
  // expected-error @+2 {{Failed to scan parameters successfully}}
  // expected-error @+1 {{shape inference failed}}
  %result = "onnx.Slice"(%data, %starts, %ends, %axes, %none) :
      (tensor<2x4xf32>, tensor<1xi64>, tensor<?xi64>, tensor<1xi64>,
      none) -> tensor<*xf32>
  return %result : tensor<*xf32>
}

// -----

func.func @test_slice_dynamic_steps(%data: tensor<2x4xf32>,
    %starts: tensor<1xi64>, %ends: tensor<1xi64>,
    %steps: tensor<?xi64>) -> tensor<*xf32> {
  %none = "onnx.NoValue"() {value} : () -> none
  // expected-error @+3 {{step input parameter could not be processed}}
  // expected-error @+2 {{Failed to scan parameters successfully}}
  // expected-error @+1 {{shape inference failed}}
  %result = "onnx.Slice"(%data, %starts, %ends, %none, %steps) :
      (tensor<2x4xf32>, tensor<1xi64>, tensor<1xi64>, none,
      tensor<?xi64>) -> tensor<*xf32>
  return %result : tensor<*xf32>
}

// -----

func.func @test_slice_zero_step(
    %data: tensor<2x4xf32>) -> tensor<*xf32> {
  %starts = onnx.Constant dense<[0]> : tensor<1xi64>
  %ends = onnx.Constant dense<[2]> : tensor<1xi64>
  %axes = onnx.Constant dense<[0]> : tensor<1xi64>
  %steps = onnx.Constant dense<[0]> : tensor<1xi64>
  // expected-error @+3 {{step input parameter cannot be zero}}
  // expected-error @+2 {{Failed to scan parameters successfully}}
  // expected-error @+1 {{shape inference failed}}
  %result = "onnx.Slice"(%data, %starts, %ends, %axes, %steps) :
      (tensor<2x4xf32>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>,
      tensor<1xi64>) -> tensor<*xf32>
  return %result : tensor<*xf32>
}
