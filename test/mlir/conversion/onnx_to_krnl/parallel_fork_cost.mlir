// RUN: onnx-mlir-opt -O3 --march=z17 --convert-onnx-to-krnl=enable-parallel --canonicalize %s -split-input-file | FileCheck %s
// RUN: onnx-mlir-opt -O3 --march=z17 --parallel-fork-cost-static=false --convert-onnx-to-krnl=enable-parallel --canonicalize %s -split-input-file | FileCheck %s --check-prefix=OFF
// RUN: onnx-mlir-opt -O3 --convert-onnx-to-krnl=enable-parallel --canonicalize %s -split-input-file | FileCheck %s --check-prefix=GEN
// RUN: onnx-mlir-opt -O3 --parallel-fork-cost-static=true --convert-onnx-to-krnl=enable-parallel --canonicalize %s -split-input-file | FileCheck %s --check-prefix=GENON
// GROUND-ALL: -c="-O3 --parallel" -r="--parallel-fork-cost-static=true"

// The per-entry fork-cost test at a site that estimates its work (bodyCost):
// a full SIMD reduction to one element, entered once. On z17 (forkCost 5,300,
// 4 threads; ReduceSum costs 26 work units per SIMD iteration of 32 values, the
// 128 bytes it loads) a static size needs about 26,000 elements to repay one
// fork. With the test off, the trip-count floor alone decides, and every case
// below is parallel. The GEN run uses the generic target, where the static
// test is off by default (not measured), so its static cases are parallel; the
// GENON run turns it on there (forkCost 8,000), for the cases that check it.

// -----

// 1,024 elements: below the fork cost, so the reduction stays sequential.
// GROUND-THIS:
func.func @test_fork_cost_small_static(%arg0 : tensor<16x64xf32>) -> tensor<f32> {
  %none = "onnx.NoValue"() {value} : () -> none
  %0 = "onnx.ReduceSum"(%arg0, %none) {keepdims = 0 : si64} : (tensor<16x64xf32>, none) -> tensor<f32>
  return %0 : tensor<f32>

// CHECK-LABEL:  func.func @test_fork_cost_small_static
// CHECK-NOT:      krnl.parallel
// CHECK:          return
// OFF-LABEL:    func.func @test_fork_cost_small_static
// OFF:            krnl.parallel
}

// -----

// 65,536 elements: repays the fork, so the reduction is parallel.
// GROUND-THIS:
func.func @test_fork_cost_large_static(%arg0 : tensor<1024x64xf32>) -> tensor<f32> {
  %none = "onnx.NoValue"() {value} : () -> none
  %0 = "onnx.ReduceSum"(%arg0, %none) {keepdims = 0 : si64} : (tensor<1024x64xf32>, none) -> tensor<f32>
  return %0 : tensor<f32>

// CHECK-LABEL:  func.func @test_fork_cost_large_static
// CHECK:          krnl.parallel
// OFF-LABEL:    func.func @test_fork_cost_large_static
// OFF:            krnl.parallel
}

// -----

// A dynamic size gets the benefit of the doubt: it may be large, so the
// reduction stays parallel (a dynamic size would otherwise count as 1).
// GROUND-THIS: --shape-info=0:16x64
func.func @test_fork_cost_dynamic(%arg0 : tensor<?x64xf32>) -> tensor<f32> {
  %none = "onnx.NoValue"() {value} : () -> none
  %0 = "onnx.ReduceSum"(%arg0, %none) {keepdims = 0 : si64} : (tensor<?x64xf32>, none) -> tensor<f32>
  return %0 : tensor<f32>

// CHECK-LABEL:  func.func @test_fork_cost_dynamic
// CHECK:          krnl.parallel
// OFF-LABEL:    func.func @test_fork_cost_dynamic
// OFF:            krnl.parallel
}

// -----

// Elementwise, partially flattened: the outer loop (64 rows) is the region and
// each row runs a SIMD span the plan's bounds do not show. Its length is
// dynamic, so bodyCost carries a dynamic factor (at least one vector) and the
// region gets the benefit of the doubt: parallel. On the generic target (no
// SIMD), the scalar nest shows the dynamic size directly: parallel too.
// GROUND-THIS: --shape-info=0:64x16
func.func @test_fork_cost_elementwise_dyn_simd(%arg0 : tensor<64x?xf32>, %arg1 : tensor<64x1xf32>) -> tensor<64x?xf32> {
  %0 = "onnx.Add"(%arg0, %arg1) : (tensor<64x?xf32>, tensor<64x1xf32>) -> tensor<64x?xf32>
  return %0 : tensor<64x?xf32>

// CHECK-LABEL:  func.func @test_fork_cost_elementwise_dyn_simd
// CHECK:          krnl.parallel
// OFF-LABEL:    func.func @test_fork_cost_elementwise_dyn_simd
// OFF:            krnl.parallel
// GEN-LABEL:    func.func @test_fork_cost_elementwise_dyn_simd
// GEN:            krnl.parallel
}

// -----

// The same op with a static span of 16: 64 rows of 16 elements, 39 work units
// per row (the 192 bytes it moves), 624 per thread, below the fork cost (5,300
// on z17, 8,000 generic), so the op stays sequential. With the test off, the
// generic default, it is parallel.
// GROUND-THIS:
func.func @test_fork_cost_elementwise_small_static(%arg0 : tensor<64x16xf32>, %arg1 : tensor<64x1xf32>) -> tensor<64x16xf32> {
  %0 = "onnx.Add"(%arg0, %arg1) : (tensor<64x16xf32>, tensor<64x1xf32>) -> tensor<64x16xf32>
  return %0 : tensor<64x16xf32>

// CHECK-LABEL:  func.func @test_fork_cost_elementwise_small_static
// CHECK-NOT:      krnl.parallel
// CHECK:          return
// OFF-LABEL:    func.func @test_fork_cost_elementwise_small_static
// OFF:            krnl.parallel
// GEN-LABEL:    func.func @test_fork_cost_elementwise_small_static
// GEN:            krnl.parallel
// GENON-LABEL:  func.func @test_fork_cost_elementwise_small_static
// GENON-NOT:      krnl.parallel
// GENON:          return
}

// -----

// TensorScatter on a small static shape: it declares its work (4 work units
// per element), so its region must repay the fork cost; at 2 x 4 x 3 x 16 updates
// it does not, and the op stays sequential. With the test off, the generic
// default, it is parallel.
// GROUND-THIS:
func.func @test_fork_cost_tensor_scatter_small_static(%arg0: tensor<2x4x8x16xf32>, %arg1: tensor<2x4x3x16xf32>, %arg2: tensor<2xi64>) -> tensor<2x4x8x16xf32> {
  %0 = "onnx.TensorScatter"(%arg0, %arg1, %arg2) {axis = 2 : si64, mode = "linear"} : (tensor<2x4x8x16xf32>, tensor<2x4x3x16xf32>, tensor<2xi64>) -> tensor<2x4x8x16xf32>
  return %0 : tensor<2x4x8x16xf32>

// CHECK-LABEL:  func.func @test_fork_cost_tensor_scatter_small_static
// CHECK-NOT:      krnl.parallel
// CHECK:          return
// OFF-LABEL:    func.func @test_fork_cost_tensor_scatter_small_static
// OFF:            krnl.parallel
// GEN-LABEL:    func.func @test_fork_cost_tensor_scatter_small_static
// GEN:            krnl.parallel
// GENON-LABEL:  func.func @test_fork_cost_tensor_scatter_small_static
// GENON-NOT:      krnl.parallel
// GENON:          return
}
