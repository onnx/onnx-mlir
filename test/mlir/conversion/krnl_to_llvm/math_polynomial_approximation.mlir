// RUN: onnx-mlir-opt --convert-krnl-to-llvm %s -split-input-file | FileCheck %s

// math.tanh on f32 is expanded into a polynomial approximation before the
// conversion to LLVM, instead of becoming an LLVM intrinsic (a libm call).

func.func @test_tanh_f32(%arg0: f32) -> f32 {
  %0 = math.tanh %arg0 : f32
  return %0 : f32
}
// CHECK-LABEL: llvm.func @test_tanh_f32
// CHECK-NOT:     llvm.intr.tanh
// CHECK:         llvm.intr.fma{{.*}} : (f32, f32, f32) -> f32
// CHECK-NOT:     llvm.intr.tanh
// CHECK:         llvm.return

// -----

func.func @test_tanh_vector_f32(%arg0: vector<8xf32>) -> vector<8xf32> {
  %0 = math.tanh %arg0 : vector<8xf32>
  return %0 : vector<8xf32>
}
// CHECK-LABEL: llvm.func @test_tanh_vector_f32
// CHECK-NOT:     llvm.intr.tanh
// CHECK:         llvm.intr.fma{{.*}} : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
// CHECK-NOT:     llvm.intr.tanh
// CHECK:         llvm.return

// -----

// There is no f64 approximation.
func.func @test_tanh_f64(%arg0: f64) -> f64 {
  %0 = math.tanh %arg0 : f64
  return %0 : f64
}
// CHECK-LABEL: llvm.func @test_tanh_f64
// CHECK:         llvm.intr.tanh(%{{.*}}) : (f64) -> f64

// -----

// math.exp keeps the LLVM intrinsic.
func.func @test_exp_f32(%arg0: f32) -> f32 {
  %0 = math.exp %arg0 : f32
  return %0 : f32
}
// CHECK-LABEL: llvm.func @test_exp_f32
// CHECK:         llvm.intr.exp(%{{.*}}) : (f32) -> f32
