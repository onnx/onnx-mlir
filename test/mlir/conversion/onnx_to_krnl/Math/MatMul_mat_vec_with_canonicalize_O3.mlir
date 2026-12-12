// RUN: onnx-mlir-opt -O3 --march=x86-64-v3 --shape-inference --convert-onnx-to-krnl --canonicalize %s -split-input-file | FileCheck %s --check-prefix=AVX2
// RUN: onnx-mlir-opt -O3 --march=x86-64 --shape-inference --convert-onnx-to-krnl --canonicalize %s -split-input-file | FileCheck %s --check-prefix=SSE
// RUN: onnx-mlir-opt -O3 --march=z16 --shape-inference --convert-onnx-to-krnl --canonicalize %s -split-input-file | FileCheck %s --check-prefix=Z16
// GROUND-ALL: -c="-O3" -r="--march=x86-64" -t="--march=x86-64-v3" --rtol=1e-4 --atol=1e-5

// Matrix times vector (N = 1): SIMD along K, iRegTile rows at a time. The
// kernel keeps iRegTile accumulator vectors, plus one vector of A and one of
// B, in vector registers, so iRegTile is 2 * VL only if that fits. x86 has 16
// vector registers: with AVX2, f32 (VL 8) gets 8 rows, not 16; f64 (VL 4)
// keeps 2 * VL = 8. SSE (VL 4) and z16 (32 registers) keep 2 * VL. Grounded
// on x86: the AVX2 lowering against the SSE one.

// -----

// GROUND-THIS:
func.func @test_matvec_f32(%arg0 : tensor<64x256xf32>, %arg1 : tensor<256x1xf32>) -> tensor<64x1xf32> {
  %0 = "onnx.MatMul"(%arg0, %arg1) : (tensor<64x256xf32>, tensor<256x1xf32>) -> tensor<64x1xf32>
  return %0 : tensor<64x1xf32>

// AVX2-LABEL:  func.func @test_matvec_f32
// AVX2:          krnl.block {{%.+}}#0 8 :
// AVX2:          krnl.matmul {{.*}} computeTileSize = [8, 1, 256]
// SSE-LABEL:   func.func @test_matvec_f32
// SSE:           krnl.block {{%.+}}#0 8 :
// SSE:           krnl.matmul {{.*}} computeTileSize = [8, 1, 256]
// Z16-LABEL:   func.func @test_matvec_f32
// Z16:           krnl.block {{%.+}}#0 8 :
// Z16:           krnl.matmul {{.*}} computeTileSize = [8, 1, 256]
}

// -----

// I and K not multiples of the tile: a partial last row block, and a K tile
// of 96 (largest multiple of VL 8) with AVX2, 100 with VL 4.
// GROUND-THIS:
func.func @test_matvec_f32_partial(%arg0 : tensor<20x100xf32>, %arg1 : tensor<100x1xf32>) -> tensor<20x1xf32> {
  %0 = "onnx.MatMul"(%arg0, %arg1) : (tensor<20x100xf32>, tensor<100x1xf32>) -> tensor<20x1xf32>
  return %0 : tensor<20x1xf32>

// AVX2-LABEL:  func.func @test_matvec_f32_partial
// AVX2:          krnl.block {{%.+}}#0 8 :
// AVX2:          krnl.matmul {{.*}} computeTileSize = [8, 1, 96]
// SSE-LABEL:   func.func @test_matvec_f32_partial
// SSE:           krnl.block {{%.+}}#0 8 :
// SSE:           krnl.matmul {{.*}} computeTileSize = [8, 1, 100]
// Z16-LABEL:   func.func @test_matvec_f32_partial
// Z16:           krnl.block {{%.+}}#0 8 :
// Z16:           krnl.matmul {{.*}} computeTileSize = [8, 1, 100]
}

// -----

// f64: VL is 4 with AVX2, and 2 * VL rows fit, so the tile stays 8.
// GROUND-THIS:
func.func @test_matvec_f64(%arg0 : tensor<64x256xf64>, %arg1 : tensor<256x1xf64>) -> tensor<64x1xf64> {
  %0 = "onnx.MatMul"(%arg0, %arg1) : (tensor<64x256xf64>, tensor<256x1xf64>) -> tensor<64x1xf64>
  return %0 : tensor<64x1xf64>

// AVX2-LABEL:  func.func @test_matvec_f64
// AVX2:          krnl.block {{%.+}}#0 8 :
// AVX2:          krnl.matmul {{.*}} computeTileSize = [8, 1, 256]
// SSE-LABEL:   func.func @test_matvec_f64
// SSE:           krnl.block {{%.+}}#0 4 :
// SSE:           krnl.matmul {{.*}} computeTileSize = [4, 1, 128]
// Z16-LABEL:   func.func @test_matvec_f64
// Z16:           krnl.block {{%.+}}#0 4 :
// Z16:           krnl.matmul {{.*}} computeTileSize = [4, 1, 128]
}
