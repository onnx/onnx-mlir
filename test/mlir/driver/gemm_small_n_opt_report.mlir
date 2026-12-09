// RUN: onnx-mlir -O3 --march=z16 --opt-report=Simd --EmitMLIR %s -o %t 2>&1 | FileCheck %s --check-prefix=SIMD
// RUN: onnx-mlir -O3 --march=z16 -parallel --opt-report=Parallel --EmitMLIR %s -o %t 2>&1 | FileCheck %s --check-prefix=PAR

// The small-N Gemm kernel reports its SIMD and parallel decisions. Report
// comments must not contain commas (onnxToKrnlSimdReport asserts on them), so
// compiling with --opt-report is a test of its own.
//
// With a literal M, each parallel entry must repay its fork cost: 64 rows of
// [64,12] x [12,2] are too little work for a region, while 4096 rows of
// [4096,96] x [96,12] get one. A dynamic M gets the benefit of the doubt.

module {
  func.func @main_graph(%arg0: tensor<?x96xf32> {onnx.name = "a"}, %arg1: tensor<12x96xf32> {onnx.name = "b"}, %arg2: tensor<12xf32> {onnx.name = "c"}, %arg3: tensor<64x12xf32> {onnx.name = "a1"}, %arg4: tensor<2x12xf32> {onnx.name = "b1"}, %arg5: tensor<2xf32> {onnx.name = "c1"}, %arg6: tensor<4096x96xf32> {onnx.name = "a2"}) -> (tensor<?x12xf32> {onnx.name = "y"}, tensor<64x2xf32> {onnx.name = "y1"}, tensor<4096x12xf32> {onnx.name = "y2"}) {
    %0 = "onnx.Gemm"(%arg0, %arg1, %arg2) {alpha = 1.0 : f32, beta = 1.0 : f32, transA = 0 : si64, transB = 1 : si64, onnx_node_name = "gemm_small_n"} : (tensor<?x96xf32>, tensor<12x96xf32>, tensor<12xf32>) -> tensor<?x12xf32>
    %1 = "onnx.Gemm"(%arg3, %arg4, %arg5) {alpha = 1.0 : f32, beta = 1.0 : f32, transA = 0 : si64, transB = 1 : si64, onnx_node_name = "gemm_small_n_few_rows"} : (tensor<64x12xf32>, tensor<2x12xf32>, tensor<2xf32>) -> tensor<64x2xf32>
    %2 = "onnx.Gemm"(%arg6, %arg1, %arg2) {alpha = 1.0 : f32, beta = 1.0 : f32, transA = 0 : si64, transB = 1 : si64, onnx_node_name = "gemm_small_n_many_rows"} : (tensor<4096x96xf32>, tensor<12x96xf32>, tensor<12xf32>) -> tensor<4096x12xf32>
    onnx.Return %0, %1, %2 : tensor<?x12xf32>, tensor<64x2xf32>, tensor<4096x12xf32>
  }
  "onnx.EntryPoint"() {func = @main_graph} : () -> ()
}

// SIMD: ==SIMD-REPORT==, onnx.Gemm-simd, gemm_small_n, small-N gemm with N=12 and simd along K, 4, 96
// SIMD: ==SIMD-REPORT==, onnx.Gemm-simd, gemm_small_n_few_rows, small-N gemm with N=2 and simd along K, 4, 12
// SIMD: ==SIMD-REPORT==, onnx.Gemm-simd, gemm_small_n_many_rows, small-N gemm with N=12 and simd along K, 4, 96
// PAR: ==PAR-REPORT==, onnx.Gemm-par, gemm_small_n, GEMM small N row blocks, 0, -1
// PAR: ==PAR-REPORT==, onnx.Gemm, gemm_small_n_few_rows, no par dim with enough work in GEMM small N row blocks, -1, 0
// PAR: ==PAR-REPORT==, onnx.Gemm-par, gemm_small_n_many_rows, GEMM small N row blocks, 0, 2048
