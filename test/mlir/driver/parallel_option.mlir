// RUN: onnx-mlir -O3 -march=z17 --parallel-fork-cost=5300 --EmitMLIR --printIR %s | FileCheck --check-prefix=OFF %s
// RUN: onnx-mlir -O3 -march=z17 --parallel-fork-cost=5300 --parallel=false --EmitMLIR --printIR %s | FileCheck --check-prefix=OFF %s
// RUN: onnx-mlir -O3 -march=z17 --parallel-fork-cost=5300 --parallel=0 --EmitMLIR --printIR %s | FileCheck --check-prefix=OFF %s
// RUN: onnx-mlir -O3 -march=z17 --parallel-fork-cost=5300 --parallel --EmitMLIR --printIR %s | FileCheck --check-prefix=T4 %s
// RUN: onnx-mlir -O3 -march=z17 --parallel-fork-cost=5300 --parallel=true --EmitMLIR --printIR %s | FileCheck --check-prefix=T4 %s
// RUN: onnx-mlir -O3 -march=z17 --parallel-fork-cost=5300 --parallel=2 --EmitMLIR --printIR %s | FileCheck --check-prefix=T2 %s
// RUN: onnx-mlir -O3 -march=z17 --parallel-fork-cost=5300 --parallel=8 --EmitMLIR --printIR %s | FileCheck --check-prefix=T8 %s
// RUN: not onnx-mlir --parallel=1 %s 2>&1 | FileCheck --check-prefix=ERR %s
// RUN: not onnx-mlir --parallel=-2 %s 2>&1 | FileCheck --check-prefix=ERR %s
// RUN: not onnx-mlir --parallel=yes %s 2>&1 | FileCheck --check-prefix=ERR %s

// The values of --parallel: absent, false or 0 is off; bare or true is on at
// the target's default thread count (4 on z17); N >= 2 is on, with the
// compile-time decisions assuming N threads; anything else is an error.
//
// Each Add flattens into one SIMD loop entered once, so it is parallel only if
// one thread's share repays the fork cost (pinned to z17's 5,300 work units):
// at 1.75 units per element (per vector of 4 f32: the add, two loads and a
// store at 2 each), a thread needs about 3,000 elements. 8,192 elements pass
// at 2 threads only; 16,384 pass at 2 and 4 threads, not at 8.

func.func @small(%arg0: tensor<64x128xf32>, %arg1: tensor<64x128xf32>) -> tensor<64x128xf32> {
  %0 = "onnx.Add"(%arg0, %arg1) : (tensor<64x128xf32>, tensor<64x128xf32>) -> tensor<64x128xf32>
  return %0 : tensor<64x128xf32>
}

func.func @large(%arg0: tensor<64x256xf32>, %arg1: tensor<64x256xf32>) -> tensor<64x256xf32> {
  %0 = "onnx.Add"(%arg0, %arg1) : (tensor<64x256xf32>, tensor<64x256xf32>) -> tensor<64x256xf32>
  return %0 : tensor<64x256xf32>
}

// OFF-LABEL: func.func @small
// OFF-NOT:   affine.parallel
// OFF-LABEL: func.func @large
// OFF-NOT:   affine.parallel

// T4-LABEL:  func.func @small
// T4-NOT:    affine.parallel
// T4-LABEL:  func.func @large
// T4:        affine.parallel

// T2-LABEL:  func.func @small
// T2:        affine.parallel
// T2-LABEL:  func.func @large
// T2:        affine.parallel

// T8-LABEL:  func.func @small
// T8-NOT:    affine.parallel
// T8-LABEL:  func.func @large
// T8-NOT:    affine.parallel

// ERR: onnx-mlir: --parallel expects true, false or a thread count N >= 2
