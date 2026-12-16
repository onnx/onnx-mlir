// Test that a model compiled with --parallel links the shared OpenMP runtime
// by default (--omp-runtime=shared): the model needs libompruntime.so
// (.dylib on macOS) and calls into it, instead of embedding its own copy. The
// runtimes load libompruntime before the model, so all models in a process
// share one OpenMP runtime.

// REQUIRES: openmp
// REQUIRES: system-linux || system-darwin

// RUN: onnx-mlir -O3 --parallel %s -o %t | FileCheck --check-prefix=COMPILE %s

// The model depends on libompruntime, by its soname (Linux) or install name
// (macOS).
// RUN: llvm-objdump -p %t.so | FileCheck --check-prefix=NEEDED %s

// The model calls the OpenMP runtime, but does not contain it.
// RUN: llvm-nm --undefined-only %t.so | FileCheck --check-prefix=UNDEFINED %s
// RUN: llvm-nm --defined-only %t.so | FileCheck --check-prefix=NOT-DEFINED %s

// RUN: rm %t.so

// COMPILE: Compilation completed

// NEEDED: {{NEEDED +libompruntime.so|name @rpath/libompruntime.dylib}}

// UNDEFINED: __kmpc_fork_call

// NOT-DEFINED-NOT: __kmpc_fork_call
// NOT-DEFINED-NOT: __kmp_

module {
  func.func @main_graph(%arg0: tensor<64x1024xf32>, %arg1: tensor<64x1024xf32>) -> tensor<64x1024xf32> {
    %0 = "onnx.Add"(%arg0, %arg1) : (tensor<64x1024xf32>, tensor<64x1024xf32>) -> tensor<64x1024xf32>
    onnx.Return %0 : tensor<64x1024xf32>
  }
  "onnx.EntryPoint"() {func = @main_graph} : () -> ()
}
