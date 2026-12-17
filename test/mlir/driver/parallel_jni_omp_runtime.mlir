// Test that a JNI jar carries the shared OpenMP runtime (libomp.so, named by
// %omp_runtime_name) and its loader (libompruntimeloader) whenever the model
// links the shared runtime, and only then. The model links it with --parallel,
// and also without it when NNPA's zDNNx is built with ZDNNX_WITH_OMP;
// -lompruntime (the compiler's name for the OpenMP runtime, either form)
// stands in for the latter here.

// REQUIRES: openmp, jni
// REQUIRES: system-linux || system-darwin

// --EmitJNI writes its shared library as libmodel.so in the output directory;
// use a directory of our own, apart from other --EmitJNI tests.
// RUN: rm -rf %t.dir && mkdir -p %t.dir

// RUN: onnx-mlir -O3 --EmitJNI --parallel %s -o %t.dir/parallel | FileCheck --check-prefix=COMPILE %s
// RUN: %python -c "import sys, zipfile; print('\n'.join(zipfile.ZipFile(sys.argv[1]).namelist()))" %t.dir/parallel.jar | FileCheck --check-prefix=SHARED -DOMPRT=%omp_runtime_name %s

// RUN: onnx-mlir -O3 --EmitJNI -lompruntime %s -o %t.dir/lib | FileCheck --check-prefix=COMPILE %s
// RUN: %python -c "import sys, zipfile; print('\n'.join(zipfile.ZipFile(sys.argv[1]).namelist()))" %t.dir/lib.jar | FileCheck --check-prefix=SHARED -DOMPRT=%omp_runtime_name %s

// RUN: onnx-mlir -O3 --EmitJNI -lompruntime --omp-runtime=static %s -o %t.dir/static | FileCheck --check-prefix=COMPILE %s
// RUN: %python -c "import sys, zipfile; print('\n'.join(zipfile.ZipFile(sys.argv[1]).namelist()))" %t.dir/static.jar | FileCheck --check-prefix=NO-RUNTIME --implicit-check-not=%omp_runtime_name. --implicit-check-not=libompruntimeloader %s

// RUN: onnx-mlir -O3 --EmitJNI %s -o %t.dir/none | FileCheck --check-prefix=COMPILE %s
// RUN: %python -c "import sys, zipfile; print('\n'.join(zipfile.ZipFile(sys.argv[1]).namelist()))" %t.dir/none.jar | FileCheck --check-prefix=NO-RUNTIME --implicit-check-not=%omp_runtime_name. --implicit-check-not=libompruntimeloader %s

// RUN: rm -rf %t.dir

// COMPILE: Compilation completed

// SHARED-DAG: libmodel.so
// SHARED-DAG: [[OMPRT]].{{so|dylib}}
// SHARED-DAG: libompruntimeloader.{{so|dylib}}

// NO-RUNTIME: libmodel.so

module {
  func.func @main_graph(%arg0: tensor<64x1024xf32>, %arg1: tensor<64x1024xf32>) -> tensor<64x1024xf32> {
    %0 = "onnx.Add"(%arg0, %arg1) : (tensor<64x1024xf32>, tensor<64x1024xf32>) -> tensor<64x1024xf32>
    onnx.Return %0 : tensor<64x1024xf32>
  }
  "onnx.EntryPoint"() {func = @main_graph} : () -> ()
}
