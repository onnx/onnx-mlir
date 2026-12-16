<!--- SPDX-License-Identifier: Apache-2.0 -->

# llvm-openmp

The part of [llvm-project](https://github.com/llvm/llvm-project) that builds
the OpenMP runtime (libomp), at the commit in `LLVM_COMMIT`. onnx-mlir builds
its OpenMP runtime, `libompruntime`, from it (src/Runtime/omp), so that no
llvm-project checkout is needed (light om_pyrt build) and every build uses the
same runtime.

The files are upstream's, except `openmp/runtime/test/CMakeLists.txt` and
`openmp/runtime/unittests/CMakeLists.txt`: one-line stubs, since libomp's
tests (and the gtest they need) are not copied.

Do not edit these files. Refresh them with `utils/sync-openmp-runtime.sh`
whenever the llvm-project commit in `utils/clone-mlir.sh` changes (see
docs/UpdatingLLVMCommit.md).

License: Apache-2.0 with LLVM exceptions, see `openmp/LICENSE.TXT`.
