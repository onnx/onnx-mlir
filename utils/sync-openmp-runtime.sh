#!/bin/bash
# SPDX-License-Identifier: Apache-2.0

# Copy the source files that the OpenMP runtime (libomp) build needs from an
# llvm-project checkout into third_party/llvm-openmp. onnx-mlir builds its
# OpenMP runtime, libompruntime, from that copy (src/Runtime/omp), in the full
# build and in the light om_pyrt build, which has no llvm-project.
#
# Run it whenever the llvm-project commit in utils/clone-mlir.sh changes, with
# the llvm-project checkout at that commit:
#
#   utils/sync-openmp-runtime.sh [path/to/llvm-project]
#
# The default path is ../llvm-project, next to onnx-mlir. The script replaces
# third_party/llvm-openmp and records the llvm-project commit in its
# LLVM_COMMIT file. A file that the libomp build needs but that is missing from
# the list below shows up as a configure error when onnx-mlir is built.

set -e

ONNX_MLIR=$(cd "$(dirname "$0")/.." && pwd)
LLVM_PROJECT=$(cd "${1:-$ONNX_MLIR/../llvm-project}" && pwd)
DEST=$ONNX_MLIR/third_party/llvm-openmp

if [ ! -f "$LLVM_PROJECT/openmp/runtime/src/kmp.h" ] ; then
  echo "Error: $LLVM_PROJECT is not an llvm-project checkout"
  exit 1
fi

COMMIT=$(git -C "$LLVM_PROJECT" rev-parse HEAD)
EXPECTED=$(sed -n 's/.*git checkout \([0-9a-f][0-9a-f]*\).*/\1/p' "$ONNX_MLIR/utils/clone-mlir.sh" | head -1)
if [ "$COMMIT" != "$EXPECTED" ] ; then
  echo "Warning: llvm-project is at $COMMIT,"
  echo "         but utils/clone-mlir.sh uses $EXPECTED."
fi

# What the libomp build reads (configured through runtimes/, with
# -DLLVM_ENABLE_RUNTIMES=openmp). Directories are copied whole, files alone.
# libomp's tests are not copied (see STUBS below); llvm-lit is still read at
# configure time by runtimes/.
PATHS="
  openmp/CMakeLists.txt
  openmp/LICENSE.TXT
  openmp/cmake
  openmp/docs/CMakeLists.txt
  openmp/libompd/CMakeLists.txt
  openmp/runtime/CMakeLists.txt
  openmp/runtime/cmake
  openmp/runtime/src
  openmp/runtime/tools
  runtimes
  cmake
  llvm/cmake/config.guess
  llvm/cmake/modules
  llvm/utils/llvm-lit
"

rm -rf "$DEST"
mkdir -p "$DEST"
for p in $PATHS ; do
  mkdir -p "$DEST/$(dirname "$p")"
  cp -R "$LLVM_PROJECT/$p" "$DEST/$p"
done
find "$DEST" -name __pycache__ -type d -prune -exec rm -rf {} +

# libomp's runtime/CMakeLists.txt adds its test and unittest directories
# unconditionally, and the unittests pull in gtest (third-party/unittest).
# None of it is built for the omp target, so these two directories get a
# one-line CMakeLists.txt of ours instead of upstream's (no test sources, no
# gtest: about 80 files and 1.8 MB less).
STUBS="openmp/runtime/test openmp/runtime/unittests"
for d in $STUBS ; do
  mkdir -p "$DEST/$d"
  echo "# Stub written by onnx-mlir's utils/sync-openmp-runtime.sh: libomp's tests are not built." > "$DEST/$d/CMakeLists.txt"
done

echo "$COMMIT" > "$DEST/LLVM_COMMIT"

cat > "$DEST/README.md" <<EOF
<!--- SPDX-License-Identifier: Apache-2.0 -->

# llvm-openmp

The part of [llvm-project](https://github.com/llvm/llvm-project) that builds
the OpenMP runtime (libomp), at the commit in \`LLVM_COMMIT\`. onnx-mlir builds
its OpenMP runtime, \`libompruntime\`, from it (src/Runtime/omp), so that no
llvm-project checkout is needed (light om_pyrt build) and every build uses the
same runtime.

The files are upstream's, except \`openmp/runtime/test/CMakeLists.txt\` and
\`openmp/runtime/unittests/CMakeLists.txt\`: one-line stubs, since libomp's
tests (and the gtest they need) are not copied.

Do not edit these files. Refresh them with \`utils/sync-openmp-runtime.sh\`
whenever the llvm-project commit in \`utils/clone-mlir.sh\` changes (see
docs/UpdatingLLVMCommit.md).

License: Apache-2.0 with LLVM exceptions, see \`openmp/LICENSE.TXT\`.
EOF

echo "Copied $(find "$DEST" -type f | wc -l | tr -d ' ') files ($(du -sh "$DEST" | cut -f1)) from llvm-project $COMMIT to $DEST"
