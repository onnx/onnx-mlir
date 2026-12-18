#!/bin/sh
# SPDX-License-Identifier: Apache-2.0

# Fetch the parts of llvm-project that the OpenMP runtime (libomp) build reads,
# at one commit, into a directory: a shallow, sparse git checkout of
# openmp/, runtimes/, cmake/, llvm/cmake/, llvm/utils/llvm-lit/ and
# third-party/unittest/ (about 1,100 of llvm-project's 180,000 files, 0.5% of
# its size). Used by src/Runtime/omp/CMakeLists.txt when the build has no
# llvm-project source tree (the light om_pyrt build), so that onnx-mlir does
# not keep a copy of libomp's sources.
#
#   fetch-libomp-sources.sh <commit> <dir> <repository-url>
#
# Does nothing if <dir> is already a checkout of <commit>. Needs git 2.25 or
# later (sparse-checkout).

set -e
COMMIT=$1
DIR=$2
URL=$3

if [ "$(git -C "$DIR" rev-parse HEAD 2>/dev/null)" = "$COMMIT" ] ; then
  exit 0
fi

echo "Fetching libomp's sources from $URL at $COMMIT into $DIR"
rm -rf "$DIR"
mkdir -p "$DIR"
cd "$DIR"
git -c init.defaultBranch=main init -q
git remote add origin "$URL"
git sparse-checkout set --cone \
  openmp runtimes cmake llvm/cmake llvm/utils/llvm-lit third-party/unittest
if ! git fetch -q --depth 1 --filter=blob:none origin "$COMMIT" ; then
  echo "Error: could not fetch llvm-project $COMMIT from $URL to build the"
  echo "OpenMP runtime. Either point -DONNX_MLIR_LLVM_PROJECT_DIR to an"
  echo "llvm-project checkout (any checkout with openmp/ at that commit), or"
  echo "build without it with -DONNX_MLIR_ENABLE_OPENMP=OFF."
  rm -rf "$DIR"
  exit 1
fi
git checkout -q FETCH_HEAD
