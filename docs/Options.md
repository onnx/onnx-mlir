<!--- SPDX-License-Identifier: Apache-2.0 -->

# Define and Use Command-line Options for ONNX-MLIR

Command-line options can be used to alter the default behavior of onnx-mlir, or onnx-mlir-opt, and help user experimenting, debugging or performance tuning. We implemented command-line in ONNX-MLIR based on the command-line utility provided by LLVM. We did not define `Option` or `ListOption` with MLIR pass classes(see discussion). 
 
## Organize Options
Refer [llvm document](https://llvm.org/docs/CommandLine.html) for basic idea of how to define an option. In ONNX-MLIR, options are put into groups (`llvm::cl::OptionCategory`). All command-line options for onnx-mlir are in the `OnnxMlirOptions` group.

## Code structure
Command-line options should be placed in `src/Compiler/CompilerOptions.cpp` and declared in `src/Compiler/CompilerOptions.hpp`.

## Define an option
- Add a declaration of the option in `src/Compiler/CompilerOptions.hpp`
- In `src/Compiler/CompilerOptions.cpp`, define the option
- Do **not** include `src/Compiler/CompilerOptions.hpp` in new source files; it should only be used in the onnx-mlir and onnn-mlir-opt command-line tools.
- Do create 'Pass Options' to pass information to specific passses and transformations

## Define an option local to a transformation
Use MLIR's Pass Options to configure passes.

## Target options: `--march`, `--llvm-mcpu`, `--llvm-mattr`
`--march` selects the target for the whole compilation. It drives onnx-mlir's own decisions (vector and cost models, NNPA level) and the CPU that is given to LLVM's `opt` and `llc`. The CPU given to LLVM is derived from it. On IBM Z it is the arch level, capped at `arch14`: z17 code from this LLVM ran slower than z16 code on z17, so `--march=z17` generates `arch14` code in LLVM while onnx-mlir still targets z17. On x86 and Apple silicon it is the CPU named by `--march` (e.g. `znver3`, `apple-m4`), unless `--mcpu` is set.

Two options change only what LLVM receives, leaving onnx-mlir's decisions on `--march`:
- `--llvm-mcpu=<cpu>` replaces the derived CPU, including the IBM Z cap. For example, `--march=z17 --llvm-mcpu=arch15` measures arch15 code generation, and `--march=apple-m4 --llvm-mcpu=apple-m1` builds code that runs on an M1.
- `--llvm-mattr=<features>` adds LLVM target features, as for the `--mattr` option of `opt` and `llc` (e.g. `--llvm-mattr=-neon`). onnx-mlir still vectorizes for `--march`, so removing a vector feature makes LLVM scalarize that code.

Both also set the data layout of the module. Use `-v` to see the `opt` and `llc` commands with their `--mcpu` and `--mattr`.
