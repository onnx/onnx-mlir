# Building and Using PyRuntimeC in Lightweight Mode

## Overview

The onnx-mlir compiler can compile an ONNX model into a shared library (`.so` file) and provides a Python driver called PyRuntimeC to execute the generated shared library through Python code. 

Traditionally, PyRuntimeC is built alongside the onnx-mlir compiler, which requires building the entire llvm_project. This document describes a lightweight approach to build PyRuntimeC **without** requiring llvm_project or other onnx-mlir compiler components. This enables users to easily build the Python driver for model execution on different systems.

## Prerequisites

- CMake (version 3.26 or higher)
- Python 3.x with pip
- C++ compiler with C++17 support
- onnx-mlir source code (cloned from repository)
- git 2.25 or higher and access to GitHub, to fetch the OpenMP runtime's sources (see below)

## Installing with pip

The `om_pyrt` package can be built and installed in a single step using `pip install`. This automatically runs the CMake build for the lightweight PyRuntimeC and packages the result.

### 1. Set Up Python Virtual Environment

First, create and activate a Python virtual environment (recommended):

```bash
python -m venv path/to/store/your/venv
source path/to/store/your/venv/bin/activate
```

### 2. Build and Install

From the onnx-mlir source root:

```bash
git clone --recursive https://github.com/onnx/onnx-mlir.git
cd onnx-mlir
pip install .
```

This will:
- Configure CMake with `-DONNX_MLIR_TARGET_TO_BUILD=OMPyRt`
- Build the C++ extensions (PyRuntimeC, PyOMCompileC)
- Build the shared OpenMP runtime (`libomp.so`, `.dylib` on macOS), needed by models compiled with `--parallel`, from libomp's sources, fetched at the llvm-project commit in `utils/clone-mlir.sh`
- Install the `om_pyrt` Python package

## Building with CMake (alternative)

If you prefer to use CMake directly (e.g., for development or debugging), you can still build manually:

1. **Create a new build directory:**
   ```bash
   git clone --recursive https://github.com/onnx/onnx-mlir.git
   mkdir onnx-mlir/build-light
   cd onnx-mlir/build-light
   ```

2. **Configure and build:**
   ```bash
   cmake .. -DONNX_MLIR_TARGET_TO_BUILD=OMPyRt
   make
   ```

3. **Create and install the package:**
   ```bash
   cmake --build . --target OMCreateOMPyRtPackage
   pip install src/Runtime/python/om_pyrt
   ```

   Alternatively, for development mode (editable install):
   ```bash
   pip install -e src/Runtime/python/om_pyrt
   ```

## Using PyRuntimeC

The Python driver can be integrated with different Python packages:

### Recommended Package: `om_pyrt`

The `om_pyrt` package (located in `src/Runtime/python/om_pyrt`) provides:
- Python code for model compilation
- Inference capabilities
- Test utilities

**Basic usage example:**
```python
import numpy as np
import om_pyrt

# Initialize the inference session with a compiled model
sess = om_pyrt.InferenceSession("./model.so")

# Prepare inputs
input_data = np.random.randn(1, 3, 224, 224).astype(np.float32)

# Run inference
outputs = sess.run([input_data])

# Process outputs
print(outputs)
```

### Integration with PyTorch: `torch_onnxmlir`

The driver is also used by `torch_onnxmlir`, which enables onnx-mlir to function as a PyTorch backend. Refer to [doc](RunTorchModel.md)

## Additional Resources

- For detailed information about the `om_pyrt` package, see `src/Runtime/python/om_pyrt/README.md`
- For model compilation utilities, see `src/Runtime/python/OMPyCompile/README.md`
- For general onnx-mlir build instructions, refer to the main documentation

## Troubleshooting

### Common Issues

- **CMake configuration fails**: Ensure you're using CMake 3.15 or higher
- **Python package installation fails**: Verify your virtual environment is activated
- **Import errors**: Confirm the package was installed successfully with `pip list | grep om_pyrt`

### Some details

In lightweight mode, only the following components are built:
- **OMTensorUtils** (`src/Runtime`)
- **Python driver** (`src/Runtime/python`)
- **Utility functions**
- **third_party/pybind11**
- **Shared OpenMP runtime** (`libomp.so`, `src/Runtime/omp`). PyRuntimeC loads it before any model, unless a libomp of that name is already loaded, so that all models in the process share one OpenMP runtime. If the package is ever repaired with `auditwheel`, exclude it (`--exclude libomp.so`): a renamed copy is no longer found by the models (see [OpenMPRuntime.md](OpenMPRuntime.md)). Models compiled with `--omp-runtime=static` embed their own copy and do not need it. Its sources are fetched into the build directory: a shallow, sparse git checkout of the few llvm-project directories libomp's build reads, at the commit in `utils/clone-mlir.sh` (see [OpenMPRuntime.md](OpenMPRuntime.md)); no llvm-project checkout is needed. Without access to GitHub, point `-DONNX_MLIR_LLVM_PROJECT_DIR` to an llvm-project checkout (with `pip install .`: `-Ccmake.define.ONNX_MLIR_LLVM_PROJECT_DIR=...`). To build without the shared runtime, use `-DONNX_MLIR_ENABLE_OPENMP=OFF`.

The lightweight PyRuntimeC build is controlled by the CMake option: `ONNX_MLIR_TARGET_TO_BUILD=OMPyRt`

