<!--- SPDX-License-Identifier: Apache-2.0 -->

# Build and test for Accelerator NNPA

Neural Network Processing Assist Facility (NNPA) is implemented on processor units of IBM z16. Onnx-mlir can use it via  [IBM Z Deep Neural Network Library (zDNN)](https://github.com/IBM/zDNN). Building and lit tests runs on other IBM Z systems(eg. z15), but numerical tests need to run on z16.

## Build

Add following CMake option to build onnx-mlir for NNPA. Regarding build command for Linux OS, see [here](BuildOnLinuxOSX.md/#build)

- `-DONNX_MLIR_ACCELERATORS=NNPA`

## Run on several zAIUs

Each processor chip has one zAIU, used by the cores of that chip. With `OMP_NUM_THREADS=N`, the runtime splits a large zAIU operation into tiles and runs them on N OpenMP threads. `OM_NUM_ZAIU_THREADS=N` sets the number of threads for the zAIU operations only. The threads use as many zAIUs as the chips they run on, so each thread should run on its own chip. The OpenMP placement settings decide where the threads run:

| Process | Setting |
|---|---|
| A C or C++ program with one model and no other OpenMP runtime | `OMP_PLACES=sockets OMP_PROC_BIND=close` |
| A process with other OpenMP runtimes or several models, such as Python with PyTorch, or the prefill and decode models of an LLM | `KMP_AFFINITY=granularity=socket,scatter,reset` |
| The same, when the process owns the machine | `KMP_AFFINITY=granularity=socket,scatter,norespect` |

When there are several zAIU threads and none of `OMP_PLACES`, `OMP_PROC_BIND`, `GOMP_CPU_AFFINITY` and `KMP_AFFINITY` is set, the runtime of each model uses `KMP_AFFINITY=granularity=socket,scatter,reset` for its libomp, so most processes need no setting. To leave the threads unbound, set `OMP_PROC_BIND=false`. The runtime prints a warning once per model when its threads are not bound to distinct CPUs, for example with `OMP_PROC_BIND=false`, or with `OMP_PLACES=sockets` or `KMP_AFFINITY=granularity=socket,scatter` in a process with several models.

Why the setting depends on the process: each model links its own copy of the LLVM OpenMP runtime (libomp), and PyTorch loads the GNU one (libgomp). Each runtime builds its places from the CPU mask of the thread that starts it, usually the caller's thread, which has the whole machine, or the CPUs given by `taskset` or a cgroup. The first runtime that uses places binds the caller's thread to one chip, so a libomp that starts later on that thread sees only that chip and runs all its threads there. `KMP_AFFINITY` is read only by libomp, so it leaves libgomp alone. With `reset`, libomp restores the caller's mask after each outermost parallel region, so the next libomp sees the whole mask, at about 1.3 us more per region. With `norespect`, libomp ignores the caller's mask, including one set by `taskset` or a cgroup.

In such a process, `OMP_PLACES=sockets` or `KMP_AFFINITY=granularity=socket,scatter` without `reset` or `norespect` puts all the threads of the later models on one chip, where they share one zAIU: on the prefill of granite-4.0-350m at sequence length 512 with 8 threads, `scatter` alone took 90.8 ms, against 58.4 ms with `norespect`. `reset` was 0-5% slower than `norespect` with batch size 8, mostly on short sequences.

A process that loads several models loads several copies of libomp, which stops with `OMP: Error #15` unless `KMP_DUPLICATE_LIB_OK=TRUE` is set.

## Test

### Lit tests

The lit tests for NNPA are included in `test/mlir/accelerators/nnpa`. When building onnx-mlir for NNPA, these lit tests also run with the following same command with CPU.

```
cmake --build . --target check-onnx-lit
```

### Numerical tests

Numerical tests for NNPA are provided in `test/accelerators/NNPA/numerical`. Currently tests for Conv2D, MatMul2D, Gemm, LSTM, and GRU are provided and run using following command. These tests can check if a zDNN instruction is included in the generated shared library using an environment variable `TEST_INSTRUCTION`. Also, to check the accuracy of the results, ATOL and RTOL can be set by using environment `TEST_ATOL` and `TEST_RTOL`. An environment variable `TEST_DATARANGE` are provided to set lower and upper bound of data range. They can be set "<lower bound>,<upper bound>" such as "-0.1,0.1". To configure the test cases, an environment variable `TEST_CONFIG` are provided. Current configurations are written in section of each test below.

```
cmake --build . --config Release --target check-onnx-numerical-nnpa
```

These tests uses the same test code with numerical tests for CPU (`test/modellib` and `test/numerial`), but uses different cmake file(`test/accelerator/NNPA/numerical/CMakeLists.txt`).

##### Conv2D
Since Conv2D in zDNN library only supports the case where dilation equals to one, dilation is always set to one in the test. Also, padding types are set as VALID and SAME_UPPER since they are only suppored. All dimensions are static since dynamic height and weight dimension are currently not supported. These configurations are set automatically when using `--maccel=NNPA`, which are equivalent to manually setting the environment variable `TEST_CONFIG` to "-dim=static -dilation=1 -padding=valid_upper".

##### Gemm
`alpha` and `beta` in Gemm are always one, which are supported case by zDNN library. These configurations are set automatically when using `--maccel=NNPA`, which are equivalent to manually setting the environment variable `TEST_CONFIG` to "-alpha=1 -beta=1".

##### LSTM
Peephole tensor is not tested since LSTM in zDNN library does not support it. These configurations are set automatically when using `--maccel=NNPA`, which are equivalent to manually setting the environment variable `TEST_CONFIG` to "-peephole=0".

##### GRU
GRU of zDNN library supports only the case where the linear transformation is applied before multiplying by the output of the reset gata. It is configured automatically when using `--maccel=NNPA`, which are equivalent to manually setting the environment variable `TEST_CONFIG` to "-linearBeforeReset=1".

### Backend tests

Backend tests for NNPA are provided in `test/accelerators/NNPA/backend`. It can be run with following command. Only test cases supported by zDNN runs as listed in `test/accelerators/NNPA/backend/CMakeLists.txt`.

```
cmake --build . --config Release --target check-onnx-backend-nnpa
```

ATOL and RTOL for NNPA are set using environment variables `TEST_ATOL` and `TEST_RTOL` in the `CMakeLists.txt`.
Also, the environment variables `TEST_INSTRUCTION_CHECK` and `TEST_CASE_BY_USER` allow you to check if the NNPA instruction is generated in the shared library. In `CMakeLists.txt`, `TEST_INSTRUCTION_CHECK` is set to true and `TEST_CASE_BY_USER` contains the test case and instruction name. If the instruction name is not found in the shared library, the test will fail.
