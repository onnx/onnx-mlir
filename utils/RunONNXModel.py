#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

##################### RunONNXModel.py #########################################
#
# Copyright 2019-2026 The IBM Research Authors.
#
################################################################################
#
# This script is to run and debug an onnx model.

################################################################################

import os
import sys
import argparse

# import onnx
import time
import signal
import subprocess
import numpy as np
import tempfile
import json
import importlib.util
import shlex
import shutil

# from onnx import numpy_helper
# from onnx.mapping import TENSOR_TYPE_TO_NP_TYPE
from collections import OrderedDict

################################################################################
# Test environment and set global environment variables.
VERBOSE = os.environ.get("VERBOSE", False)


def import_driver():
    global ONNX_MLIR, args
    try:
        # TODO: do we still use this?
        from onnxmlir import InferenceSession as SessionWrapper

        args.use_onnxmlir = True
    except ImportError:
        args.use_onnxmlir = False

        ONNX_MLIR_EXENAME = "onnx-mlir.exe" if sys.platform == "win32" else "onnx-mlir"
        ONNX_MLIR = None
        RUNTIME_DIR = None

        # TODO: would we want to eliminate ONNX_MLIR_HOME?
        # Strategy 1: Use ONNX_MLIR_HOME environment variable if set
        if os.environ.get("ONNX_MLIR_HOME", None):
            onnx_mlir_home = os.environ["ONNX_MLIR_HOME"]
            ONNX_MLIR = os.path.join(onnx_mlir_home, "bin", ONNX_MLIR_EXENAME)
            RUNTIME_DIR = os.path.join(onnx_mlir_home, "lib")

        # Strategy 2: Search PATH for onnx-mlir binary
        # shutil.which() searches all directories in the PATH environment variable
        if ONNX_MLIR is None or not os.path.isfile(ONNX_MLIR):
            onnx_mlir_path = shutil.which(ONNX_MLIR_EXENAME)
            if onnx_mlir_path:
                # Resolve symbolic links to find the actual binary location
                onnx_mlir_path = os.path.realpath(onnx_mlir_path)
                ONNX_MLIR = onnx_mlir_path
                # Assume runtime lib is in ../lib relative to bin directory
                # e.g., if binary is /usr/local/bin/onnx-mlir, lib is /usr/local/lib
                bin_dir = os.path.dirname(onnx_mlir_path)
                RUNTIME_DIR = os.path.join(os.path.dirname(bin_dir), "lib")

        # If still not found, raise error
        if ONNX_MLIR is None or not os.path.isfile(ONNX_MLIR):
            raise RuntimeError(
                "Cannot find onnx-mlir binary. Please either:\n"
                " 1) Set environment variable ONNX_MLIR_HOME to the path to onnx-mlir\n"
                "    (e.g., path-to-onnx-mlir/build/Debug, the parent folder containing bin, lib, etc)\n"
                " 2) Add onnx-mlir to your PATH (e.g., export PATH=/path/to/onnx-mlir/bin:$PATH)\n"
                " 3) Install onnx-mlir to a standard location that is already in PATH"
            )

        # Include runtime directory in python paths, so PyRuntime can be imported.
        if RUNTIME_DIR and os.path.isdir(RUNTIME_DIR):
            sys.path.append(RUNTIME_DIR)

        # Check and import Onnx Mlir Execution session / python interface.
        try:
            from PyRuntime import OMExecutionSession as SessionWrapper
        except ImportError:
            raise ImportError(
                " To compile a model, you can either\n 1) install the onnxmlir package to use the compiler container,"
                " or\n 2) set environment variable ONNX_MLIR_HOME to use the native compiler.\n"
                " The execution of the two approaches just failed in your environment."
                " For trouble shooting, please refer to docs/DebuggingNumericalError.md for details"
            )
    return SessionWrapper


################################################################################
# Support functions for parsing environment.


def valid_onnx_input(fname):
    valid_exts = ["onnx", "mlir", "onnxtext"]
    ext = os.path.splitext(fname)[1][1:]

    if ext not in valid_exts:
        parser.error(
            "Only accept an input model with one of extensions {}".format(valid_exts)
        )
    return fname


def check_positive(argname, value):
    value = int(value)
    if value <= 0:
        parser.error("Value passed to {} must be positive".format(argname))
    return value


def check_non_negative(argname, value):
    value = int(value)
    if value < 0:
        parser.error("Value passed to {} must be non-negative".format(argname))
    return value


################################################################################
# Command arguments.

parser = argparse.ArgumentParser()
parser.add_argument(
    "-m",
    "--model",
    type=lambda s: valid_onnx_input(s),
    help="Path to an ONNX model (.onnx, .mlir, or .onnxtext).",
)
parser.add_argument(
    "--config-file",
    metavar="PATH",
    type=str,
    help="File to the configuration, a .yaml file. This file allows user to"
    "define their own default value for arguments."
    "An example can be found at utils/example-cfg.yaml",
)
parser.add_argument(
    "-c",
    "--compile-args",
    type=str,
    default="",
    help="Arguments passed directly to onnx-mlir command." " See bin/onnx-mlir --help.",
)
parser.add_argument(
    "-C", "--compile-only", action="store_true", help="Only compile the input model."
)
parser.add_argument("--print-input", action="store_true", help="Print out inputs.")
parser.add_argument(
    "--print-output",
    action="store_true",
    help="Print out inference outputs produced by onnx-mlir.",
)
parser.add_argument(
    "--print-signatures",
    action="store_true",
    help="Print out the input and output signatures of the model.",
)
parser.add_argument(
    "--print-compilation-info",
    action="store_true",
    help="Print out the compilation info stored in the compiled model.",
)
parser.add_argument(
    "--save-onnx",
    metavar="PATH",
    type=str,
    help="File path to save the onnx model. Only effective if --verify=onnxruntime.",
)
parser.add_argument(
    "--verify",
    choices=["onnxruntime", "ref"],
    help="Verify the output by using onnxruntime or reference"
    " inputs/outputs. By default, no verification. When being"
    " enabled, --verify-with-softmax or --verify-every-value"
    " must be used to specify verification mode.",
)
parser.add_argument(
    "--verify-all-ops",
    action="store_true",
    help="Verify all operation outputs when using onnxruntime.",
)
parser.add_argument(
    "--verify-with-softmax",
    metavar="AXIS_INDEX",
    type=str,
    default=None,
    help="Verify the result obtained by applying softmax along with"
    " specific axis. The axis can be specified"
    " by --verify-with-softmax=<axis>.",
)
parser.add_argument(
    "--verify-with-cosine-similarity",
    action="store_true",
    help="Verify the output using cosine similarity between actual and reference outputs."
    " Each output tensor is flattened and compared independently.",
)
parser.add_argument(
    "--cosine-threshold",
    type=str,
    default="0.99",
    help="Cosine similarity threshold for verification. Values >= threshold are considered correct."
    " Default is 0.99. Valid range: -1.0 to 1.0.",
)
parser.add_argument(
    "--verify-every-value",
    action="store_true",
    help="Verify every value of the output using atol and rtol.",
)
parser.add_argument(
    "--rtol", type=str, default="0.05", help="Relative tolerance for verification."
)
parser.add_argument(
    "--atol", type=str, default="0.01", help="Absolute tolerance for verification."
)
parser.add_argument(
    "-onnxmlir-args",
    type=str,
    default="",
    help="Options passed to onnxmlir. Used with --use-onnxmlir",
)

lib_group = parser.add_mutually_exclusive_group()
lib_group.add_argument(
    "--save-model",
    metavar="PATH",
    type=str,
    help="Path to a folder to save the compiled model."
    "The file name for the model is determined by --default-model-name",
)
lib_group.add_argument(
    "--load-model",
    metavar="PATH",
    type=str,
    help="Path to a folder to load a compiled model (.so) for "
    "inference, and the ONNX model will not be re-compiled."
    "The file name for the model is determined by --default-model-name",
)
lib_group.add_argument(
    "--cache-model",
    metavar="PATH",
    type=str,
    help="Path to a folder to save the load a compiled model if the compiled model exists."
    "Otherwise, compile model and save it into this folder."
    "This argument is the combination of --load-model and --save-model",
)

parser.add_argument(
    "-o",
    "--default-model-name",
    metavar="MODEL_NAME",
    type=str,
    default="model",
    help="Change the default model name that is used for two generated files: "
    " .so and .constants.bin. Default is model.",
)

parser.add_argument(
    "--save-ref",
    metavar="PATH",
    type=str,
    help="Path to a folder to save the inputs and outputs in protobuf.",
)
parser.add_argument(
    "--use-npy",
    action="store_true",
    help="Use .npy format instead of .pb format when reading/writing reference inputs/outputs.",
)
data_group = parser.add_mutually_exclusive_group()
data_group.add_argument(
    "--load-ref",
    metavar="PATH",
    type=str,
    help="Path to a folder containing reference inputs and outputs stored in protobuf."
    " If --verify=ref, inputs and outputs are reference data for verification.",
)
data_group.add_argument(
    "--inputs-from-arrays", help="List of numpy arrays used as inputs for inference."
)
data_group.add_argument(
    "--load-ref-from-numpy",
    metavar="PATH",
    type=str,
    help="Path to a python script that defines variables inputs and outputs that are"
    " a list of numpy arrays. "
    " For example, inputs = [np.array([1], dtype=np.int64), np.array([2], dtype=np.float32]."
    " Variable outputs can be omitted if --verify is not used.",
)
data_group.add_argument(
    "--shape-info",
    type=str,
    help="Shape for each dynamic input of the model, e.g. 0:1x10x20,1:7x5x3. "
    "Used to generate random inputs for the model if --load-ref is not set.",
)

parser.add_argument(
    "--lower-bound",
    type=str,
    help="Lower bound values for each data type. Used inputs."
    " E.g. --lower-bound=int64:-10,float32:-0.2,uint8:1."
    " Supported types are bool, uint8, int8, uint16, int16, uint32, int32,"
    " uint64, int64,float16, float32, float64.",
)
parser.add_argument(
    "--upper-bound",
    type=str,
    help="Upper bound values for each data type. Used to generate random inputs."
    " E.g. --upper-bound=int64:10,float32:0.2,uint8:9."
    " Supported types are bool, uint8, int8, uint16, int16, uint32, int32,"
    " uint64, int64, float16, float32, float64.",
)
parser.add_argument(
    "--input-value",
    type=str,
    help="Per-input data fill specification, overriding --lower-bound/--upper-bound"
    " for individual tensors."
    " Format: INPUT_ID:spec1 spec2 ..., INPUT_ID:spec, ..."
    " where INPUT_ID is an integer >= 0, a range (e.g. 2-5), or -1 for all inputs,"
    " and each spec is one of:"
    " min<num> (lower bound for random fill),"
    " max<num> (upper bound for random fill),"
    " val<num> (constant fill, equivalent to min=max=num),"
    " soz<num> (sequence-of-ones-then-zeros along the innermost dimension:"
    " <num> leading ones per row followed by zeros;"
    " use soz-1 to pick a random count in [1, innerDim-1] for each row independently;"
    " values >= innerDim are capped to all ones;"
    " well suited for sequence-length and attention-mask inputs)."
    " E.g. --input-value=0:min-1.0max1.0,1:val0 sets input 0 to random in [-1,1]"
    " and input 1 to all zeros."
    " Per-input specs take priority over --lower-bound and --upper-bound.",
)
parser.add_argument(
    "-w",
    "--warmup",
    type=lambda s: check_non_negative("--warmup", s),
    default=0,
    help="The number of warmup inference runs.",
)
parser.add_argument(
    "-n",
    "--n-iteration",
    type=lambda s: check_positive("--n-iteration", s),
    default=1,
    help="The number of inference runs excluding warmup.",
)
parser.add_argument(
    "--seed",
    type=str,
    default="42",
    help="seed to initialize the random num generator for inputs.",
)
parser.add_argument(
    "--write-compile-log",
    action="store",
    nargs="?",
    metavar="PATH",
    const="compile.log",
    default=None,
    help="Output compilation messages to file, default compile.log.",
)
parser.add_argument(
    "--write-runtime-log",
    action="store",
    nargs="?",
    metavar="PATH",
    const="runtime.log",
    default=None,
    help="Output runtime profile info to file, default runtime.log. "
    "These information will be printed out if the model is compiled with --profile-ir flag",
)
parser.add_argument(
    "--report",
    action="store",
    nargs="?",
    metavar="MAKE_REPORT_OPTIONS",
    const="",
    default=None,
    help="After the run, call utils/make-report.py on the runtime log, passing "
    "MAKE_REPORT_OPTIONS (a single quoted string, e.g. --report='-l 2 -u ms'). "
    "The runtime log (-r) and warmup count (-w) are filled in automatically; "
    "unless given, '-m 0.5' is used and the time unit (-u) is picked so that "
    "reported times are not tiny fractions. Implies --write-runtime-log "
    "(default runtime.log). Requires a model compiled with --profile-ir.",
)


def verify_arg():
    if (
        args.verify
        and (args.verify_with_softmax is None)
        and (not args.verify_every_value)
        and (not args.verify_with_cosine_similarity)
    ):
        raise RuntimeError(
            "Choose verification mode: --verify-with-softmax or "
            "--verify-every-value or --verify-with-cosine-similarity or combinations"
        )
    if args.verify_with_softmax is not None and (not args.verify):
        raise RuntimeError("Must specify --verify to use --verify-with-softmax")
    if args.verify_every_value and (not args.verify):
        raise RuntimeError("Must specify --verify to use --verify-every-value")
    if args.verify_with_cosine_similarity and (not args.verify):
        raise RuntimeError(
            "Must specify --verify to use --verify-with-cosine-similarity"
        )

    if args.verify and args.verify.lower() == "onnxruntime":
        if not args.model or (args.model and not args.model.endswith(".onnx")):
            raise RuntimeError(
                "Set input onnx model using argument --model when verifying"
                " using onnxruntime."
            )


################################################################################
# Support functions for RunONNXModel functionality.
# Functions are free of args (all needed parameters are passed to the function).

# A type mapping from MLIR to Numpy.
MLIR_TYPE_TO_NP_TYPE = {
    "f64": np.dtype("float64"),
    "f32": np.dtype("float32"),
    "f16": np.dtype("float16"),
    "i64": np.dtype("int64"),
    "i32": np.dtype("int32"),
    "i16": np.dtype("int16"),
    "i8": np.dtype("int8"),
    "ui64": np.dtype("uint64"),
    "ui32": np.dtype("uint32"),
    "ui16": np.dtype("uint16"),
    "ui8": np.dtype("uint8"),
    "i1": np.dtype("bool"),
    "string": np.dtype("str_"),
}

# Default lower bound for generating random inputs.
DEFAULT_LB = {
    "float64": -0.1,
    "float32": -0.1,
    "float16": -0.1,
    "int64": -10,
    "int32": -10,
    "int16": -10,
    "int8": -10,
    "uint64": 0,
    "uint32": 0,
    "uint16": 0,
    "uint8": 0,
    # For some reason, random.uniform with lb/ub to 0/1 resulted in 1 only.
    "bool": -10,  # treated as int32
}

# Default upper bound for generating random inputs.
DEFAULT_UB = {
    "float64": 0.1,
    "float32": 0.1,
    "float16": 0.1,
    "int64": 10,
    "int32": 10,
    "int16": 10,
    "int8": 10,
    "uint64": 10,
    "uint32": 10,
    "uint16": 10,
    "uint8": 10,
    # For some reason, random.uniform with lb/ub to 0/1 resulted in 1 only.
    "bool": 9,  # treated as int32
}


def ordinal(n):
    suffix = ["th", "st", "nd", "rd", "th"][min(n % 10, 4)]
    if 11 <= (n % 100) <= 13:
        suffix = "th"
    return str(n) + suffix


def softmax(x, axis_value):
    return np.exp(x) / np.sum(np.exp(x), axis=axis_value, keepdims=True)


def cosine_similarity(actual, reference):
    """Compute cosine similarity between two arrays.

    Formula: cos(θ) = (A · B) / (||A|| * ||B||)
    Returns value in range [-1, 1].
    """
    # In float64: integer outputs would overflow in their own type (int32 sums
    # of squares overflow from a few hundred thousand values of magnitude 100).
    actual_flat = actual.flatten().astype(np.float64)
    reference_flat = reference.flatten().astype(np.float64)

    dot_product = np.dot(actual_flat, reference_flat)
    norm_actual = np.linalg.norm(actual_flat)
    norm_reference = np.linalg.norm(reference_flat)

    # Handle zero vectors.
    if norm_actual == 0.0 or norm_reference == 0.0:
        return 1.0 if norm_actual == 0.0 and norm_reference == 0.0 else 0.0

    return dot_product / (norm_actual * norm_reference)


def extend_model_output(model, intermediate_outputs):
    # Run shape inference to make sure we have valid tensor value infos for all
    # intermediate tensors available
    import onnx

    model = onnx.shape_inference.infer_shapes(model)
    value_infos = {vi.name: vi for vi in model.graph.value_info}
    graph_inputs = {vi.name: vi for vi in model.graph.input}
    graph_outputs = {vi.name: vi for vi in model.graph.output}

    # Retrieve tensor value info for each intermediate output
    new_outputs = []
    for name in intermediate_outputs:
        if name in value_infos:
            new_outputs.append(value_infos[name])
        elif name in graph_inputs:
            new_outputs.append(graph_inputs[name])
        elif name in graph_outputs:
            new_outputs.append(graph_outputs[name])
        else:
            raise RuntimeError(f"Unable to find value infos for {name}")

    # Clear old graph outputs and replace by new set of intermediate outputs
    while len(model.graph.output):
        model.graph.output.pop()

    model.graph.output.extend(new_outputs)
    return model


def get_names_in_signature(signature):
    names = []
    # Load the input signature.
    signature_dict = json.loads(signature)
    for sig in signature_dict:
        names.append(sig["name"])
    return names


def read_input_from_refs(num_inputs, load_ref_filename, is_load_ref, use_npy=False):
    print("Reading inputs from {} ...".format(load_ref_filename))
    inputs = []

    if is_load_ref:
        if use_npy:
            for i in range(num_inputs):
                input_file = load_ref_filename + "/input_{}.npy".format(i)
                input_np = np.load(input_file)
                inputs += [input_np]
        else:
            import onnx
            from onnx import numpy_helper

            for i in range(num_inputs):
                input_file = load_ref_filename + "/input_{}.pb".format(i)
                input_ts = onnx.TensorProto()
                with open(input_file, "rb") as f:
                    input_ts.ParseFromString(f.read())
                input_np = numpy_helper.to_array(input_ts)
                inputs += [input_np]
    else:
        spec = importlib.util.spec_from_file_location("om_load_ref", load_ref_filename)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        inputs = module.inputs

    for i in range(len(inputs)):
        input_np = inputs[i]
        print(
            "  - {} input: [{}x{}]".format(
                ordinal(i + 1),
                "x".join([str(i) for i in input_np.shape]),
                input_np.dtype,
            )
        )

    print("  done.\n")
    return inputs


def read_output_from_refs(num_outputs, load_ref_filename, is_load_ref, use_npy=False):
    print("Reading reference outputs from {} ...".format(load_ref_filename))
    reference_output = []

    if is_load_ref:
        if use_npy:
            for i in range(num_outputs):
                output_file = load_ref_filename + "/output_{}.npy".format(i)
                output_np = np.load(output_file)
                reference_output += [output_np]
        else:
            import onnx
            from onnx import numpy_helper

            for i in range(num_outputs):
                output_file = load_ref_filename + "/output_{}.pb".format(i)
                output_ts = onnx.TensorProto()
                with open(output_file, "rb") as f:
                    output_ts.ParseFromString(f.read())
                output_np = numpy_helper.to_array(output_ts)
                reference_output += [output_np]
    else:
        spec = importlib.util.spec_from_file_location(
            "om_load_ref_output", load_ref_filename
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        reference_output = module.outputs

    for i in range(len(reference_output)):
        output_np = reference_output[i]
        print(
            "  - {} output: [{}x{}]".format(
                ordinal(i + 1),
                "x".join([str(i) for i in output_np.shape]),
                output_np.dtype,
            )
        )
    print("  done.\n")
    return reference_output


# Cap how many individual mismatches get printed for a single output tensor,
# so that one badly-mismatched output doesn't flood stdout and hide the
# status of the other outputs.
MAX_ERRORS_TO_PRINT = 10


def verify_outs(
    actual_outs, ref_outs, atol, rtol, max_errors_to_print=MAX_ERRORS_TO_PRINT
):
    # Vectorized: a Python loop over every value takes minutes on large outputs.
    if np.issubdtype(actual_outs.dtype, np.dtype(bool).type):
        correct = actual_outs == ref_outs
    else:
        # Same test as assert_allclose: |actual - desired| <= atol + rtol * |desired|.
        correct = np.isclose(actual_outs, ref_outs, rtol=float(rtol), atol=float(atol))
    total_elements = correct.size
    mismatches = np.argwhere(~correct)
    mismatched_elements = len(mismatches)
    printed_errors = min(mismatched_elements, max_errors_to_print)
    for index in mismatches[:printed_errors]:
        index = tuple(int(i) for i in index)
        print(
            "  at {}".format(index),
            "mismatch {} (actual)".format(actual_outs[index]),
            "vs {} (reference)".format(ref_outs[index]),
        )
    if mismatched_elements == 0:
        print("  correct.\n")
        return True
    if mismatched_elements > printed_errors:
        print(
            "  ... {} more mismatch(es) not shown.".format(
                mismatched_elements - printed_errors
            )
        )
    print(
        "  got mismatched elements {}/{}.\n".format(mismatched_elements, total_elements)
    )
    return False


def data_without_top_bottom_quartile(data, percent):
    data = np.array(sorted(data))
    trim = int(percent * data.size / 100.0)
    if trim == 0 or data.size - 2 * trim < 1:
        # Want at least one element, return as is.
        return data
    return data[trim:-trim]


def pick_report_time_unit(inference_time, min_percent):
    # Pick the largest unit in which the smallest op still reported
    # (min_percent of the inference time) is at least 0.1, so that the report
    # reads e.g. "186.1" or "0.9" rather than "0.0009". E.g. a 186ms model
    # with -m 0.5 reports in ms (smallest op 0.93ms), a 1ms one in us.
    smallest = inference_time * (min_percent if min_percent > 0 else 0.5) / 100
    for unit, scale in (("s", 1), ("ms", 1e3)):
        if smallest * scale >= 0.1:
            return unit
    return "us"


def run_make_report(report_options, log_file, warmup, inference_time):
    # Call make-report.py on the runtime log, appending the user options. The
    # -w/-m/-u defaults below are only added for options the user did not give.
    user_opts = shlex.split(report_options)

    def has_opt(short, long):
        return any(
            o == short
            or o.startswith(long)
            or (o.startswith(short) and not o.startswith("--"))
            for o in user_opts
        )

    cmd = [
        sys.executable,
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "make-report.py"),
        "-r",
        log_file,
    ]
    if not has_opt("-w", "--warmup"):
        cmd += ["-w", str(warmup)]
    min_percent = 0.5
    if not has_opt("-m", "--min"):
        cmd += ["-m", str(min_percent)]
    else:
        # Recover the user's value to choose the unit consistently.
        for i, o in enumerate(user_opts):
            try:
                if o in ("-m", "--min"):
                    min_percent = float(user_opts[i + 1])
                elif o.startswith("--min="):
                    min_percent = float(o[len("--min=") :])
                elif o.startswith("-m") and len(o) > 2:
                    min_percent = float(o[2:])
            except (IndexError, ValueError):
                pass
    if not has_opt("-u", "--unit"):
        cmd += ["-u", pick_report_time_unit(inference_time, min_percent)]
    cmd += user_opts
    print("Making report:", shlex.join(cmd), flush=True)
    ret = subprocess.run(cmd)
    if ret.returncode != 0:
        print(f"error: make-report.py failed with code {ret.returncode}")


def cache_string(model_name, compile_option):
    return json.dumps({"model": model_name, "compile_option": compile_option})


def check_mlir_has_entry_point(mlir_path):
    # A .mlir model with no "onnx.EntryPoint" compiles successfully but has no
    # function to call at runtime, so it silently fails to run. Catch it early.
    with open(mlir_path, "r") as f:
        if "onnx.EntryPoint" not in f.read():
            print(
                'Invalid mlir model "'
                + mlir_path
                + '": missing "onnx.EntryPoint". The model would compile but '
                "silently fail to run."
            )
            exit(1)


################################################################################
# Inference Session implementing RunONNXModel.
#
# Constructor: fetch the model and compile if needed, save model if requested.
# process_inputs: initialize the inputs, which can come from various sources.
# run_inference: run one inference using the inputs set in process_inputs.
# process_output: verify values generated in run, save outputs,...
# process_perf_results: compute and print performance data.
#
# run_performance_test: process inputs, perform several inferences (warmup and perf),
#   process performance results and validate outputs,


class InferenceSession:
    """
    Init the class by loading / compiling and build an execution session.
    model_file: the file name of the model, possibly needing compilation.
    options: parsed and added into args.
    """

    # Init load the model or compile it, and build an execution session.
    # For init, either options have been parsed because this file is executed
    # as a main, or a model_file is expected as parameter to init.
    # In either case, args will be parsed and thus be available.
    #
    # Object variables are:
    #  default_model_name
    #  model_dir
    #  session
    #  inputs (definition of inputs delayed to process_inputs).
    #  input_names, output_names
    #  temp_dir

    def __init__(self, session_wrapper, model_file=None, **kwargs):
        global args

        self.session_wrapper = session_wrapper
        # Get options passes, if any.
        options = kwargs["options"] if "options" in kwargs.keys() else ""
        # Add model file to options, if given.
        if model_file:
            if model_file.endswith(".onnx") or model_file.endswith(".mlir"):
                options += " --model=" + model_file
            else:
                options += " --load-model=" + model_file
        # Parse options
        if options:
            args = parser.parse_args(shlex.split(options))

        # Default model name that will be used for the compiled model.
        # e.g. model.so, model.constants.bin, ...
        # If the default value of default_model_name is changed to "",
        # the original model name from --model can be used as the
        # default model name. It's my preference.
        # No impact if "--cache-model" and "--model" are used together
        """ 
        if args.default_model_name == "":
            if args.model:
                # Use the model name without the suffix .onnx or .mlir
                self.default_model_name = os.path.basename(os.path.abspath(args.model)[:-5]) 
            else:
                self.default_model_name = "model"
        else:
            self.default_model_name = "model"
        """
        self.default_model_name = args.default_model_name

        # Handle cache_model.
        if args.cache_model:
            shared_lib_path = args.cache_model + f"/{self.default_model_name}.so"
            if not os.path.exists(shared_lib_path):
                print(
                    'Cached compiled model not found in "'
                    + args.cache_model
                    + '": save model this run.'
                )
                if not args.model:
                    print("error: no input model to compile, use argument --model.")
                    print(parser.format_usage())
                    exit(1)
                args.save_model = args.cache_model
            else:
                print(
                    'Cached compiled model found in "'
                    + args.cache_model
                    + '": load model this run.'
                )
                args.load_model = args.cache_model
            args.cache_model = None

        # Prepare onnx model for verifying output with onnxruntime
        if (
            not args.use_onnxmlir
            and args.model
            and args.model.endswith(".onnx")
            and args.verify
            and args.verify == "onnxruntime"
            and args.verify_all_ops
        ):
            import onnx

            model = onnx.load(args.model)
            # Get names of all intermediate tensors and modify model such that each of
            # them will be an output of the model. If using onnxruntime for
            # verification, we can then verify every operation output.
            output_names = [o.name for o in model.graph.output]
            output_names = list(OrderedDict.fromkeys(output_names))
            if args.verify and args.verify == "onnxruntime" and args.verify_all_ops:
                print("Extending the onnx model to check every node output ...\n")
                output_names = sum(
                    [[n for n in node.output if n != ""] for node in model.graph.node],
                    [],
                )
                output_names = list(OrderedDict.fromkeys(output_names))
                model = extend_model_output(model, output_names)

                # Save the modified onnx file of the model if required.
                if args.save_onnx:
                    print("Saving modified onnx model to ", args.save_onnx, "\n")
                    onnx.save(model, args.save_onnx)

        self.temp_dir = tempfile.TemporaryDirectory()
        print("Temporary directory has been created at {}\n".format(self.temp_dir))
        print("Compiling the model ...")
        start = time.perf_counter()
        self.model_dir = self.temp_dir.name
        output_path = os.path.join(self.model_dir, self.default_model_name)
        compiler_log_file = ""
        # When use onnxmlir package, use different wrapper class no matter the
        # model is compiled or not.
        if args.use_onnxmlir:
            import ast

            args_dict = {}
            # Parse the additional options to onnxmlir
            if args.onnxmlir_args:
                for pair in args.onnxmlir_args.split():
                    key, value_str = pair.split("=", 1)
                    try:
                        args_dict[key] = ast.literal_eval(value_str)
                    except (ValueError, SyntaxError):
                        args_dict[key] = value_str

            if args.load_model:
                model = shared_lib_path = (
                    args.load_model + f"/{self.default_model_name}.so"
                )
            else:
                # Inherit compiler option from RunONNXModel.py
                model = args.model
                args_dict["compile_options"] = args.compile_args + " -o " + output_path
            session = self.session_wrapper(model, **args_dict)
            self.session = session
            # The compile log is needed to save the model.
            # ToFix: the compilation message returned from container run
            # is not passed back. Put a dummy message for now
            msg = "Compiled with onnxmlir package"

        # If a shared library is given, use it without compiling the ONNX model.
        # Otherwise, compile the ONNX model.
        elif args.load_model:
            self.model_dir = args.load_model
            compiler_option_file = os.path.join(self.model_dir, "compiler_option.txt")
            # Verify that we have the same options:
            #  if we have saved the options in the "compiler_option.txt" file, and
            #  if we have provided compiler options
            if os.path.exists(compiler_option_file):
                with open(compiler_option_file, "r") as f:
                    options_from_file = f.read()
                    if args.compile_args:
                        try:
                            saved_dict = json.loads(options_from_file)
                            saved_compile_option = saved_dict.get("compile_option", "")
                            if saved_compile_option != args.compile_args:
                                print(
                                    "Try to load model from",
                                    args.load_model,
                                    " using different options than when saved, abort",
                                )
                                print(
                                    '  Saved compile option: "'
                                    + saved_compile_option
                                    + '"'
                                )
                                print(
                                    '  Current compile option: "'
                                    + args.compile_args
                                    + '"'
                                )
                                exit(1)
                        except json.JSONDecodeError as e:
                            print(
                                "Error: Failed to parse compiler options file as JSON:",
                                str(e),
                            )
                            print("  File content:", options_from_file)
                            exit(1)
                    else:
                        print('  Cached model options: "' + options_from_file + '"')
        else:
            # Compile the ONNX model.
            # Prepare input and output paths.

            if args.model.endswith(".onnx"):
                if args.verify and args.verify == "onnxruntime" and args.verify_all_ops:
                    input_model_path = os.path.join(
                        self.model_dir, f"{self.default_model_name}.onnx"
                    )
                    import onnx

                    onnx.save(model, input_model_path)
                else:
                    input_model_path = args.model
            elif args.model.endswith(".mlir") or args.model.endswith(".onnxtext"):
                input_model_path = args.model
                if args.model.endswith(".mlir") and not args.compile_only:
                    check_mlir_has_entry_point(args.model)
            else:
                print(
                    "Invalid input model path. Must end with .onnx or .mlir or .onnxtext"
                )
                exit(1)

            # Import the compiler session.
            try:
                from PyOMCompile import OMCompile
            except ImportError:
                raise RuntimeError("Set PyOMCompile in your python env.")
            # Prepare compiler arguments.
            if args.write_compile_log:
                compiler_log_file = (
                    args.write_compile_log
                    if args.write_compile_log.startswith("/")
                    else os.path.join(os.getcwd(), args.write_compile_log)
                )
                print("  Compilation log is dumped into {}".format(compiler_log_file))
            # Invoke the compiler.
            start = time.perf_counter()
            try:
                compilerSession = OMCompile()
                compiler = compilerSession.compile(
                    input_model_path,
                    args.compile_args + " -o " + output_path,
                    log_file_name=compiler_log_file,
                )
            except RuntimeError as e:
                raise RuntimeError(f"Compilation failed: {e}") from None

        end = time.perf_counter()
        print("  took ", end - start, " seconds.\n")

        # Save the following information:
        # - .so file,
        # - .constants.bin file, and
        # - compilation.log containing the compilation output.
        if args.save_model:
            if not os.path.exists(args.save_model):
                os.makedirs(args.save_model)
            if not os.path.isdir(args.save_model):
                print("Path to --save-model is not a folder")
                exit(0)
            # .so file.
            shared_lib_path = self.model_dir + f"/{self.default_model_name}.so"
            print(shared_lib_path, args.save_model)
            if os.path.exists(shared_lib_path):
                print("Saving the shared library to", args.save_model)
                shutil.copy2(shared_lib_path, args.save_model)
            else:
                print("file to save does not exist")
                exit(-1)
            # .constants.bin file.
            constants_file_path = os.path.join(
                self.model_dir, f"{self.default_model_name}.constants.bin"
            )
            if os.path.exists(constants_file_path):
                print("Saving the constants file to", args.save_model)
                shutil.copy2(constants_file_path, args.save_model)
            # Saving the compiler log file, if any.
            if compiler_log_file and os.path.exists(compiler_log_file):
                print("Saving the log file file to", args.save_model)
                shutil.copy2(compiler_log_file, args.save_model)
            # Saving compiler options.
            compiler_option_file_path = os.path.join(
                args.save_model, "compiler_option.txt"
            )
            expected_string = cache_string(args.model, args.compile_args)
            with open(compiler_option_file_path, "w") as ff:
                print("Saving the compilation options to", args.save_model)
                ff.write(expected_string)

        # Exit if only compiling the model.
        if args.compile_only:
            exit(0)

        if not args.use_onnxmlir:
            # Use the generated shared library to create an execution session.
            start = time.perf_counter()
            shared_lib_path = self.model_dir + f"/{self.default_model_name}.so"
            if not os.path.exists(shared_lib_path):
                print(f"Input model {shared_lib_path} does not exist")
                exit(0)
            print("Loading the compiled model ...")
            try:
                if args.load_model:
                    session = self.session_wrapper(shared_lib_path, tag="None")
                else:
                    session = self.session_wrapper(shared_lib_path)
            except RuntimeError as e:
                print(f"error: {e}", file=sys.stderr)
                sys.exit(1)
            end = time.perf_counter()
            print("  took ", end - start, " seconds.\n")
            self.session = session

        # Additional model info.
        self.inputs = []
        input_signature = self.session.input_signature()
        output_signature = self.session.output_signature()
        self.input_names = get_names_in_signature(input_signature)
        self.output_names = get_names_in_signature(output_signature)
        if args.print_signatures:
            print("Model's input signature: ", input_signature.strip())
            print("Model's output signature: ", output_signature.strip())
        if args.print_compilation_info:
            print(
                "Compilation info stored in the compiled model: ",
                self.session.compilation_info().strip(),
            )

        # Let onnx-mlir know where to find the constants file.
        os.environ["OM_CONSTANT_PATH"] = self.model_dir

    """
    process_inputs: define the model inputs for the model and store them in self.inputs.
    Print input if requested.
    """

    def process_inputs(self, input_feed=None):
        # Define inputs.
        self.inputs = []
        if input_feed:
            # Get input from input_feed.
            if isinstance(input_feed, dict):
                for name in self.input_names:
                    if name in input_feed:
                        self.inputs.append(input_feed[name])
                    else:
                        print("input name given: ", input_feed.keys())
                        print("input name expected by model: ", self.input_names)
                        print("do not match")
                        exit(1)
                # Since Python guarantees the order of values in a dictionary,
                # the name check could be ignored as follows:
                # inputs = list(input_feed.values())
            else:
                self.inputs = input_feed
        elif args.load_ref:
            # Get input from reference file.
            self.inputs = read_input_from_refs(
                len(self.input_names),
                args.load_ref,
                is_load_ref=True,
                use_npy=args.use_npy,
            )
        elif args.load_ref_from_numpy:
            # Get input from numpy.
            self.inputs = read_input_from_refs(
                len(self.input_names),
                args.load_ref_from_numpy,
                is_load_ref=False,
                use_npy=args.use_npy,
            )
        elif args.inputs_from_arrays:
            # Get input from array.
            self.inputs = args.inputs_from_arrays
        else:
            try:
                self.inputs = self.session.fill_input_debug(
                    shape_info=args.shape_info or "",
                    value_info=args.input_value or "",
                    default_lower_bound=args.lower_bound or "",
                    default_upper_bound=args.upper_bound or "",
                    seed=int(float(args.seed)),
                    verbose=True,
                )
            except RuntimeError as e:
                print(f"error: {e}", file=sys.stderr)
                sys.exit(1)

        # Print the input if required.
        if args.print_input:
            for i, inp in enumerate(self.inputs):
                print(
                    "The {} input {}:[{}x{}] is: \n {} \n".format(
                        ordinal(i + 1),
                        self.input_names[i],
                        "x".join([str(i) for i in inp.shape]),
                        inp.dtype,
                        inp,
                    )
                )

    """
    Perform one inference without any timing.
    """

    def run_inference(self):
        return self.session.run(self.inputs)

    def print_instrumentation(self):
        self.session.print_instrumentation()

    """
    When requested outputs are printed, verified, and/or saved.
    """

    def process_outputs(self, outs):
        # Print the output if required.
        if args.print_output:
            for i, out in enumerate(outs):
                print(
                    "The {} output {}:[{}x{}] is: \n {} \n".format(
                        ordinal(i + 1),
                        self.output_names[i],
                        "x".join([str(i) for i in out.shape]),
                        out.dtype,
                        out,
                    )
                )

        # Store the input and output if required.
        if args.save_ref:
            load_ref = args.save_ref
            if not os.path.exists(load_ref):
                os.mkdir(load_ref)

            if args.use_npy:
                # Save as .npy files.
                for i in range(len(self.inputs)):
                    tensor_path = os.path.join(load_ref, "input_{}.npy".format(i))
                    np.save(tensor_path, self.inputs[i])
                for i in range(len(outs)):
                    tensor_path = os.path.join(load_ref, "output_{}.npy".format(i))
                    np.save(tensor_path, outs[i])
            else:
                # Save as .pb files.
                from onnx import numpy_helper

                for i in range(len(self.inputs)):
                    tensor = numpy_helper.from_array(self.inputs[i])
                    tensor_path = os.path.join(load_ref, "input_{}.pb".format(i))
                    with open(tensor_path, "wb") as f:
                        f.write(tensor.SerializeToString())
                for i in range(len(outs)):
                    tensor = numpy_helper.from_array(outs[i])
                    tensor_path = os.path.join(load_ref, "output_{}.pb".format(i))
                    with open(tensor_path, "wb") as f:
                        f.write(tensor.SerializeToString())

        # Verify the output if required. Return False if any verification
        # failed, True otherwise (including when there is nothing to verify).
        verified = True
        if args.verify:
            ref_outs = []
            if args.verify.lower() == "onnxruntime":
                input_model_path = args.model
                # Reference backend by using onnxruntime.
                import onnxruntime

                input_feed = dict(zip(self.input_names, self.inputs))
                print("Running inference using onnxruntime ...")
                start = time.perf_counter()
                ref_session = onnxruntime.InferenceSession(input_model_path)
                ref_outs = ref_session.run(self.output_names, input_feed)
                end = time.perf_counter()
                print("  took ", end - start, " seconds.\n")
            elif args.verify.lower() == "ref":
                # Reference output available in protobuf.
                if args.load_ref:
                    ref_outs = read_output_from_refs(
                        len(self.output_names),
                        args.load_ref,
                        is_load_ref=True,
                        use_npy=args.use_npy,
                    )
                elif args.load_ref_from_numpy:
                    ref_outs = read_output_from_refs(
                        len(self.output_names),
                        args.load_ref_from_numpy,
                        is_load_ref=False,
                        use_npy=args.use_npy,
                    )
            else:
                print("Invalid verify option")
                exit(1)

            # Verify using softmax first. Keep verifying the remaining outputs
            # even if an earlier one is erroneous, so that every output's
            # status is known instead of stopping on the first failure.
            if args.verify_with_softmax is not None:
                axis = int(args.verify_with_softmax)
                softmax_status = []
                for i, name in enumerate(self.output_names):
                    print(
                        "Verifying using softmax along with "
                        "axis {}".format(args.verify_with_softmax),
                        "for output {}:{}".format(name, list(outs[i].shape)),
                        "using atol={}, rtol={} ...".format(args.atol, args.rtol),
                    )
                    softmax_outs = softmax(outs[i], axis)
                    softmax_ref_outs = softmax(ref_outs[i], axis)
                    is_correct = verify_outs(
                        softmax_outs, softmax_ref_outs, args.atol, args.rtol
                    )
                    softmax_status.append((name, is_correct))

                # Only print the summary (and stay silent otherwise) when at
                # least one output is erroneous.
                if not all(is_correct for _, is_correct in softmax_status):
                    print(
                        "Summary of softmax verification for {} output(s):".format(
                            len(softmax_status)
                        )
                    )
                    for name, is_correct in softmax_status:
                        status = "correct" if is_correct else "ERRONEOUS"
                        print("  {}: {}".format(name, status))
                    print()
                    verified = False

            # Verify using cosine similarity. Keep verifying the remaining outputs
            # even if an earlier one is erroneous, so that every output's
            # status is known instead of stopping on the first failure.
            if args.verify_with_cosine_similarity:
                threshold = float(args.cosine_threshold)
                cosine_status = []
                for i, name in enumerate(self.output_names):
                    print(
                        "Verifying using cosine similarity "
                        "for output {}:{}".format(name, list(outs[i].shape)),
                        "using threshold={} ...".format(args.cosine_threshold),
                    )
                    similarity = cosine_similarity(outs[i], ref_outs[i])
                    is_correct = similarity >= threshold
                    print(
                        "  cosine similarity: {:.6f}".format(similarity),
                        "(threshold: {:.6f})".format(threshold),
                    )
                    if is_correct:
                        print("  correct.\n")
                    else:
                        print(
                            "  FAILED: similarity {:.6f} < threshold {:.6f}\n".format(
                                similarity, threshold
                            )
                        )
                    cosine_status.append((name, is_correct, similarity))

                # Only print the summary (and stay silent otherwise) when at
                # least one output is erroneous.
                if not all(is_correct for _, is_correct, _ in cosine_status):
                    print(
                        "Summary of cosine similarity verification for {} output(s):".format(
                            len(cosine_status)
                        )
                    )
                    for name, is_correct, similarity in cosine_status:
                        status = "correct" if is_correct else "ERRONEOUS"
                        print(
                            "  {}: {} (similarity: {:.6f})".format(
                                name, status, similarity
                            )
                        )
                    print()
                    verified = False

            # For each output tensor, compare every value. Keep verifying the
            # remaining outputs even if an earlier one is erroneous, so that
            # every output's status is known instead of aborting on the first
            # failure.
            if args.verify_every_value:
                output_status = []
                for i, name in enumerate(self.output_names):
                    print(
                        "Verifying value of {}:{}".format(name, list(outs[i].shape)),
                        "using atol={}, rtol={} ...".format(args.atol, args.rtol),
                    )
                    is_correct = verify_outs(outs[i], ref_outs[i], args.atol, args.rtol)
                    output_status.append((name, is_correct))

                # Only print the summary (and stay silent otherwise) when at
                # least one output is erroneous.
                if not all(is_correct for _, is_correct in output_status):
                    print(
                        "Summary of value verification for {} output(s):".format(
                            len(output_status)
                        )
                    )
                    for name, is_correct in output_status:
                        status = "correct" if is_correct else "ERRONEOUS"
                        print("  {}: {}".format(name, status))
                    print()
                    verified = False
        return verified

    """
    Perform a short analysis of time spent in the model.
    """

    def process_perf_results(self, perf_results):
        # Print statistics info, e.g., min/max/stddev inference time.
        if args.n_iteration > 1:
            print(
                "  Statistics 1 (excluding warmup),"
                " min, {:.6e}, max, {:.6e}, mean, {:.6e}, stdev, {:.6e}".format(
                    np.min(perf_results),
                    np.max(perf_results),
                    np.mean(perf_results),
                    np.std(perf_results, dtype=np.float64),
                )
            )
            t_perf_results = data_without_top_bottom_quartile(perf_results, 25)
            print(
                "  Statistics 2 (no warmup/quart.),"
                " min, {:.6e}, max, {:.6e}, mean, {:.6e}, stdev, {:.6e}".format(
                    np.min(t_perf_results),
                    np.max(t_perf_results),
                    np.mean(t_perf_results),
                    np.std(t_perf_results, dtype=np.float64),
                )
            )

    """
    From onnxruntime API:

    run_performance_test(output_names, input_feed)
    Compute the predictions.

    PARAMETERS:
    output_names – name of the outputs (optional)
    input_feed – dictionary { input_name: input_value }
    RETURNS:
    list of results, every result is either a numpy array, a sparse tensor, or
    a list or a dictionary.
    
    For onnxmlir, the run_options is ignored. If 'input_feed' is None, the
    input could be randomly generated or read from file, as args specified.
    In future, add '--shape-info' here. Better than in InferenceSession to
    allow different shape from run to run. 
    """

    def run_performance_test(self, output_name=None, input_feed=None, **kwargs):
        # Process inputs, saved in self.inputs.
        self.process_inputs(input_feed)
        # Running inference.
        print("Running inference ...")
        if args.write_runtime_log:
            log_file = (
                args.write_runtime_log
                if args.write_runtime_log.startswith("/")
                else os.path.join(os.getcwd(), args.write_runtime_log)
            )
            print("  Runtime log is dumped into {}".format(log_file))
            # The runtime instrumentation opens this file in append mode, so
            # remove any stale log from a previous run to avoid mixing it in.
            try:
                os.remove(log_file)
            except FileNotFoundError:
                pass
            os.environ["ONNX_MLIR_INSTRUMENT_FILE"] = log_file

        for i in range(args.warmup):
            start = time.perf_counter()
            try:
                outs = self.run_inference()  # Using inputs from self.inputs.
            except RuntimeError as e:
                print(f"error: {e}", file=sys.stderr)
                sys.exit(1)
            end = time.perf_counter()
            print("  {} warmup: {} seconds".format(ordinal(i + 1), end - start))
            self.print_instrumentation()

        perf_results = []
        failed_iterations = []  # 1-based indices of iterations that failed.
        for i in range(args.n_iteration):
            start = time.perf_counter()
            try:
                outs = self.run_inference()  # Using inputs from self.inputs.
            except RuntimeError as e:
                print(f"error: {e}", file=sys.stderr)
                sys.exit(1)
            end = time.perf_counter()
            elapsed = end - start
            perf_results += [elapsed]
            print("  {} iteration, {}, seconds".format(ordinal(i + 1), elapsed))
            self.print_instrumentation()
            # With --verify, check every iteration, not only the last one, to
            # catch nondeterministic results (e.g. races in parallel code).
            # Verification is outside the timed section; perf runs typically
            # don't verify anyway.
            # On failure, keep going so that the summary below can tell how
            # many iterations were correct.
            if args.verify and not self.process_outputs(outs):
                failed_iterations.append(i + 1)

        # Print performance results and verify output.
        self.process_perf_results(perf_results)
        if not args.verify:
            self.process_outputs(outs)
        if args.report is not None:
            run_make_report(
                args.report, log_file, args.warmup, float(np.median(perf_results))
            )
        if args.verify and args.n_iteration > 1:
            # Last line of output, easy to find past noisy runtime output.
            n_ok = args.n_iteration - len(failed_iterations)
            print(
                "Verification summary: {} of {} iterations correct{}.".format(
                    n_ok,
                    args.n_iteration,
                    (
                        ", failed iteration(s): "
                        + ", ".join(str(i) for i in failed_iterations)
                        if failed_iterations
                        else ""
                    ),
                ),
                flush=True,
            )
        if failed_iterations:
            sys.exit(1)
        if output_name:
            res = {output_name[i]: outs[i] for i in range(len(outs))}
            return res
        else:
            return outs


def load_user_config(config_file):
    config_path = os.path.expanduser(config_file)
    if os.path.exists(config_path):
        with open(config_path) as f:
            try:
                import yaml

                config = yaml.safe_load(f)
            except ImportError:
                config = {}
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#"):  # empty or comment
                        key, value = line.split(":", 1)
                        config[key.strip()] = value.strip()
        return config
    else:
        print(f"Configure file, {config_path}, does not exists")
        exit(-1)


def handle_args():
    global args
    args = parser.parse_args()
    if not (args.model or args.load_model or args.cache_model):
        print(
            "error: no input model, use argument --model and/or --load-model and/or --cache-model."
        )
        print(parser.format_usage())
        exit(1)

    if args.config_file:
        user_config = load_user_config(args.config_file)
        parser.set_defaults(**user_config)
        args = parser.parse_args()

    verify_arg()

    # The report is made from the runtime log, so make sure there is one.
    if args.report is not None and not args.write_runtime_log:
        args.write_runtime_log = "runtime.log"

    # print(args)


################################################################################
# Standalone driver


def main():
    # In main mode, parse the args here.
    handle_args()

    session_wrapper = import_driver()
    # Create inference session and perform a performance run test, which load,
    # compute, and possibly verify data.
    try:
        session = InferenceSession(session_wrapper=session_wrapper)
    except RuntimeError as e:
        print(f"error: {e}")
        sys.exit(1)
    return session.run_performance_test()


if __name__ == "__main__":
    main()
