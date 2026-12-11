/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===------------------------ CompilerOptions.cpp -------------------------===//
//
// Copyright 2022-2026 The IBM Research Authors.
//
// =============================================================================
//
// Functions for adding options.
//
//===----------------------------------------------------------------------===//

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Debug.h"
#include "llvm/TargetParser/AArch64TargetParser.h"
#include "llvm/TargetParser/Host.h"
#include "llvm/TargetParser/X86TargetParser.h"

#include <filesystem>
#include <iterator>
#include <sstream>

#include "ExternalUtil.hpp"
#include "onnx-mlir/Compiler/OMCompilerRuntimeTypes.h"
#include "onnx-mlir/Compiler/OMCompilerTypes.h"
#include "src/Compiler/CompilerOptions.hpp"
#include "src/Compiler/JsonConfigObject.hpp"

#define DEBUG_TYPE "compiler_options"

// Default env var where to find default options, when defined.
const std::string OnnxMlirEnvOptionName = "ONNX_MLIR_FLAGS";

namespace onnx_mlir {

// Use external storage for the options so that they are globally accessible
std::string inputFilename;                             // common for both
std::string outputBaseName;                            // common for both
std::vector<accel::Accelerator::Kind> maccel;          // common for both
OptLevel OptimizationLevel;                            // common for both
std::string mtriple;                                   // common for both
std::string mcpu;                                      // common for both
float nnpaEpsilon;                                     // common for both
std::string march;                                     // common for both
InstrumentStages instrumentStage;                      // common for both
bool onnxConstPropRoundFPToInt;                        // common for both
int onnxConstPropExpansionBound;                       // common for both
std::vector<std::string> onnxConstPropDisablePatterns; // common for both
bool enableONNXHybridPass;                             // common for both
std::vector<std::string> functionsToDecompose;         // common for both
std::string opsForCall;                                // common for both
bool disableKrnlOpFusion;                              // common for both
bool disableQuantZeroPoint;                            // common for both
bool enableKrnlBufferReuse;                            // common for both
bool enableSafeCodeGen;                                // common for both
bool disableMemRefPrefetch;                            // common for both
uint64_t compilationNumThreads;                        // common for both
std::vector<std::string> decomposeOpsInONNX;           // common for both
std::string shapeInformationUB;                        // common for both
std::string shapeInformationLB;                        // common for both
std::string linalgOps;                                 // common for both
EmissionTargetType emissionTarget;                     // onnx-mlir only
bool invokeOnnxVersionConverter;                       // onnx-mlir only
bool preserveLocations;                                // onnx-mlir only
bool printIR;                                          // onnx-mlir only
int printONNXBasicIR;                                  // onnx-mlir only
bool doNotEmitFullMLIRCode;                            // onnx-mlir only
bool omitCompileInfo;                                  // onnx-mlir only
bool preserveBitcode;                                  // onnx-mlir only
bool preserveLLVMIR;                                   // onnx-mlir only
bool preserveMLIR;                                     // onnx-mlir only
bool useOnnxModelTypes;                                // onnx-mlir only
int repeatOnnxTransform;                               // onnx-mlir only
std::string shapeInformation;                          // onnx-mlir only
std::string dimParams;                                 // onnx-mlir only
ModelSize modelSize;                                   // onnx-mlir only
bool storeConstantsToFile;                             // onnx-mlir only
float constantsToFileTotalThreshold;                   // onnx-mlir only
float constantsToFileSingleThreshold;                  // onnx-mlir only
bool VerboseOutput;                                    // onnx-mlir only
std::vector<std::string> Xopt;                         // onnx-mlir only
std::vector<std::string> Xllc;                         // onnx-mlir only
std::string llvmMcpu;                                  // onnx-mlir only
std::string llvmMattr;                                 // onnx-mlir only
std::string mllvm;                                     // onnx-mlir only
std::string instrumentOps;                             // onnx-mlir only
unsigned instrumentControlBits;                        // onnx-mlir only
std::string parallelizeOps;                            // onnx-mlir only
std::string instrumentSignatures;                      // onnx-mlir only
std::string instrumentOnnxNode;                        // onnx-mlir only
std::string instrumentOnnxNodeReturn;                  // onnx-mlir only
std::string ONNXOpStats;                               // onnx-mlir only
int onnxOpTransformThreshold;                          // onnx-mlir only
bool onnxOpTransformReport;                            // onnx-mlir only
bool enableParallel;                                   // onnx-mlir only
bool disableCollapse;                                  // onnx-mlir only
bool disableOMPNowait;                                 // onnx-mlir only
int64_t collapseMinParTripCountFloor;                  // common for both
int64_t collapseMinAmortWork;                          // common for both
int64_t collapseMaxForkCount;                          // common for both
int64_t parallelForkCost;                              // common for both
int64_t parallelForkCostStatic = -1;                   // common for both
bool disableGemmSmallN;                                // common for both
int64_t parallelExpectedThreads = -1;                  // onnx-mlir only;
                                                       // set by --parallel=<N>
bool disableSimdOption;                                // onnx-mlir only
bool enableFastMathOption;                             // onnx-mlir only
bool disableRecomposeOption;                           // onnx-mlir only
bool enableAttentionOpConstruct;                       // common for both
KVCacheType kvCache;                                   // common for both
bool disableSplitMatMulBySlice;                        // common for both
bool disableUnbindToSplit;                             // common for both
bool enableSimdDataLayout;                             // onnx-mlir only
bool verifyInputTensors;                               // onnx-mlir only
bool allowSorting;                                     // onnx-mlir only
std::vector<std::string> reportHeapBefore;             // onnx-mlir only
std::vector<std::string> reportHeapAfter;              // onnx-mlir only
std::string modelTag;                                  // onnx-mlir only
bool enableConvOptPass;                                // onnx-mlir only
bool disableConvToMatmul;                              // onnx-mlir only
bool disableFusedOp;                                   // common for both
bool disableEliminateWriteOnlyAlloc;                   // common for both
std::vector<std::string> replaceOpWithItsOperand;      // onnx-mlir only
bool disableConstantProp;                              // onnx-mlir only
bool disableCountIncludePad;                           // onnx-mlir only
std::vector<std::string> extraLibPaths;                // onnx-mlir only
std::vector<std::string> extraLibs;                    // onnx-mlir only
ProfileIRs profileIR;                                  // onnx-mlir only
ProfileIRs profileIRWithSig;                           // onnx-mlir only
OptReport optReport;                                   // onnx-mlir only
bool enableTiming;                                     // onnx-mlir only
bool enableBoundCheck;                                 // onnx-mlir only
bool useLinalgPath;                                    // onnx-mlir only
bool enableDebugInfo;                                  // onnx-mlir only
std::string configFile;                                // onnx-mlir only
std::string saveConfigFile;                            // onnx-mlir only
bool appendDecodingStrategy;                           // onnx-mlir only
bool split_input_file;                                 // onnx-mlir-opt only
bool verify_diagnostics;                               // onnx-mlir-opt only
bool verify_passes;                                    // onnx-mlir-opt only
bool allowUnregisteredDialects;                        // onnx-mlir-opt only

// Category for common options shared between onnx-mlir and onnx-mlir-opt.
llvm::cl::OptionCategory OnnxMlirCommonOptions("common options",
    "These are options shared between onnx-mlir and onnx-mlir-opt.");

// Category for options for onnx-mlir only.
llvm::cl::OptionCategory OnnxMlirOptions(
    "onnx-mlir options", "These are onnx-mlir frontend options.");

// Category for options for onnx-mlir-opt only.
llvm::cl::OptionCategory OnnxMlirOptOptions(
    "onnx-mlir-opt options", "These are onnx-mlir-opt frontend options.");

// Common options shared between onnx-mlir and onnx-mlir-opt
static llvm::cl::opt<std::string, true> inputFilenameOpt(llvm::cl::Positional,
    llvm::cl::desc("<input file>"),
    llvm::cl::value_desc("Default read from stdin"),
    llvm::cl::location(inputFilename), llvm::cl::init("-"),
    llvm::cl::cat(OnnxMlirCommonOptions));

static llvm::cl::opt<std::string, true> outputBaseNameOpt("o",
    llvm::cl::desc("For onnx-mlir, specify the base path for output file, "
                   "extension will be added.\nDefault is input filename "
                   "without the extension, or \"stdin\" if input is stdin.\n"
                   "For onnx-mlir-opt, specify the output filename. Default is "
                   "stdout."),
    llvm::cl::value_desc("path"), llvm::cl::location(outputBaseName),
    llvm::cl::init("-"), llvm::cl::cat(OnnxMlirCommonOptions),
    llvm::cl::ValueRequired);

static llvm::cl::list<accel::Accelerator::Kind,
    std::vector<accel::Accelerator::Kind>>
    maccelOpt("maccel",
        llvm::cl::desc("Specify an accelerator to generate code for."),
        llvm::cl::location(maccel),
        // clang-format off
        llvm::cl::values(
          APPLY_TO_ACCELERATORS(CREATE_ACCEL_CL_ENUM)
          clEnumValN(accel::Accelerator::Kind::NONE, "NONE", "No accelerator")
        ),
        // clang-format on
        llvm::cl::cat(OnnxMlirCommonOptions), llvm::cl::ValueRequired);

static llvm::cl::opt<OptLevel, true> OptimizationLevelOpt(
    llvm::cl::desc("Levels:"),
    llvm::cl::values(clEnumVal(O0, "Optimization level 0 (default)."),
        clEnumVal(O1, "Optimization level 1."),
        clEnumVal(O2, "Optimization level 2."),
        clEnumVal(O3, "Optimization level 3, SIMD is enabled.")),
    llvm::cl::location(OptimizationLevel), llvm::cl::init(O0),
    llvm::cl::cat(OnnxMlirCommonOptions));

static llvm::cl::opt<std::string, true> mtripleOpt("mtriple",
    llvm::cl::desc("Override target triple for module."),
    llvm::cl::value_desc("LLVM target triple"), llvm::cl::location(mtriple),
    llvm::cl::init(kDefaultTriple), llvm::cl::cat(OnnxMlirCommonOptions),
    llvm::cl::ValueRequired);

static llvm::cl::opt<std::string, true> mcpuOpt("mcpu",
    llvm::cl::desc("Target cpu."),
    llvm::cl::value_desc("Target a specific CPU type"),
    llvm::cl::location(mcpu), llvm::cl::cat(OnnxMlirCommonOptions),
    llvm::cl::ValueRequired);

static llvm::cl::opt<float, true> nnpaEpsilonOpt("nnpa-epsilon",
    // TODO: what text should go here.
    llvm::cl::desc("A value added to inputs during computations to prevent "
                   "undefined mathematical operations, \n"
                   "such as division by zero or logarithms of zero. Default "
                   "value set to 1e-5."),
    llvm::cl::value_desc("Float value"), llvm::cl::location(nnpaEpsilon),
    llvm::cl::cat(OnnxMlirCommonOptions), llvm::cl::init(1e-5));

static llvm::cl::opt<std::string, true> marchOpt("march",
    llvm::cl::desc("Target architecture to generate code for.\n"
                   "--march=native will use the host's archituecture"),
    llvm::cl::value_desc("Target a specific architecture type"),
    llvm::cl::location(march), llvm::cl::cat(OnnxMlirCommonOptions),
    llvm::cl::ValueRequired);

static llvm::cl::opt<InstrumentStages, true> instrumentStageOpt(
    "instrument-stage", llvm::cl::desc("Specify stage to be instrumented:"),
    llvm::cl::location(instrumentStage),
    llvm::cl::values(APPLY_TO_NO_ACCELERATORS(DEFAULT_INSTRUMENTSTAGE_CL_ENUM)
            APPLY_TO_ACCELERATORS(ACCEL_INSTRUMENTSTAGE_CL_ENUM)),
    llvm::cl::init(Onnx), llvm::cl::cat(OnnxMlirCommonOptions));

static llvm::cl::opt<bool, true> onnxConstPropRoundFPToIntOpt(
    "onnx-const-prop-round-fp-to-int",
    llvm::cl::desc("If true constant propagates onnx.Cast from a floating "
                   "point type to an integer type by rounding to nearest, "
                   "ties to even.\nIf false truncates towards zero."),
    llvm::cl::location(onnxConstPropRoundFPToInt), llvm::cl::init(false),
    llvm::cl::cat(OnnxMlirCommonOptions));

static llvm::cl::opt<int, true> onnxConstPropExpansionBoundOpt(
    "onnx-const-prop-expansion-bound",
    llvm::cl::desc(
        "ONNX dialect constant propagation maximum expansion factor\n"
        "Constants are not propagated if their bytes size exceed\n"
        "the aggregate operands' sizes by more than this factor\n"
        "Set to -1 to always propagate, which is the default."),
    llvm::cl::location(onnxConstPropExpansionBound), llvm::cl::init(-1),
    llvm::cl::cat(OnnxMlirCommonOptions));

static llvm::cl::list<std::string, std::vector<std::string>>
    onnxConstPropDisablePatternsOpt("onnx-const-prop-disable-pattern",
        llvm::cl::desc("Named constant propagation pattern to disable.\n"
                       "Repeat the flag to disable multiple patterns."),
        llvm::cl::value_desc("named constant propagation pattern to disable"),
        llvm::cl::location(onnxConstPropDisablePatterns),
        llvm::cl::cat(OnnxMlirCommonOptions));

static llvm::cl::opt<bool, true> enableONNXHybridPassOpt("onnx-hybrid-pass",
    llvm::cl::desc("Enable ONNX hybrid pass (default=true).\n"
                   "Set to 'false' if you want to disable ONNX hybrid pass."),
    llvm::cl::location(enableONNXHybridPass), llvm::cl::init(true),
    llvm::cl::cat(OnnxMlirCommonOptions));

static llvm::cl::list<std::string, std::vector<std::string>>
    functionsToDecomposeOpt("functions-to-decompose",
        llvm::cl::desc("Specify ONNX functions to decompose."),
        llvm::cl::location(functionsToDecompose),
        llvm::cl::cat(OnnxMlirCommonOptions));

static llvm::cl::opt<bool, true> disableKrnlOpFusionOpt(
    "disable-krnl-op-fusion",
    llvm::cl::desc("Disable op fusion in onnx-to-krnl pass (default=false).\n"
                   "Set to 'true' if you want to disable fusion."),
    llvm::cl::location(disableKrnlOpFusion), llvm::cl::init(false),
    llvm::cl::cat(OnnxMlirCommonOptions));

static llvm::cl::opt<bool, true> disable_quantization_zero_point(
    "disable-quantization-zero-point",
    llvm::cl::desc(
        "Disable the use of zero-point in quantization (default=false).\n"
        "Set to 'true' if you want to disable the use of zero-point\n"
        "in dyn/static quantization/dequantization."),
    llvm::cl::location(disableQuantZeroPoint), llvm::cl::init(false),
    llvm::cl::cat(OnnxMlirCommonOptions));

static llvm::cl::opt<bool, true> enableKrnlBufferReuseOpt(
    "enable-krnl-buffer-reuse",
    llvm::cl::desc("enable buffer reuse within an op in onnx-to-krnl pass "
                   "(default=false).\n"
                   "Set to 'true' if you want to enable buffer reuse."),
    llvm::cl::location(enableKrnlBufferReuse), llvm::cl::init(false),
    llvm::cl::cat(OnnxMlirCommonOptions));

static llvm::cl::opt<bool, true> enableSafeCodeGenOpt("enable-safe-code-gen",
    llvm::cl::desc("enable extra runtime check to be created in code gen. "
                   "Such check will have cost at runtime, and is not needed if"
                   "the model and the data are correct."
                   "Failure of check will trigger assertion error."
                   "(default=false).\n"
                   "Set to 'true' if you want to enable the check."),
    llvm::cl::location(enableSafeCodeGen), llvm::cl::init(false),
    llvm::cl::cat(OnnxMlirCommonOptions));

static llvm::cl::opt<std::string, true> shapeInformationUBOpt(
    "shapeInformationUB",
    llvm::cl::desc(
        "Specify the upper bound (inclusive) of dimension size for the inputs "
        "of the ONNX model. A popular use case is the maximum sequence length "
        "of encoder model.\n"
        "\"value\" is in the format of "
        "\"INPUT_ID1:D1xD2x...xDn,INPUT_ID2:D1xD2x...xDn, ...\","
        "where \"INPUT_ID1, INPUT_ID2, ...\" are input indices (They can be an "
        "integer starting from 0, a range e.g. 5-17, or -1 for all input "
        "indices), and \"D1, D2, ...\" are the UB (positive "
        "integers or -1 for unknown UB).\n"
        "Such information will be used by verifyInputTensor and optimizations"),
    llvm::cl::value_desc("value"), llvm::cl::location(shapeInformationUB),
    llvm::cl::cat(OnnxMlirCommonOptions));

static llvm::cl::opt<std::string, true> shapeInformationLBOpt(
    "shapeInformationLB",
    llvm::cl::desc(
        "Specify the lower bound (inclusive) of dimension size\n"
        "for the inputs of the ONNX model. A possible example is to used for\n"
        "batch size if the scheduler can guarantee the minimum batch size\n"
        "\"value\" is in the format of "
        "\"INPUT_ID1:D1xD2x...xDn,INPUT_ID2:D1xD2x...xDn, ...\",\n"
        "where \"INPUT_ID1, INPUT_ID2, ...\" are input indices (They can be an "
        "integer starting from 0, a range e.g. 5-17, or -1 for all input "
        "indices), and\n \"D1, D2, ...\" are the LB (positive "
        "integers or -1 for unknown LB).\n"
        "Such information will be used by verifyInputTensor and optimizations"),
    llvm::cl::value_desc("value"), llvm::cl::location(shapeInformationLB),
    llvm::cl::cat(OnnxMlirCommonOptions));

// TODO(alexe) re-enable prefetch.
static llvm::cl::opt<bool, true> disableMemRefPrefetchOpt(
    "disable-memref-prefetch",
    llvm::cl::desc("Disable generation of memref.prefetch (default=false).\n"
                   "Set to 'true' if you want to disable prefetch."),
    llvm::cl::location(disableMemRefPrefetch), llvm::cl::init(true),
    llvm::cl::cat(OnnxMlirCommonOptions));

static llvm::cl::list<std::string, std::vector<std::string>>
    decomposeOpsInONNXOpt("decompose-op-in-onnx",
        llvm::cl::desc("Specify ONNX operations to decompose.\n"
                       "Supported Ops - HardSwish"),
        llvm::cl::value_desc("ONNX operation to decompose"),
        llvm::cl::location(decomposeOpsInONNX),
        llvm::cl::cat(OnnxMlirCommonOptions), llvm::cl::CommaSeparated,
        llvm::cl::ZeroOrMore);

static llvm::cl::opt<bool, true> disableRecomposeOptionOpt("disable-recompose",
    llvm::cl::desc("Disable recomposition of ONNX operations."),
    llvm::cl::location(disableRecomposeOption), llvm::cl::init(false),
    llvm::cl::cat(OnnxMlirOptions));

static llvm::cl::opt<bool, true> enableAttentionOpConstructOpt(
    "enable-attention-op-construct",
    llvm::cl::desc("Enable rewriting a sequence of basic ONNX ops that "
                   "implement scaled dot product attention into a single "
                   "onnx.Attention op. Default is false."),
    llvm::cl::location(enableAttentionOpConstruct), llvm::cl::init(false),
    llvm::cl::cat(OnnxMlirCommonOptions));

static llvm::cl::opt<KVCacheType, true> kvCacheOpt("kv-cache",
    llvm::cl::desc(
        "Indicate the implementation of kv-cache in the model."
        "The option will be used to guide recomposing TensorScatter and "
        "Attention op, and check the pattern when Attention is lowered."
        "'fixed' forces the fixed-size-KV-cache lowering (K/V are the full "
        "padded cache, sized via nonpad_kv_seqlen) and 'growing' forces the "
        "original lowering (K/V grow via past_key/past_value concatenation). "
        "Default is \"\", meaning the choice is inferred from each op's "
        "operands (whether past_key/past_value/nonpad_kv_seqlen are given)."),
    llvm::cl::location(kvCache),
    llvm::cl::values(
        clEnumVal(Undefined, "No predefined kv-cache implementation"),
        clEnumVal(Fixed, "Fixed size cache passed into the inference"),
        clEnumVal(Grow, "Cache should grow with each step of the inference")),
    llvm::cl::init(Undefined), llvm::cl::cat(OnnxMlirCommonOptions));

static llvm::cl::opt<bool, true> disableSplitMatMulBySliceOpt(
    "disable-split-matmul-by-slice",
    llvm::cl::desc("Disable rewriting Slice(MatMul(X, W)) along the last axis, "
                   "where W is a constant, into MatMul(X, Slice(W)) so that "
                   "the slice is folded into the constant weights. Default is "
                   "false."),
    llvm::cl::location(disableSplitMatMulBySlice), llvm::cl::init(false),
    llvm::cl::cat(OnnxMlirCommonOptions));

static llvm::cl::opt<bool, true> disableUnbindToSplitOpt(
    "disable-unbind-to-split",
    llvm::cl::desc("Disable rewriting unit Slices that are each squeezed along "
                   "the sliced axis (the unbind idiom) into a Split, and "
                   "hoisting a Transpose common to all the squeezed Split "
                   "results above the Split. Default is false."),
    llvm::cl::location(disableUnbindToSplit), llvm::cl::init(false),
    llvm::cl::cat(OnnxMlirCommonOptions));

// Options for onnx-mlir only
static llvm::cl::opt<EmissionTargetType, true> emissionTargetOpt(
    llvm::cl::desc("Choose target to emit:"),
    llvm::cl::location(emissionTarget),
    llvm::cl::values(
        clEnumVal(EmitONNXBasic,
            "Ingest ONNX and emit the basic ONNX operations without "
            "inferred shapes."),
        clEnumVal(
            EmitONNXIR, "Ingest ONNX and emit corresponding ONNX dialect."),
        clEnumVal(EmitMLIR,
            "Lower the input to MLIR built-in transformation dialect."),
        clEnumVal(
            EmitLLVMIR, "Lower the input to LLVM IR (LLVM MLIR dialect)."),
        clEnumVal(EmitObj, "Compile the input into a object file."),
        clEnumVal(
            EmitLib, "Compile the input into a shared library (default)."),
        clEnumVal(EmitJNI, "Compile the input into a jar file.")),
    llvm::cl::init(EmitLib), llvm::cl::cat(OnnxMlirOptions));

static llvm::cl::opt<bool, true> invokeOnnxVersionConverterOpt(
    "invokeOnnxVersionConverter",
    llvm::cl::desc("Call onnx version converter to convert ONNX model to "
                   "current version."),
    llvm::cl::location(invokeOnnxVersionConverter), llvm::cl::init(false),
    llvm::cl::cat(OnnxMlirOptions));

static llvm::cl::opt<bool, true> preserveLocationsOpt("preserveLocations",
    llvm::cl::desc("Emit location data."),
    llvm::cl::location(preserveLocations), llvm::cl::init(false),
    llvm::cl::cat(OnnxMlirOptions));

static llvm::cl::opt<bool, true> printIROpt("printIR",
    llvm::cl::desc("Print the IR to stdout:."), llvm::cl::location(printIR),
    llvm::cl::init(false), llvm::cl::cat(OnnxMlirOptions));

static llvm::cl::opt<int, true> printIRONNXBasicIROpt("printONNXBasicIR",
    llvm::cl::desc(
        "Print ONNXBasicIR to stdout, where constants with more than a given "
        "number of elements are elided. ONNXBasicIR is imported from the input "
        "onnx model into MLIR language, and it keeps most of information in "
        "the input onnx model. This option is useful to examine the onnx model "
        "without interrupting the compilation."),
    llvm::cl::location(printONNXBasicIR), llvm::cl::init(-1),
    llvm::cl::cat(OnnxMlirOptions));

static llvm::cl::opt<bool, true> doNotEmitFullMLIRCodeOpt(
    "do-not-emit-full-mlir-code",
    llvm::cl::desc(
        "Do not emit the MLIR the constant values are embeded "
        "(<name>onnx.mlir). Emit only the MLIR without the constants "
        "(<name>.tmp). Need to be used with emitting MLIR options such as "
        "--EmitONNXIR and --EmitMLIR."),
    llvm::cl::location(doNotEmitFullMLIRCode), llvm::cl::init(false),
    llvm::cl::cat(OnnxMlirOptions));

static llvm::cl::opt<bool, true> omitCompileInfoOpt("omit-compile-info",
    llvm::cl::desc("Do not embed compilation information such as compiler "
                   "version, compile options, and ONNX operation statistics "
                   "into the generated shared library."),
    llvm::cl::location(omitCompileInfo), llvm::cl::init(false),
    llvm::cl::cat(OnnxMlirOptions));

static llvm::cl::opt<bool, true> preserveBitcodeOpt("preserveBitcode",
    llvm::cl::desc("Preserve the bitcode files (optimized and unoptimized)."),
    llvm::cl::location(preserveBitcode), llvm::cl::init(false),
    llvm::cl::cat(OnnxMlirOptions));

static llvm::cl::opt<bool, true> preserveLLVMIROpt("preserveLLVMIR",
    llvm::cl::desc("Preserve the LLVMIR files."),
    llvm::cl::location(preserveLLVMIR), llvm::cl::init(false),
    llvm::cl::cat(OnnxMlirOptions));

static llvm::cl::opt<bool, true> preserveMLIROpt("preserveMLIR",
    llvm::cl::desc("Preserve the MLIR files (input and llvm)."),
    llvm::cl::location(preserveMLIR), llvm::cl::init(false),
    llvm::cl::cat(OnnxMlirOptions));

static llvm::cl::opt<bool, true> useOnnxModelTypesOpt("useOnnxModelTypes",
    llvm::cl::desc("Use types and shapes from ONNX model."),
    llvm::cl::location(useOnnxModelTypes), llvm::cl::init(true),
    llvm::cl::cat(OnnxMlirOptions));

static llvm::cl::opt<int, true> repeatOnnxTransformOpt("repeatOnnxTransform",
    llvm::cl::desc("Invoke extra onnx transform pass(shape inference, constant "
                   "and etc.)."),
    llvm::cl::location(repeatOnnxTransform), llvm::cl::init(0),
    llvm::cl::cat(OnnxMlirOptions));

static llvm::cl::opt<std::string, true> shapeInformationOpt("shapeInformation",
    llvm::cl::desc(
        "Custom shapes for the inputs of the ONNX model, e.g. setting static "
        "shapes for dynamic inputs.\n"
        "\"value\" is in the format of "
        "\"INPUT_ID1:D1xD2x...xDn,INPUT_ID2:D1xD2x...xDn, ...\",\n"
        "where \"INPUT_ID1, INPUT_ID2, ...\" are input indices (They can be an "
        "integer starting from 0, a range e.g. 5-17, or -1 for all input "
        "indices), and\n \"D1, D2, ...\" are dimension sizes (positive "
        "integers or -1 for unknown dimensions)."),
    llvm::cl::value_desc("value"), llvm::cl::location(shapeInformation),
    llvm::cl::cat(OnnxMlirOptions));

static llvm::cl::opt<std::string, true> dimParamsOpt("dimParams",
    llvm::cl::desc(
        "Custom onnx.dim_params attributes for the inputs of the ONNX model "
        "for specifying relationship among dynamic dimensions of the inputs.\n"
        "\"value\" is in the format of "
        "\"INPUT_ID1:D1=S1,D2=S2,...,Dn=Sn|INPUT_ID2:D1=T1,D2=T2,...Dn=Tn|"
        "...\" where \"INPUT_ID1, INPUT_ID2, ...\" are input indices "
        "(starting from 0 or being -1 for all input indices), and\n"
        "\"S1, S2, ...\" and \"T2, T2, ...\" are symbols to specify that same "
        "symbols have the same value. "
        "All dimensions of onnx.dim_params for a specified input index in "
        "the original onnx model are cleared and replaced by this option. "
        "onnx.dim_params for other input indices in the original onnx model "
        "are not cleared"),
    llvm::cl::value_desc("value"), llvm::cl::location(dimParams),
    llvm::cl::cat(OnnxMlirOptions));

// Default value is defined by the OnnxMlirEnvOptionName constant string
// variable, but the default setting mechanism here cannot be used here as we
// need to evaluate this value prior to the compiler options being set. Proper
// handling of the value of this compiler option is set by the calling the
// parseCustomEnvFlagsCommandLineOption(...) function.
static llvm::cl::opt<std::string, true> customEnvFlagsOpt("customEnvFlags",
    llvm::cl::desc("Override default option env var OnnxMlirEnvOptionName: "
                   "ONNX_MLIR_FLAGS."),
    llvm::cl::value_desc("option env var"), llvm::cl::location(customEnvFlags),
    llvm::cl::cat(OnnxMlirOptions));

static llvm::cl::opt<ModelSize, true> modelSizeOpt("modelSize",
    llvm::cl::desc("Model to generate code:"),
    llvm::cl::value_desc("Only support small or large"),
    llvm::cl::location(modelSize),
    llvm::cl::values(
        clEnumVal(small, "Generate code for the small model. "
                         "No special treatment at this moment. This is the "
                         "default code model."),
        clEnumVal(large,
            "Generate code for the large model. "
            "Global constants are put into large read-only data section.")),
    llvm::cl::init(small), llvm::cl::cat(OnnxMlirOptions),
    llvm::cl::ValueRequired);

static llvm::cl::opt<bool, true> storeConstantsToFileOpt(
    "store-constants-to-file",
    llvm::cl::desc(
        "Constants will be stored on a binary file instead of be embedded "
        "into the model.so when compiling a big model.\nThe binary file is in "
        "the same folder as the model.so and has the same name as the model "
        "with the extension of .constants.bin.\nFor inference, "
        "model.constants.bin must be at the same folder as the inference "
        "program.\nIf model.constants.bin is at another folder, use the "
        "environment variable OM_CONSTANT_PATH to set the constant folder.\n"
        "When using this option, two other options "
        "constants-to-file-single-threshold and "
        "constants-to-file-total-threshold can be used to fine-tune the amount "
        "of constants stored on the file.\n"
        "Default is True."),
    llvm::cl::location(storeConstantsToFile), llvm::cl::init(true),
    llvm::cl::cat(OnnxMlirOptions));

static llvm::cl::opt<float, true> constantsToFileTotalThresholdOpt(
    "constants-to-file-total-threshold",
    llvm::cl::desc(
        "Put global constants to a file if the total size in "
        "bytes of constants is greater than this threshold.\n"
        "store-constants-to-file must be enabled for this to be effective.\n"
        "Only count constants whose size is greater than "
        "constants-to-file-single-threshold. Value is in GB. Default is "
        "1.5GB."),
    llvm::cl::location(constantsToFileTotalThreshold), llvm::cl::init(1.5),
    llvm::cl::cat(OnnxMlirOptions));

static llvm::cl::opt<float, true> constantsToFileSingleThresholdOpt(
    "constants-to-file-single-threshold",
    llvm::cl::desc(
        "Put global constants to a file if a single constant's size in "
        "bytes is greater than this threshold.\n"
        "store-constants-to-file must be enabled for this to be effective.\n"
        "Total sizes in bytes of satisfied constants must be greater than "
        "constants-to-file-total-threshold. Value is in KB. Default is 1KB."),
    llvm::cl::location(constantsToFileSingleThreshold), llvm::cl::init(1.0),
    llvm::cl::cat(OnnxMlirOptions));

static llvm::cl::opt<bool, true> VerboseOutputOpt("v",
    llvm::cl::desc("Use verbose output."), llvm::cl::location(VerboseOutput),
    llvm::cl::init(false), llvm::cl::cat(OnnxMlirOptions));

static llvm::cl::list<std::string, std::vector<std::string>> XoptOpt("Xopt",
    llvm::cl::desc(
        "Arguments to forward to LLVM's 'opt' option processing "
        "multiple arguments to 'opt' need to be pass with separate 'Xopt'.\n"
        "For example, '-Xopt opt1 -Xopt opt2 ...'"),
    llvm::cl::value_desc("A valid LLVM's 'opt' option"),
    llvm::cl::location(Xopt), llvm::cl::cat(OnnxMlirOptions), llvm::cl::Hidden,
    llvm::cl::ValueRequired, llvm::cl::ZeroOrMore, llvm::cl::CommaSeparated);

static llvm::cl::list<std::string, std::vector<std::string>> XllcOpt("Xllc",
    llvm::cl::desc(
        "Arguments to forward to LLVM's 'llc' option processing "
        "multiple arguments to 'llc' need to be pass with separate 'Xllc'.\n"
        "For example, '-Xllc opt1 -Xllc opt2 ...'"),
    llvm::cl::value_desc("A valid LLVM's 'llc' option"),
    llvm::cl::location(Xllc), llvm::cl::cat(OnnxMlirOptions), llvm::cl::Hidden,
    llvm::cl::ValueRequired, llvm::cl::ZeroOrMore, llvm::cl::CommaSeparated);

static llvm::cl::opt<std::string, true> llvmMcpuOpt("llvm-mcpu",
    llvm::cl::desc(
        "CPU given to LLVM's 'opt' and 'llc' (e.g. arch15, apple-m1, znver3).\n"
        "Overrides the CPU derived from --march/--mcpu, including the cap of\n"
        "IBM Z levels to arch14. Only LLVM code generation changes: the\n"
        "onnx-mlir decisions (vector and cost models, NNPA level) still\n"
        "follow --march."),
    llvm::cl::value_desc("A CPU known to LLVM"), llvm::cl::location(llvmMcpu),
    llvm::cl::cat(OnnxMlirOptions), llvm::cl::ValueRequired);

static llvm::cl::opt<std::string, true> llvmMattrOpt("llvm-mattr",
    llvm::cl::desc(
        "Target features given to LLVM's 'opt' and 'llc' (e.g. -neon or\n"
        "+avx512f,-avx512bw), as for their --mattr option. Only LLVM code\n"
        "generation changes: onnx-mlir still vectorizes for --march, so\n"
        "removing a vector feature makes LLVM scalarize that code."),
    llvm::cl::value_desc("A comma-separated list of +/- LLVM features"),
    llvm::cl::location(llvmMattr), llvm::cl::cat(OnnxMlirOptions),
    llvm::cl::ValueRequired);

static llvm::cl::opt<std::string, true> mllvmOpt("mllvm",
    llvm::cl::desc(
        "Arguments to forward to LLVM's 'opt' and 'llc' option processing."),
    llvm::cl::value_desc("A valid LLVM's 'opt' and 'llc' option"),
    llvm::cl::location(mllvm), llvm::cl::cat(OnnxMlirOptions), llvm::cl::Hidden,
    llvm::cl::ValueRequired);

static llvm::cl::opt<std::string, true> instrumentOpsOpt("instrument-ops",
    llvm::cl::desc("Specify operations to be instrumented:\n"
                   "\"NONE\" or \"\" for no instrument (default).\n"
                   "\"ALL\" for instrument of all ops.\n"
                   "\"ops1,ops2, ...\" for the multiple ops.\n"
                   "e.g. \"onnx.Conv,onnx.Add\" for Conv and Add ops.\n"
                   "Asterisk is also available.\n"
                   "e.g. \"onnx.*\" for all onnx operations.\n"),
    llvm::cl::location(instrumentOps), llvm::cl::init(""),
    llvm::cl::cat(OnnxMlirOptions));

static llvm::cl::bits<InstrumentActions, unsigned> instrumentControlBitsOpt(
    llvm::cl::desc("Specify what instrumentation actions at runtime:"),
    llvm::cl::location(instrumentControlBits),
    llvm::cl::values(
        clEnumVal(InstrumentBeforeOp, "insert instrument before op,"),
        clEnumVal(InstrumentAfterOp, "insert instrument after op,"),
        clEnumVal(
            InstrumentReportTime, "instrument runtime reports time usage,"),
        clEnumVal(InstrumentReportMemory,
            "instrument runtime reports memory usage.")),
    llvm::cl::cat(OnnxMlirOptions));

static llvm::cl::opt<std::string, true> parallelizeOpsOpt("parallelize-ops",
    llvm::cl::desc("Specify explicitly which operations to parallelize:\n"
                   "\"ALL\" or \"\" for all available operations (default).\n"
                   "\"NONE\" for no instrument.\n"
                   "\"ops1,ops2, ...\" for the multiple ops.\n"
                   "e.g. \"onnx.MatMul,onnx.Add\" for MatMul and Add ops.\n"
                   "Asterisk is also available.\n"
                   "e.g. \"onnx.*\" for all onnx operations.\n"),
    llvm::cl::location(parallelizeOps), llvm::cl::init(""),
    llvm::cl::cat(OnnxMlirOptions));

static llvm::cl::opt<std::string, true> instrumentSignatureOpt(
    "instrument-signature",
    llvm::cl::desc(
        "Print at runtime the type and shape for the input and output tensors\n"
        "of the specified operations. Code is inserted as specified by the\n"
        "--instrument-stage option.\n"
        "The instrument-signature defines the pattern to select the ops.\n"
        "\"NONE\" for no instrument (default).\n"
        "\"ALL\" or \"\" for all available operations.\n"
        "Except for the special values, the regexp is used for matching.\n"
        "\"ops1,ops2, ...\" for the multiple ops.\n"
        "e.g. \"onnx.MatMul,onnx.Add\" for MatMul and Add op in onnx dialect.\n"
        "Asterisk is also available.\n"
        "e.g. \"onnx.*\" for all onnx operations.\n"),
    llvm::cl::location(instrumentSignatures), llvm::cl::init("NONE"),
    llvm::cl::cat(OnnxMlirOptions));

static llvm::cl::opt<std::string, true> instrumentONNXNodeOpt(
    "instrument-onnx-node",
    llvm::cl::desc(
        "Print at runtime the type, shape and data values for the\n"
        "input and output tensors of the specified operations.\n"
        "Code is inserted as specified by the --instrument-stage option.\n"
        "The ops are selected by their onnx node name, which is a string\n"
        "attribute unique to each onnx node (most of time).\n"
        "You can find them in the output of --EmitONNXIR\n"
        "Other instrumentation in onnx-mlir is specified by op->getName(),\n"
        "namely, the type of onnx operation, such Add, Matmul, and etc.\n"
        "This option is able to pinpoint to a particular node.\n"
        "The instrument-onnx-node defines the pattern to select.\n"
        "\"NONE\" (or an empty string) for no instrument (default).\n"
        "Except for the special values, the pattern is matched against\n"
        "onnx_node_name; use a comma to select multiple nodes, e.g.\n"
        "\"/layer1/MatMul,onnx.Add_0\" selects those two exact nodes.\n"
        "A '*' acts as a wildcard, e.g. \"onnx.Add_*\" matches every node\n"
        "whose name starts with \"onnx.Add_\" -- useful since default\n"
        "(auto-generated) node names for Add ops look like \"onnx.Add_0\",\n"
        "\"onnx.Add_1\", etc. This lets you specify only as much of the\n"
        "onnx_node_name as needed to be unique.\n"
        "By default, all input and output tensors of a matched node are\n"
        "printed. To print only a subset, append a ':' and a '+'-separated\n"
        "list of 'inN'/'outN' selectors (0-based) after the node "
        "name/pattern.\n"
        "e.g. \"/layer1/MatMul:out0\" prints only output 0 of that node.\n"
        "e.g. \"onnx.Add_*:in1+out0\" prints input 1 and output 0 of every\n"
        "matched Add node.\n"
        "Selectors are per comma-separated entry, so plain entries with no\n"
        "':' suffix still print all tensors, e.g.\n"
        "\"onnx.Add_0:out0, onnx.Sub_1\" prints only output 0 of Add_0, but\n"
        "all operands/results of Sub_1.\n"),
    llvm::cl::location(instrumentOnnxNode), llvm::cl::init("NONE"),
    llvm::cl::cat(OnnxMlirOptions));

static llvm::cl::opt<std::string, true> instrumentONNXNodeReturnOpt(
    "instrument-onnx-node-return",
    llvm::cl::desc(
        "Append the input and output tensors of the specified operations\n"
        "as extra outputs of the compiled model, instead of printing them.\n"
        "Uses the exact same node-selection syntax as --instrument-onnx-node\n"
        "(REGEX or REGEX:inN+outN selectors, comma-separated entries,\n"
        "\"NONE\" or an empty string for none (default)); see\n"
        "--instrument-onnx-node's description for the full syntax.\n"
        "Unlike --instrument-onnx-node,\n"
        "this lets you compare the selected tensors between two runs using,\n"
        "for example, the utils/RunONNXModel.py's --save-ref/--verify=ref\n"
        "--verify-every-value, instead of parsing printed signature logs.\n"
        "Only tensors reachable at the top level of the entry function are\n"
        "supported; a match inside a Loop/If/Scan body is not added.\n"),
    llvm::cl::location(instrumentOnnxNodeReturn), llvm::cl::init("NONE"),
    llvm::cl::cat(OnnxMlirOptions));

static llvm::cl::opt<std::string, true> ONNXOpStatsOpt("onnx-op-stats",
    llvm::cl::desc(
        "Report the occurrence frequency of ONNX ops in JSON or TXT format:\n"
        "\"TXT\" for report as text,\n"
        "\"JSON\" for report as JSON.\n"
        "Requires targets like --EmitMLIR, --EmitLLVMIR, or binary-generating "
        "commands."),
    llvm::cl::location(ONNXOpStats), llvm::cl::init(""),
    llvm::cl::cat(OnnxMlirOptions));

static llvm::cl::opt<int, true> onnxOpTransformThresholdOpt(
    "onnx-op-transform-threshold",
    llvm::cl::desc(
        "Max iteration for dynamic op transform passes (default=3).\n"
        "If set to 0, onnxOpTransformPass will be disabled, and\n"
        "static iteration will be used."),
    llvm::cl::location(onnxOpTransformThreshold), llvm::cl::init(3),
    llvm::cl::cat(OnnxMlirOptions));

static llvm::cl::opt<bool, true> onnxOpTransformReportOpt(
    "onnx-op-transform-report",
    llvm::cl::desc(
        "Report diagnostic info for ONNX op transform/optimization passes."),
    llvm::cl::location(onnxOpTransformReport), llvm::cl::init(false),
    llvm::cl::cat(OnnxMlirOptions));

// --parallel takes an optional thread count: bare --parallel enables
// parallelism with the target's expected thread count; --parallel=N, N > 0,
// enables it and has the compile-time parallel decisions assume N threads;
// --parallel=0 disables it, as when the option is absent. A string option
// parsed in the callback, because llvm::cl::parser<long> is final on Linux.
//
// The help text names the target's default thread count, which comes from the
// machine model. That model lives in a library that links this one, so the
// driver supplies the default, for the target given on its command line,
// before the options are parsed (setParallelOptHelpDefault). Without it, the
// help says how to get it.
static std::string buildParallelOptHelp(const std::string &targetDefault) {
  return "Enable parallelization (default: off).\n"
         "--parallel or --parallel=true enables it; --parallel=<N> (N >= 2)\n"
         "also has the compile-time parallel decisions assume N threads\n"
         "instead of the target's default (" +
         targetDefault +
         ";\nthe target comes from -march, not the host). The run-time thread\n"
         "count is still set by OMP_NUM_THREADS. --parallel=false or\n"
         "--parallel=0 disables it.";
}
// Outlives the option, which keeps a reference to it.
static std::string parallelOptHelp =
    buildParallelOptHelp("use -march=<target> --help to see it");
static llvm::cl::opt<std::string> enableParallelOpt("parallel",
    llvm::cl::desc(parallelOptHelp), llvm::cl::value_desc("N"),
    llvm::cl::ValueOptional, llvm::cl::callback([](const std::string &arg) {
      // true / false as for the former boolean option; 0 is false; N >= 2 is a
      // thread count. 1 is rejected rather than given a meaning: "parallel on
      // one thread" is neither on nor off.
      int64_t threads = 0;
      if (arg.empty() || arg == "true") {
        enableParallel = true;
      } else if (arg == "false" || arg == "0") {
        enableParallel = false;
      } else if (!llvm::StringRef(arg).getAsInteger(10, threads) &&
                 threads >= 2) {
        enableParallel = true;
      } else {
        llvm::errs() << "onnx-mlir: --parallel expects true, false or a "
                        "thread count N >= 2 (--parallel=false disables), "
                        "got '"
                     << arg << "'\n";
        exit(1);
      }
      parallelExpectedThreads = threads >= 2 ? threads : -1;
    }),
    llvm::cl::cat(OnnxMlirOptions));

void setParallelOptHelpDefault(
    const std::string &targetName, int64_t expectedThreads) {
  parallelOptHelp = buildParallelOptHelp(
      targetName + ": " + std::to_string(expectedThreads) + " threads");
  enableParallelOpt.setDescription(parallelOptHelp);
}

static llvm::cl::opt<bool, true> disableCollapseOpt("disable-collapse",
    llvm::cl::desc(
        "Disable collapsing several loop levels into one parallel region\n"
        "(default=false, i.e. collapse is enabled). Collapse is only ever\n"
        "performed together with --parallel; without --parallel, this\n"
        "option has no effect."),
    llvm::cl::location(disableCollapse), llvm::cl::init(false),
    llvm::cl::cat(OnnxMlirOptions));

static llvm::cl::opt<bool, true> disableOMPNowaitOpt("disable-omp-nowait",
    llvm::cl::desc(
        "Keep the implicit barrier at the end of the last OpenMP worksharing\n"
        "loop of a parallel region (default=false, i.e. the barrier is\n"
        "removed when the join of the region makes it redundant). Only has\n"
        "an effect together with --parallel."),
    llvm::cl::location(disableOMPNowait), llvm::cl::init(false),
    llvm::cl::cat(OnnxMlirOptions), llvm::cl::Hidden);

// Overrides for the target-derived parallel cost model constants; see
// src/MachineModel/ParallelModel.hpp for what each one means. A
// negative value, the default, means "use the target's own value". These are
// common to both drivers on purpose: the lit tests that pin down a collapse
// decision run under onnx-mlir-opt, which sees only the common and opt
// categories.
static llvm::cl::opt<int64_t, true> collapseMinParTripCountFloorOpt(
    "collapse-min-par-trip-count-floor",
    llvm::cl::desc(
        "Floor on the fused loop trip count worth a parallel region\n"
        "(default=-1, meaning use the target's own value)."),
    llvm::cl::location(collapseMinParTripCountFloor), llvm::cl::init(-1),
    llvm::cl::cat(OnnxMlirCommonOptions));

static llvm::cl::opt<int64_t, true> collapseMinAmortWorkOpt(
    "collapse-min-amort-work",
    llvm::cl::desc(
        "Smallest amount of work, in work units, one fused iteration must\n"
        "cover for an index rematerialization chain to stay amortized\n"
        "(default=-1,\n"
        "meaning use the target's own value)."),
    llvm::cl::location(collapseMinAmortWork), llvm::cl::init(-1),
    llvm::cl::cat(OnnxMlirCommonOptions));

static llvm::cl::opt<int64_t, true> collapseMaxForkCountOpt(
    "collapse-max-fork-count",
    llvm::cl::desc(
        "Largest statically known fork count accepted without penalty\n"
        "(default=-1, meaning use the target's own value)."),
    llvm::cl::location(collapseMaxForkCount), llvm::cl::init(-1),
    llvm::cl::cat(OnnxMlirCommonOptions));

static llvm::cl::opt<int64_t, true> parallelForkCostOpt("parallel-fork-cost",
    llvm::cl::desc(
        "Cost of entering one parallel region, in work units (about one\n"
        "simple instruction each, scalar or SIMD). A region under a loop with\n"
        "a trip count known only at run time is only placed when its work\n"
        "per thread repays this cost; see also --parallel-fork-cost-static.\n"
        "=1 turns these checks off: every region repays a cost of 1, so\n"
        "regions are placed by their trip counts alone, as before the fork\n"
        "cost model. Default=-1, meaning use the target's own value."),
    llvm::cl::location(parallelForkCost), llvm::cl::init(-1),
    llvm::cl::cat(OnnxMlirCommonOptions));

// Stored as -1 (not given: use the target's own value), 0 or 1.
//
// true keeps a nest sequential unless parallel is estimated to be about 2x
// faster on 4 threads, fork cost included. false can be faster when threads
// start more cheaply than the target's fork cost assumes, or when an op's
// work is underestimated; lit tests on tiny static shapes also use it, so
// that they still cover the parallel code they were written for. Lowerings
// that estimate their work (KrnlParallelCost::bodyCost): elementwise ops,
// full reductions, LayerNorm, GridSample, Gather, Slice, Concat, Expand,
// Scatter, Transpose, LayoutTransform and the NNPA layout ops.
static llvm::cl::opt<bool> parallelForkCostStaticOpt(
    "parallel-fork-cost-static",
    llvm::cl::desc(
        "Also apply --parallel-fork-cost to loop nests whose trip counts are\n"
        "all known at compile time (it always applies under a loop with a\n"
        "run-time trip count). true: such a nest stays sequential unless\n"
        "parallel is estimated to be clearly faster. false: its trip counts\n"
        "alone decide. Only for ops whose lowering estimates its work.\n"
        "Default: true for z16, z17 and apple-m*, false for other targets."),
    llvm::cl::callback(
        [](const bool &on) { parallelForkCostStatic = on ? 1 : 0; }),
    llvm::cl::cat(OnnxMlirCommonOptions));

static llvm::cl::opt<bool, true> disableGemmSmallNOpt("disable-gemm-small-n",
    llvm::cl::desc(
        "Disable the small-N Gemm kernel (Gemm with a small static N, the\n"
        "number of output columns, and a static K); use the generic tiled\n"
        "kernel instead (default=false)."),
    llvm::cl::location(disableGemmSmallN), llvm::cl::init(false),
    llvm::cl::cat(OnnxMlirCommonOptions));

static llvm::cl::opt<bool, true> disableSimdOptionOpt("disable-simd",
    llvm::cl::desc("Disable SIMD optimizations (default=false). Set to `true` "
                   "to disable SIMD at O3."),
    llvm::cl::location(disableSimdOption), llvm::cl::init(false),
    llvm::cl::cat(OnnxMlirOptions));

static llvm::cl::opt<bool, true> enableFastMathOptionOpt("enable-fast-math",
    llvm::cl::desc(
        "Enable fast math optimizations (default=false). Set to `true` "
        "to enable fast math options at O3."),
    llvm::cl::location(enableFastMathOption), llvm::cl::init(false),
    llvm::cl::cat(OnnxMlirOptions));

static llvm::cl::opt<bool, true> enableSimdDataLayoutOpt("simd-data-layout",
    llvm::cl::desc("Enable SIMD optimization for convolution (default=false).\n"
                   "Set to 'true' if you want to enable SIMD optimizations."),
    llvm::cl::location(enableSimdDataLayout), llvm::cl::init(false),
    llvm::cl::cat(OnnxMlirOptions));

llvm::cl::opt<std::string, true> opsForCallOpt("ops-for-call",
    llvm::cl::desc(
        "Specify which ops are lowered to knrl.call instead of "
        "krnl loops. op name are used to check against this option.\n"
        "Names of opa are separated with space. "
        "Example: ops-for-call=Conv MatMul.\n"
        "The regex match will be used to check against op name."),
    llvm::cl::location(opsForCall), llvm::cl::init(""),
    llvm::cl::cat(OnnxMlirOptions));

static llvm::cl::opt<bool, true> verifyInputTensorsOpt("verifyInputTensors",
    llvm::cl::desc(
        "Verify input tensors whenever the entry point function is called.\n"
        "Data type and shape are verified. Enable this may introduce overhead "
        "at runtime. Default is true"),
    llvm::cl::location(verifyInputTensors), llvm::cl::init(true),
    llvm::cl::cat(OnnxMlirOptions));

static llvm::cl::opt<bool, true> useLinalgPathOpt("use-linalg-path",
    llvm::cl::desc("Use Linalg lowering path instead of Krnl (default=false)."),
    llvm::cl::location(useLinalgPath), llvm::cl::init(false),
    llvm::cl::cat(OnnxMlirOptions));

static llvm::cl::opt<bool, true> enableDebugInfoOpt("enable-debug-info",
    llvm::cl::desc(
        "Add the debug information to .so file. Such information can be used "
        "by gdb. If the input is .onnx file, please also use --preserveMLIR "
        "flag. Check docs/Testing.md for details"),
    llvm::cl::location(enableDebugInfo), llvm::cl::init(false),
    llvm::cl::cat(OnnxMlirOptions));

static llvm::cl::opt<std::string, true> linalgOpsOpt("linalg-ops",
    llvm::cl::desc(
        "Specify which operations should be lowered to Linalg dialect.\n"
        "Operations are specified as a comma-separated list or regex "
        "patterns using dialect-qualified names.\n"
        "Example: --linalg-ops=onnx.MatMul,onnx.Conv or "
        "--linalg-ops=\"onnx.MatMul.*\" or --linalg-ops=\"*.MatMul\"\n"
        "Special values: ALL (all operations), NONE (no operations).\n"
        "If not specified, uses the default behavior based on "
        "--use-linalg-path."),
    llvm::cl::location(linalgOps), llvm::cl::init(""),
    llvm::cl::cat(OnnxMlirCommonOptions));

static llvm::cl::opt<bool, true> allowSortingOpt("allowSorting",
    llvm::cl::desc("Perform topological sort on onnx graph."),
    llvm::cl::location(allowSorting), llvm::cl::init(true),
    llvm::cl::cat(OnnxMlirOptions));

static llvm::cl::list<std::string, std::vector<std::string>>
    reportHeapBeforeOpt("report-heap-before",
        llvm::cl::desc("A list of names of passes.\n"
                       "Before each heap statistics are dumped to "
                       "<output-files-base-path>.heap.log."),
        llvm::cl::location(reportHeapBefore), llvm::cl::cat(OnnxMlirOptions));

static llvm::cl::list<std::string, std::vector<std::string>> reportHeapAfterOpt(
    "report-heap-after",
    llvm::cl::desc("A list of names of passes.\n"
                   "After each heap statistics are dumped to "
                   "<output-files-base-path>.heap.log."),
    llvm::cl::location(reportHeapAfter), llvm::cl::cat(OnnxMlirOptions));

static llvm::cl::opt<std::string, true> modelTagOpt("tag",
    llvm::cl::desc(
        "Set a tag that will be used to postfix symbols in the generated "
        "LLVMIR to make the symbols unique across multiple generated models.\n"
        "By default, use the filename (without extension) of the input onnx "
        "model or the value passed to `-o`.\nThe tag will be appended to "
        "global variable and function names. For backward compatibility, each "
        "function has two versions with the same signature and doing the same "
        "computation.\nFor example, we will have two entry points: "
        "`run_main_graph` and `run_main_graph_tag`, where `run_main_graph` "
        "is just a wrapper of `run_main_graph_tag`.\nUsers can call one of "
        "the entry points and expect the same result.\nPassing `NONE` to "
        "`--tag` will disable tag completely, meaning no tag is appended to "
        "the symbols."),
    llvm::cl::value_desc("a string that matches regex ([0-9a-z_.-]+)"),
    llvm::cl::location(modelTag), llvm::cl::init(""),
    llvm::cl::cat(OnnxMlirOptions));

static llvm::cl::opt<bool, true> enableConvOptPassOpt("enable-conv-opt-pass",
    llvm::cl::desc("Enable the ConvOptPass. Default is true."),
    llvm::cl::location(enableConvOptPass), llvm::cl::init(true),
    llvm::cl::cat(OnnxMlirOptions));

static llvm::cl::opt<bool, true> disableEliminateWriteOnlyAllocOpt(
    "disable-eliminate-write-only-alloc",
    llvm::cl::desc("Disable the EliminateWriteOnlyAllocPass that removes "
                   "locally-allocated memrefs that are only written to. "
                   "Default is false."),
    llvm::cl::location(disableEliminateWriteOnlyAlloc), llvm::cl::init(false),
    llvm::cl::cat(OnnxMlirCommonOptions));

static llvm::cl::opt<bool, true> disableFusedOpOpt("disable-fused-op",
    llvm::cl::desc("Disable ONNXFusedOp (region-based) container for supported "
                   "fusion patterns; fall back to hardcoded composite ops. "
                   "Default is false (fused-op is on)."),
    llvm::cl::location(disableFusedOp), llvm::cl::init(false),
    llvm::cl::cat(OnnxMlirOptions));

static llvm::cl::opt<bool, true> disableConvToMatmulOpt(
    "disable-conv-to-matmul",
    llvm::cl::desc(
        "Disable Conv to Im2Col+MatMul decomposition. Default is false."),
    llvm::cl::location(disableConvToMatmul), llvm::cl::init(false),
    llvm::cl::cat(OnnxMlirOptions));

static llvm::cl::list<std::string, std::vector<std::string>>
    replaceOpWithItsOperandOpt("replace-op-with-its-operand",
        llvm::cl::desc(
            "Replace an operation's result by one of its operand. "
            "Only support operations that have one result. The option's value "
            "is a string in the form of input_id:node_name_regex, where "
            "input_id is the index of the input operand used to replace the "
            "operation's result and node_name_regex is a regex to match the "
            "operation's onnx_node_name."),
        llvm::cl::location(replaceOpWithItsOperand),
        llvm::cl::cat(OnnxMlirOptions));

static llvm::cl::opt<bool, true> disableConstantPropOpt("disable-constant-prop",
    llvm::cl::desc("Disable Constant Propagation (default is false).\n"
                   "Set to 'true' to disable Constant Propagation."),
    llvm::cl::location(disableConstantProp), llvm::cl::init(false),
    llvm::cl::cat(OnnxMlirCommonOptions));

static llvm::cl::opt<bool, true> disableiCountIncludePadOpt(
    "disable-count-include-pad",
    llvm::cl::desc(
        "Force count_include_pad = 0 for AveragePool (default is false). The "
        "default implementation of onnx-mlir conforms to the document of onnx "
        "and pytorch, and passed the backend test. But the implementation of "
        "torch and onnxruntime always behave as count_include_pad=0"),
    llvm::cl::location(disableCountIncludePad), llvm::cl::init(false),
    llvm::cl::cat(OnnxMlirCommonOptions));

static llvm::cl::opt<uint64_t, true> compilation_num_threads("j",
    llvm::cl::desc("Use <int> threads for compilation. The default value is "
                   "0, which spawns threads for all available CPUs.\n"),
    llvm::cl::location(compilationNumThreads), llvm::cl::init(0),
    llvm::cl::cat(OnnxMlirCommonOptions));

static llvm::cl::list<std::string, std::vector<std::string>> extraLibPathsOpt(
    "L",
    llvm::cl::desc(
        "Specify extra directories for libraries when compiling "
        "an onnx model. Will be add used as -L in the linkage step.\n"
        "Each directory can be specified with one extra-lib-dirs."),
    llvm::cl::location(extraLibPaths), llvm::cl::Prefix,
    llvm::cl::cat(OnnxMlirOptions));

static llvm::cl::list<std::string, std::vector<std::string>> extraLibsOpt("l",
    llvm::cl::desc("Specify extra libraries when compiling an onnx model."
                   "Will be add used as -l in the linkage step.\n"
                   "Each lib can be specified with one extra-libs."),
    llvm::cl::location(extraLibs), llvm::cl::Prefix,
    llvm::cl::cat(OnnxMlirOptions));

static llvm::cl::opt<std::string, true> configFileOpt("config-file",
    llvm::cl::desc("Path to JSON configuration file with compile options and "
                   "other settings.\nIf not specified, looks for omconfig.json "
                   "in the same directory as the input model."),
    llvm::cl::value_desc("path"), llvm::cl::location(configFile),
    llvm::cl::init(""), llvm::cl::cat(OnnxMlirOptions));

static llvm::cl::opt<std::string, true> saveConfigFileOpt("save-config-file",
    llvm::cl::desc("Save configuration such as device placement and "
                   "quantization operations to a JSON file."),
    llvm::cl::value_desc("path"), llvm::cl::location(saveConfigFile),
    llvm::cl::init(""), llvm::cl::cat(OnnxMlirOptions));

static llvm::cl::opt<ProfileIRs, true> profileIROpt("profile-ir",
    llvm::cl::desc("Profile operations in an IR (timing only):"),
    llvm::cl::location(profileIR),
    llvm::cl::values(clEnumVal(None, "No profiling. Default value."),
        clEnumVal(
            Onnx, "Profile operations in ONNXIR generated by --EmitONNXIR.")
            APPLY_TO_ACCELERATORS(ACCEL_PROFILEIR_CL_ENUM)),
    llvm::cl::init(ProfileIRs::None), llvm::cl::cat(OnnxMlirOptions));

static llvm::cl::opt<ProfileIRs, true> profileIRWithSigOpt(
    "profile-ir-with-sig",
    llvm::cl::desc("Profile operations in an IR (timing and signature):"),
    llvm::cl::location(profileIRWithSig),
    llvm::cl::values(clEnumVal(None, "No profiling. Default value."),
        clEnumVal(
            Onnx, "Profile operations in ONNXIR generated by --EmitONNXIR.")
            APPLY_TO_ACCELERATORS(ACCEL_PROFILEIR_CL_ENUM)),
    llvm::cl::init(ProfileIRs::None), llvm::cl::cat(OnnxMlirOptions));

static llvm::cl::opt<OptReport, true> optReportOpt("opt-report",
    llvm::cl::desc("Provide information on a specific compiler optimization:"),
    llvm::cl::location(optReport),
    llvm::cl::values(clEnumVal(NoReport, "No report. Default value."),
        clEnumVal(Parallel,
            "Provide report on how OMP Parallel is applied to ONNX ops."),
        clEnumVal(Simd, "Provide report on how SIMD is applied to ONNX ops.")
            APPLY_TO_ACCELERATORS(ACCEL_OPTREPORT_CL_ENUM)),
    llvm::cl::init(OptReport::NoReport), llvm::cl::cat(OnnxMlirOptions));

static llvm::cl::opt<bool, true> enable_timing("enable-timing",
    llvm::cl::desc("Enable compile timing (default is false)\n"
                   "Set to 'true' if you want to enable compile timing."),
    llvm::cl::location(enableTiming), llvm::cl::init(false),
    llvm::cl::cat(OnnxMlirOptions));

static llvm::cl::opt<bool, true> enable_bound_check("enable-bound-check",
    llvm::cl::desc(
        "Enable runtime bound check for memrefs (default is false).\n"
        "Set to 'true' if you want to enable the check."),
    llvm::cl::location(enableBoundCheck), llvm::cl::init(false),
    llvm::cl::cat(OnnxMlirOptions));

llvm::cl::opt<bool, true> appendDecodingStrategyOpt{"append-decoding-strategy",
    llvm::cl::desc(
        "Append decoding strategies to the model. Used for decoder models. If "
        "enabled, the 1st output of the original model must have the shape of "
        "[batch_size, sequence_length, vocaburary_size] of either static or "
        "dynamic dimensions and the 1st output is replaced by a tensor whose "
        "shape is [batch_size, 1] and element type is i64. Currenlty support "
        "greedy streategy only."),
    llvm::cl::location(appendDecodingStrategy), llvm::cl::init(false),
    llvm::cl::cat(OnnxMlirOptions)};

/*
  How to use the optional optimization for testing.

  #include "src/Compiler/CompilerOptions.hpp"

  // use --test-compiler-opt to invoke the new optimization.
  if (debugTestCompilerOpt) {
    fprintf(stderr, "use new optimization\n");
    // invoke optimization.
  }

  And to invoke on the command option (Debug mode only).

  onnx-mlir -test-compiler-opt
*/
// Use the portable NDEBUG test rather than _DEBUG: _DEBUG is an MSVC-only
// predefined macro (see the comment in src/Version/Version.cpp), so testing it
// left this option unregistered on every gcc/clang build, Debug ones included.
#if !defined(NDEBUG)

// Registered in OnnxMlirCommonOptions, not OnnxMlirOptions, so that
// onnx-mlir-opt also accepts it: onnx-mlir-opt keeps only the common and
// opt-specific categories (see removeUnrelatedOptions in
// src/Tools/onnx-mlir-opt/onnx-mlir-opt.cpp), and lit tests for a new
// optimization run through onnx-mlir-opt.
static llvm::cl::opt<bool, true> test_compiler_opt("test-compiler-opt",
    llvm::cl::desc(
        "Help compiler writers test a new (small) optimization. When false, "
        "the old approach should be used.\nWhen true, the new opt should be "
        "used. Utilities such as CheckONNXModel.py can then verify that the "
        "new opt deliver the same results.\n"
        "E.g. CheckONNXModel.py -m test.mlir -t -O3 -a "
        "--test-compiler-opt=true.\n"
        "Once the new opt works, it should not rely this option any more.\n"
        "Only defined in DEBUG build and default to false.\n"),
    llvm::cl::location(debugTestCompilerOpt), llvm::cl::init(false),
    llvm::cl::cat(OnnxMlirCommonOptions));
bool debugTestCompilerOpt;
#else
// Option only available in debug mode: disable when not in debug.
bool debugTestCompilerOpt = false;
#endif

// Options for onnx-mlir-opt only
static llvm::cl::opt<bool, true> split_input_file_opt("split-input-file",
    llvm::cl::desc("Split the input file into pieces and process each "
                   "chunk independently."),
    llvm::cl::location(split_input_file), llvm::cl::init(false),
    llvm::cl::cat(OnnxMlirOptOptions));

static llvm::cl::opt<bool, true> verify_diagnostics_opt("verify-diagnostics",
    llvm::cl::desc("Check that emitted diagnostics match "
                   "expected-* lines on the corresponding line."),
    llvm::cl::location(verify_diagnostics), llvm::cl::init(false),
    llvm::cl::cat(OnnxMlirOptOptions));

static llvm::cl::opt<bool, true> verify_passes_opt("verify-each",
    llvm::cl::desc("Run the verifier after each transformation pass."),
    llvm::cl::location(verify_passes), llvm::cl::init(true),
    llvm::cl::cat(OnnxMlirOptOptions));

static llvm::cl::opt<bool, true> allowUnregisteredDialectsOpt(
    "allow-unregistered-dialect",
    llvm::cl::desc("Allow operation with no registered dialects."),
    llvm::cl::location(allowUnregisteredDialects), llvm::cl::init(false),
    llvm::cl::cat(OnnxMlirOptOptions));

// Configuration states associated with certain options.
// For example, when maccel is specified, NNPA can register
// dependent libdnn.
// This is just a simple string to vector map currently.
// If it gets more complicated in the future, it can be
// replaced by a class of its own.
std::map<std::string, std::vector<std::string>> CompilerConfigMap;
std::map<std::string, std::vector<size_t>> CompilerConfigStack;

// Must match ModelSize enum
const std::string modelSizeStr[] = {"small", "medium", "large", "huge"};

std::string customEnvFlags;

// =============================================================================
// Methods for setting and getting compiler variables.

std::string scanOptionValue(
    int argc, const char *const *argv, llvm::StringRef name) {
  std::string value;
  for (int i = 1; i < argc; ++i) {
    llvm::StringRef arg(argv[i]);
    if (!arg.consume_front("-"))
      continue;
    arg.consume_front("-");
    if (!arg.consume_front(name))
      continue;
    if (arg.consume_front("="))
      value = arg.str();
    else if (arg.empty() && i + 1 < argc)
      value = argv[++i];
  }
  return value;
}

// The customEnvFlags must be scanned before the normal options.
bool parseCustomEnvFlagsCommandLineOption(
    int argc, const char *const *argv, llvm::raw_ostream *errs) {
  // Use the default ONNX MLIR Environment variable, unless specified otherwise
  // by an argument, see below.
  std::string envVar = OnnxMlirEnvOptionName;
  // VerboseOutput is not yet set, so scan ourselves.
  bool verbose = false;
  // Customized version? -customEnvFlags=val and save its value.
  for (int i = 1; i < argc; ++i) {
    std::string arg(argv[i]);
    if (arg.find("--customEnvFlags") == 0) {
      envVar = arg.substr(sizeof("--customEnvFlags"));
    } else if (arg.find("-customEnvFlags") == 0) {
      envVar = arg.substr(sizeof("-customEnvFlags"));
    } else if (arg.compare("-v") == 0) {
      verbose = true;
    }
  }
  // Check that the env var does not recursively hold another -customEnvFlags.
  const char *envValCstr;
  if ((envValCstr = std::getenv(envVar.c_str()))) {
    std::string envVal(envValCstr);
    if (envVal.find("-customEnvFlags") != std::string::npos) {
      if (errs)
        *errs << "\nWarning: recursive use of --customEnvFlags in "
                 "environment flag not permited\n\n";
      return false;
    }
    if (envVal.find("-v") != std::string::npos)
      verbose = true;
    if (verbose)
      printf("Onnx-mlir default options from '%s' are '%s'.\n", envVar.c_str(),
          envValCstr);
  }
  if (verbose && argc > 0) {
    printf("Onnx-mlir command: %s", argv[0]);
    if (envValCstr)
      printf(" %s", envValCstr);
    for (int i = 1; i < argc; ++i)
      printf(" %s", argv[i]);
    printf("\n");
  }
  // The envVar is verified, use it.
  setCustomEnvVar(envVar);
  return true;
}

// Support for customEnvFlags.
void setCustomEnvVar(const std::string &envVarName) {
  assert(envVarName != "" && "Expecting valid target envVarName description");
  LLVM_DEBUG(
      llvm::dbgs() << DEBUG_TYPE << "Set envVarName\"" << envVarName << "\"\n");
  customEnvFlags = envVarName;
}

void clearCustomEnvVar() { customEnvFlags.clear(); }

std::string getCustomEnvVarOption() {
  return (customEnvFlags != "") ? "--customEnvFlags=" + customEnvFlags : "";
}

// Support for Triple.
void setTargetTriple(const std::string &triple) {
  assert(triple != "" && "Expecting valid target triple description");
  LLVM_DEBUG(llvm::dbgs() << DEBUG_TYPE << "Set triple\"" << triple << "\"\n");
  mtriple = triple;
}

void clearTargetTriple() { mtriple.clear(); }

std::string getTargetTripleOption() {
  std::string targetOptions = "";
  // Command cannot tolerate extra spaces. Add only when needed.
  if (mtriple != "")
    targetOptions = "--mtriple=" + mtriple;
  else if (kDefaultTriple != "")
    targetOptions = "--mtriple=" + kDefaultTriple;
  return targetOptions;
}

// Support for Arch.
void setTargetArch(const std::string &arch) {
  assert(arch != "" && "Expecting valid target arch description");
  LLVM_DEBUG(llvm::dbgs() << DEBUG_TYPE << "Set arch\"" << arch << "\"\n");
  march = arch;
}

void clearTargetArch() { march.clear(); }

// Sort out architectures for Z systems (hybrid archXX and zYY names).
static int64_t decodeZArchNum(std::string str) {
  if (str == "arch12" || str == "z14") // Z14 and equivalents.
    return 12;
  if (str == "arch13" || str == "z15") // Z15 and equivalents.
    return 13;
  if (str == "arch14" || str == "z16") // Z16 and equivalents.
    return 14;
  if (str == "arch15" || str == "z17") // Z17 and equivalents.
    return 15;
  return -1;
}

// True for 64-bit x86 names known by LLVM: the generic "x86-64" as well as
// CPU names such as "znver3" or "skylake", which --march=native returns.
static bool isX86Arch(const std::string &arch) {
  return llvm::X86::parseArchX86(arch, /*Only64Bit=*/true) !=
         llvm::X86::CK_None;
}

int64_t getZArchNum(const std::string &arch, const std::string cpu) {
  // Give priority to march, use (deprecated) mcpu if march is not defined.
  int64_t num = decodeZArchNum(arch);
  if (num == -1)
    num = decodeZArchNum(cpu);
  return num;
}

bool isAppleSiliconArch(const std::string &arch) {
  return llvm::StringRef(arch).starts_with("apple-m");
}

std::string getTargetArchOption(bool forLLVMToolchain) {
  // LLVM toolchain wants a --march=systemz for all z machines; the specific
  // Z architecture will be specified with the LLVM Toolchain --mcpu.
  if (forLLVMToolchain) {
    // Handle special case for Z.
    int64_t zArchNum = getZArchNum(march, mcpu);
    if (zArchNum != -1)
      return "--march=systemz";
    // On Apple silicon, llc wants aarch64 or arm64, for every apple-m* name
    // (including ones newer than this LLVM knows, e.g. from --march=native).
    if (isAppleSiliconArch(march))
      return "--march=arm64";
    // On x86, llc wants x86-64; the specific CPU is given with --mcpu.
    if (isX86Arch(march))
      return "--march=x86-64";
  }
  return (march != "") ? "--march=" + march : "";
}

// Support for CPU.
void setTargetCPU(const std::string &cpu) {
  assert(cpu != "" && "Expecting valid target cpu description");
  LLVM_DEBUG(llvm::dbgs() << DEBUG_TYPE << "Set CPU\"" << cpu << "\"\n");
  mcpu = cpu;
}

void clearTargetCPU() { mcpu.clear(); }

// Highest IBM Z architecture level passed to the LLVM tools. Any newer --march
// is lowered to this level.
// TODO: LLVM already supports arch15 (z17), but we cap at arch14 (z16) because
// arch15 code ran slower on z17. On granite-embedding-97m-r2 (2026-12-08), CPU
// time was 4% higher, with unstick-split-heads +13%, Where +26%, and
// mul-add-stick +9%. Revisit with a newer LLVM; --llvm-mcpu=arch15 bypasses
// the cap to measure it.
#define MAX_LLVM_Z_ARCH_LEVEL 14

std::string getTargetCPUOption(bool forLLVMToolchain, bool cpuOnly) {
  // With cpu only, return the mcpu value; without it, prepend with "--mcpu=".
  std::string str = (cpuOnly ? "" : "--mcpu=");

  // The LLVM toolchain wants the specific Z architecture to be expressed with
  // the LLVM Toolchain --mcpu. Convert below the --march into their
  // corresponding --mcpu equivalent.
  if (forLLVMToolchain) {
    // A CPU given with --llvm-mcpu replaces all the derivations below.
    if (!llvmMcpu.empty())
      return str + llvmMcpu;
    // Handle special case for Z.
    int64_t zArchNum = getZArchNum(march, mcpu);
    if (zArchNum != -1) {
      // Cap at the max supported LLVM level.
      zArchNum = std::min<int64_t>(zArchNum, MAX_LLVM_Z_ARCH_LEVEL);
      return str.append("arch" + std::to_string(zArchNum));
    }
    // Pass the x86 CPU given by --march (e.g. "znver3"), unless --mcpu is set.
    if (mcpu.empty() && march != "x86-64" && isX86Arch(march))
      return str + march;
    // Pass the Apple silicon CPU given by --march (e.g. "apple-m4"), unless
    // --mcpu is set, if this LLVM knows it: llc replaces an unknown CPU by a
    // generic one, which gives worse code than its default for the triple.
    if (mcpu.empty() && isAppleSiliconArch(march) &&
        llvm::AArch64::parseCpu(march))
      return str + march;
  }
  return (mcpu != "") ? str + mcpu : "";
}

// Support for the LLVM-only cpu and features.
void setLLVMTargetCPU(const std::string &cpu) { llvmMcpu = cpu; }
void clearLLVMTargetCPU() { llvmMcpu.clear(); }
void setLLVMTargetAttr(const std::string &attr) { llvmMattr = attr; }
void clearLLVMTargetAttr() { llvmMattr.clear(); }

std::string getLLVMTargetAttrOption(bool attrOnly) {
  if (llvmMattr.empty())
    return "";
  return attrOnly ? llvmMattr : "--mattr=" + llvmMattr;
}

// Support for Accel.
static bool getAccelKindFromString(
    accel::Accelerator::Kind &kind, const std::string &str) {
  // Test each existing accelerator, returning its Kind when found.
  APPLY_TO_ACCELERATORS(ACCEL_CL_ENUM_FROM_STRING, kind, str);
  // No specific accelerator found, check if we have Kind::NONE
  kind = accel::Accelerator::Kind::NONE;
  return str.compare(std::string("NONE")) == 0;
}

// Return 0 on success, nonzero on error.
int setTargetAccel(const std::string &str) {
  assert(str != "" && "Expecting valid accelerator description");
  accel::Accelerator::Kind accelKind;
  if (getAccelKindFromString(accelKind, str)) {
    setTargetAccel(accelKind);
    return 0;
  }
  return 1;
}

void setTargetAccel(const accel::Accelerator::Kind accel) {
  LLVM_DEBUG(llvm::dbgs() << DEBUG_TYPE << "Set accel\"" << accel << "\"\n";);
  // Add accel to maccel.
  maccel.push_back(accel);
}

void clearTargetAccel() {
  LLVM_DEBUG(llvm::dbgs() << DEBUG_TYPE << "Clearing accel\n");
  maccel.clear();
}

std::string getTargetAccel() {
  std::stringstream ss;
  int accelCount = 0;
  for (accel::Accelerator::Kind accel : maccel) {
    if (accelCount++)
      ss << " ";
    ss << "--maccel=" << accel;
  }
  if (!accelCount)
    ss << "--maccel=NONE";
  return ss.str();
}

bool targetNoAccelerators() {
  // Cannot simply use maccel.empty() because maccel = {NONE} is valid and means
  // no accelerator too.
  return llvm::none_of(
      maccel, [](auto a) { return a != accel::Accelerator::Kind::NONE; });
}

// Support for Optimization level.
void setOptLevel(const OptLevel level) {
  LLVM_DEBUG(llvm::dbgs() << DEBUG_TYPE << "Set opt level " << level << "\n");
  OptimizationLevel = level;
}

void clearOptLevel() { OptimizationLevel = OptLevel::O0; }

std::string getOptimizationLevelOption() {
  switch (OptimizationLevel) {
  case OptLevel::O0:
    return "-O0";
  case OptLevel::O1:
    return "-O1";
  case OptLevel::O2:
    return "-O2";
  case OptLevel::O3:
    return "-O3";
  }
  llvm_unreachable("Unexpected optimization level");
  return "";
}

// Support for Xopt.
void setXoptOption(const std::vector<std::string> &flags) {
  for (const std::string &flag : flags)
    Xopt.push_back(flag);
}

void clearXoptOption() { Xopt.clear(); }

std::vector<std::string> getXoptOption() {
  if (Xopt.empty())
    return std::vector<std::string>();

  std::vector<std::string> flags;
  for (std::string flag : Xopt)
    flags.push_back(flag);

  return flags;
}

// Support for Xllc.
void setXllcOption(const std::vector<std::string> &flags) {
  for (const std::string &flag : flags)
    Xllc.push_back(flag);
}

void clearXllcOption() { Xllc.clear(); }

std::vector<std::string> getXllcOption() {
  if (Xllc.empty())
    return std::vector<std::string>();

  std::vector<std::string> flags;
  for (std::string flag : Xllc)
    flags.push_back(flag);

  return flags;
}

// Support for LLVM.
void setLLVMOption(const std::string &flag) { mllvm = flag; }
void clearLLVMOption() { mllvm.clear(); }
std::string getLLVMOption() { return (mllvm != "") ? mllvm : std::string(); }

static std::vector<std::string> split(std::string &input) {
  std::stringstream ss(input);
  std::istream_iterator<std::string> begin(ss);
  std::istream_iterator<std::string> end;
  std::vector<std::string> vstrings(begin, end);
  return vstrings;
}

std::vector<std::string> getLLVMOptions() {
  if (mllvm == "")
    return std::vector<std::string>();

  return split(mllvm);
}

// Support for model tag
void setModelTag(const std::string &str) { modelTag = str; }
void clearModelTag() { modelTag = ""; }
std::string getModelTag() { return modelTag; }

// Support for Verbose Option
void setVerboseOption() { VerboseOutput = true; }
void clearVerboseOption() { VerboseOutput = false; }
std::string getVerboseOption() {
  return VerboseOutput ? std::string("-v") : std::string();
}

// =============================================================================
// Methods for OMCompilerOptions

int setCompilerOption(const OptionKind kind, const std::string &val) {
  switch (kind) {
  case OptionKind::TargetTriple:
    setTargetTriple(val);
    break;
  case OptionKind::TargetArch:
    setTargetArch(val);
    break;
  case OptionKind::TargetCPU:
    setTargetCPU(val);
    break;
  case OptionKind::TargetAccel:
    if (setTargetAccel(val) != 0)
      return InvalidCompilerOption;
    break;
  case OptionKind::CompilerOptLevel: {
    int level = atoi(val.c_str());
    if (level < 0 || level > 3)
      return InvalidCompilerOption;
    setOptLevel((OptLevel)level);
  } break;
  case OptionKind::OPTFlag:
    setXoptOption({val});
    break;
  case OptionKind::LLCFlag:
    setXllcOption({val});
    break;
  case OptionKind::LLVMFlag:
    setLLVMOption(val);
    break;
  case OptionKind::ModelTag:
    setModelTag(val);
    break;
  case OptionKind::Verbose:
    setVerboseOption();
    break;
  case OptionKind::LLVMTargetCPU:
    setLLVMTargetCPU(val);
    break;
  case OptionKind::LLVMTargetAttr:
    setLLVMTargetAttr(val);
    break;
    // Ignore options that were added but are unknown.
  }
  return CompilerSuccess;
}

void clearCompilerOption(const OptionKind kind) {
  switch (kind) {
  case OptionKind::TargetTriple:
    clearTargetTriple();
    break;
  case OptionKind::TargetArch:
    clearTargetArch();
    break;
  case OptionKind::TargetCPU:
    clearTargetCPU();
    break;
  case OptionKind::TargetAccel:
    clearTargetAccel();
    break;
  case OptionKind::CompilerOptLevel:
    clearOptLevel();
    break;
  case OptionKind::OPTFlag:
    clearXoptOption();
    break;
  case OptionKind::LLCFlag:
    clearXllcOption();
    break;
  case OptionKind::LLVMFlag:
    clearLLVMOption();
    break;
  case OptionKind::ModelTag:
    clearModelTag();
    break;
  case OptionKind::Verbose:
    clearVerboseOption();
    break;
  case OptionKind::LLVMTargetCPU:
    clearLLVMTargetCPU();
    break;
  case OptionKind::LLVMTargetAttr:
    clearLLVMTargetAttr();
    break;
    // Ignore options that were added but are unknown.
  }
}

std::string getCompilerOption(const OptionKind kind) {
  switch (kind) {
  case OptionKind::TargetTriple:
    return getTargetTripleOption();
  case OptionKind::TargetArch:
    return getTargetArchOption();
  case OptionKind::TargetCPU:
    return getTargetCPUOption();
  case OptionKind::TargetAccel:
    return getTargetAccel();
  case OptionKind::CompilerOptLevel:
    return getOptimizationLevelOption();
  case OptionKind::OPTFlag:
  case OptionKind::LLCFlag: {
    std::vector<std::string> flags =
        (kind == OptionKind::OPTFlag) ? getXoptOption() : getXllcOption();
    std::stringstream ss;
    for (int i = 0, n = flags.size(); i < n; ++i) {
      ss << flags.at(i);
      if (i != n - 1)
        ss << ' ';
    }
    return ss.str();
  }
  case OptionKind::LLVMFlag:
    return getLLVMOption();
  case OptionKind::ModelTag:
    return getModelTag();
  case OptionKind::Verbose:
    return getVerboseOption();
  case OptionKind::LLVMTargetCPU:
    return llvmMcpu.empty() ? "" : "--llvm-mcpu=" + llvmMcpu;
  case OptionKind::LLVMTargetAttr:
    return llvmMattr.empty() ? "" : "--llvm-mattr=" + llvmMattr;
  }
  return std::string();
}

int setCompilerOptions(const CompilerOptionList &list) {
  for (const auto &pair : list) {
    int rc = setCompilerOption(pair.first, pair.second);
    if (rc != CompilerSuccess)
      return rc;
  }
  return CompilerSuccess;
}

// Get the string vector associated with the specified key
std::vector<std::string> getCompilerConfig(std::string k) {
  return CompilerConfigMap[k];
}

// Add strings in a vector to the string vector associated
// with the specified key
void addCompilerConfig(std::string k, std::vector<std::string> v, bool head) {
  std::vector<std::string> u = CompilerConfigMap[k];

  u.insert(head ? u.begin() : u.end(), v.begin(), v.end());
  CompilerConfigMap[k] = u;
}

// Delete strings in a vector from the string vector associated
// with the specified key
void delCompilerConfig(std::string k, std::vector<std::string> v) {
  std::vector<std::string> u = CompilerConfigMap[k];

  u.erase(remove_if(begin(u), end(u),
              [&](auto x) { return find(begin(v), end(v), x) != end(v); }),
      end(u));
  CompilerConfigMap[k] = u;
}

std::optional<std::string> getEnvVar(std::string name) {
  if (const char *envVar = std::getenv(name.c_str()))
    return std::string(envVar);
  return std::nullopt;
}

// Find the path to the onnx-mlir executable
std::string getExecPath() {
  // argv0 is only used as a fallback for rare environments
  // where /proc isn't mounted and mainExecAddr is only needed for
  // unknown unix-like platforms
  auto execPath = llvm::sys::fs::getMainExecutable(nullptr, nullptr);
  if (execPath.empty()) {
    llvm::errs()
        << "\nWarning: Could not find path to current executable, falling "
           "back to default install path: "
        << kExecPath << "\n\n";
    return kExecPath;
  }
  return execPath;
}

// Directory contains all the libraries, jars, etc. that are necessary for
// running onnx-mlir. It's resolved in the following order:
//
//   - if ONNX_MLIR_LIBRARY_PATH is set, use it, otherwise
//   - get path from where onnx-mlir is run, if it's of the form
//     /foo/bar/bin/onnx-mlir,
//     the runtime directory is /foo/bar/lib (note that when onnx-mlir is
//     installed system wide, which is typically /usr/local/bin, this will
//     correctly resolve to /usr/local/lib), but some systems still have
//     lib64 so we check that first. If neither exists, then
//   - use CMAKE_INSTALL_PREFIX/lib, which is typically /usr/local/lib
//
// We now explicitly set CMAKE_INSTALL_LIBDIR to lib so we don't have
// to deal with lib64 anymore.
std::string getLibraryPath() {
  const auto &envDir = getEnvVar("ONNX_MLIR_LIBRARY_PATH");
  if (envDir && llvm::sys::fs::exists(envDir.value()))
    return envDir.value();

  std::string execDir = llvm::sys::path::parent_path(getExecPath()).str();
  if (llvm::sys::path::stem(execDir).str().compare("bin") == 0) {
    std::string p = execDir.substr(0, execDir.size() - 3);
    if (llvm::sys::fs::exists(p + "lib"))
      return p + "lib";
  }

  llvm::SmallString<8> instDir(kInstPath);
  llvm::sys::path::append(instDir, "lib");
  return llvm::StringRef(instDir).str();
}

// onnx-mlir currently requires llvm tools llc and opt and they are assumed
// to be under llvm-project/build/bin. This doesn't work with the case where
// llvm-project has been installed system wide (typically under
// /usr/local/...) and its source has been removed.
//
// To account for this scenario, we first search for the tools in the same
// directory where onnx-mlir is run. If they are found, it means both
// onnx-mlir and llvm-project have been installed system wide under the same
// directory, so we get them from that directory (typically /usr/local/bin).
// Otherwise, at least one of onnx-mlir and llvm-project has not been
// installed system wide. In this case, getToolPath returns the fallback
// directory where llvm is built which is typically llvm-project/build/bin.
//
// Note that this will not work if both onnx-mlir and llvm-project have been
// installed system wide but to different places and their sources have been
// removed. So we force CMAKE_INSTALL_PREFIX to be the same as that of
// llvm-project.
//
// If the flag is true, getToolPath will simply return the path detected by
// cmake at compile time. This is used for system wide tools such as cc, ld,
// ar, etc. Note that this means the path is valid only on the system where
// onnx-mlir is built. If onnx-mlir is subsequently run on a system that does
// not have these tools installed in the "standard" places, it will fail.
//
// Setting flag = true is also used to simply look up non-path config such
// as lrodataScript.
std::string getToolPath(
    const std::string &tool, bool flag /*false by default*/) {
  if (!flag) {
    std::string execDir = llvm::sys::path::parent_path(getExecPath()).str();
    llvm::SmallString<8> toolPath(execDir);
    llvm::sys::path::append(toolPath, tool);
    std::string p = llvm::StringRef(toolPath).str();
    if (llvm::sys::fs::can_execute(p))
      return p;
  }

  return toolPathMap.at(tool);
}

// This function is called before llvm::cl::ParseCommandLineOptions
// to remove unrelated options in addition to hiding them. Since
// hiding only means that unrelated options will not be printed by
// -h|--help but they can still be used and silently ignored. But
// the correct behavior is that using a unrelated option should
// result in a unknown option error.
void removeUnrelatedOptions(
    const std::vector<llvm::cl::OptionCategory *> Categories) {
  // Do not remove LLVM "internal" options such as --debug
  // that do not have a category (and therefore placed
  // under the general category). So we add the general
  // category to the list of not-really-hidden options.
  std::vector<llvm::cl::OptionCategory *> optCategories(Categories);
  optCategories.push_back(&llvm::cl::getGeneralCategory());
  llvm::cl::HideUnrelatedOptions(optCategories);

  // Collect options to remove in a separate pass before erasing.
  //
  // opt->removeArgument() erases the option from the same DenseMap that
  // getRegisteredOptions() returns a reference to.  Calling it inside the
  // range-for loop therefore invalidates the active iterator, which was
  // silently tolerated by older LLVM but is now caught by the epoch-based
  // iterator-debug assertions added in llvm-project ~43574226
  // (LLVM_ENABLE_ABI_BREAKING_CHECKS / LLVM_ENABLE_ASSERTIONS=ON).
  // Fix: snapshot the to-remove set first, then erase in a second loop.
  llvm::SmallVector<llvm::cl::Option *, 32> toRemove;
  auto &optMap = llvm::cl::getRegisteredOptions();
  for (auto &[name, opt] : optMap)
    if (opt->getOptionHiddenFlag() == llvm::cl::ReallyHidden)
      toRemove.push_back(opt);
  for (llvm::cl::Option *opt : toRemove)
    opt->removeArgument();
}

// This function can be called after llvm::cl::ParseCommandLineOptions
// to create whatever options related compiler configuration states
// based on the parsed options. It can also check for option consistency.
//
// The reason we don't put llvm::cl::ParseCommandLineOptions and
// initCompilerConfig in a single function is that according to llvm doc
// llvm::cl::ParseCommandLineOptions should be called from main.
void initCompilerConfig() {
  // Test option requirements.
  if (!ONNXOpStats.empty() && emissionTarget <= EmitONNXIR)
    llvm::errs()
        << "\nWarning: --onnx-op-stats requires targets like --EmitMLIR, "
           "--EmitLLVMIR, or binary-generating emit commands.\n\n";

  // Library setup for EmitLib and EmitJNI targets
  if (emissionTarget == EmitLib || emissionTarget == EmitJNI) {
    // Add mandatory libs
    addCompilerConfig(CCM_SHARED_LIB_DEPS,
        emissionTarget == EmitLib
            ? std::vector<std::string>{"cruntime"}
            : std::vector<std::string>{"jniruntime", "cruntime"});
    addCompilerConfig(CCM_SHARED_LIB_PATH_DEPS, {getLibraryPath()});

    // Add OpenMP LLVM library if parallel is enabled.
    if (enableParallel)
      addCompilerConfig(CCM_SHARED_LIB_DEPS, {"ompruntime"});

    // Add user specified libs and their path
    // Multiple lib or directory can be specified with multiple options.
    // For example, -lextra1, -lextra2, -Lpath1, -Lpath2
    addCompilerConfig(CCM_SHARED_LIB_DEPS, extraLibs);
    addCompilerConfig(CCM_SHARED_LIB_PATH_DEPS, extraLibPaths);
  }

  // Enable aggressive optimization for NNPA with -O3
  if (OptimizationLevel == OptLevel::O3 &&
      getTargetAccel().find("NNPA") != std::string::npos) {
    // Have O3 and NNPA. May enable fast math default in the future.
  }

  // Enabling unsafe math.
  if (enableFastMathOption &&
      getLLVMOption().find("enable-unsafe-fp-math") == std::string::npos) {
    // Fast math option is enabled (in general)
    setLLVMOption(getLLVMOption() + " --enable-unsafe-fp-math");
  }

  if (march == "native") {
    march = std::string(llvm::sys::getHostCPUName());
    if (VerboseOutput)
      llvm::outs() << "Native machine set as \"" << march << "\"\n";
  }
}

bool hasInstrumentation(InstrumentStages targetInstrumentationStage) {
  // Want it here?
  if (instrumentStage != targetInstrumentationStage)
    return false;
  // Now check if we are time/memory instrumenting anything.
  return (instrumentOps != "" && instrumentOps != "NONE");
}

bool hasSignatureInstrumentation(InstrumentStages targetInstrumentationStage) {
  // Want it here?
  if (instrumentStage != targetInstrumentationStage)
    return false;
  // Now check if we are signature instrumenting anything.
  return (instrumentSignatures != "" && instrumentSignatures != "NONE") ||
         (instrumentOnnxNode != "" && instrumentOnnxNode != "NONE");
}

// Load options from a file given by --config-file.
// If --config-file is not used, looking for omconfig.json in the same folder
// as the input file.
bool loadCompileOptionsFromConfig(
    int argc, const char *const *argv, std::vector<std::string> &extraArgs) {
  // Get  the input filename.
  std::string inputFileVar = "";
  for (int i = 1; i < argc; ++i) {
    std::string arg(argv[i]);
    if (arg.size() > 1 && arg[0] == '-')
      continue;
    // First positional argument becomes the input file name.
    if (inputFileVar.empty()) {
      inputFileVar = arg;
      // There is only one positional argument. Break here.
      break;
    }
  }

  // VerboseOutput is not yet set, so scan ourselves.
  bool verbose = false;

  // Get the config-file value.
  std::string configFileVar = "";
  for (int i = 1; i < argc; ++i) {
    std::string arg(argv[i]);
    if (arg.find("--config-file=") == 0) {
      configFileVar = arg.substr(strlen("--config-file="));
    } else if (arg.find("--config-file") == 0 && i + 1 < argc) {
      configFileVar = argv[++i];
    } else if (arg.find("-config-file=") == 0) {
      configFileVar = arg.substr(strlen("-config-file="));
    } else if (arg.find("-config-file") == 0 && i + 1 < argc) {
      configFileVar = argv[++i];
    } else if (arg.compare("-v") == 0) {
      verbose = true;
    }
  }

  // Construct the config file path.
  std::filesystem::path inputPath(inputFileVar);
  std::filesystem::path defaultConfigPath =
      inputPath.parent_path() / "omconfig.json";
  std::string configPath =
      configFileVar.empty() ? defaultConfigPath.string() : configFileVar;
  if (!std::filesystem::exists(configPath)) {
    if (verbose && !configFileVar.empty()) {
      // Only warn if user explicitly specified a config file.
      llvm::errs() << "Warning: Config file not found: " << configPath << "\n";
    }
    return false;
  }

  if (verbose)
    printf("Config file: %s\n", configPath.c_str());

  // Use JsonConfigObject to load and parse the config file.
  JsonConfigObject &globalConfig = getGlobalOMConfig();
  if (!globalConfig.loadFromFile(configPath)) {
    if (verbose) {
      llvm::errs() << "Warning: Failed to load config file: " << configPath
                   << "\n";
    }
    return false;
  }

  // Extract compile options if present.
  return globalConfig.getCompileOptions(extraArgs);
}

} // namespace onnx_mlir
