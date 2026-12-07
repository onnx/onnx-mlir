/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===------------------------- CompilerPasses.cpp -------------------------===//
//
// Copyright 2022-2026 The IBM Research Authors.
//
// =============================================================================
//
// Functions for configuring and adding passes.
//
// REQUEST: To the extent possible, passes here should not sample global
// optimization parameters specified in CompilerOptions.hpp. The passes should
// use parameters that are set by these global options where these passes are
// called. The idea is to keep our code as free of "rogue" global options used
// in random places in the code.
//
//===----------------------------------------------------------------------===//

#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Conversion/Passes.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Conversion/VectorToLLVM/ConvertVectorToLLVM.h"
#include "mlir/Conversion/VectorToSCF/VectorToSCF.h"
#include "mlir/Dialect/Bufferization/Pipelines/Passes.h"
#include "mlir/Dialect/Bufferization/Transforms/Passes.h"
#include "mlir/Dialect/LLVMIR/Transforms/Passes.h"
#include "mlir/Dialect/Linalg/Passes.h"
#include "mlir/Dialect/MemRef/Transforms/Passes.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/TargetParser/Host.h"

#include "src/Builder/ModelInputShaper.hpp"
#include "src/Compiler/CompilerOptions.hpp"
#include "src/Compiler/CompilerPasses.hpp"
#include "src/Compiler/DisposableGarbageCollector.hpp"
#include "src/Conversion/KrnlToLLVM/ConvertKrnlToLLVM.hpp"
#include "src/Conversion/ONNXToKrnl/ONNXToKrnlCommon.hpp"
#include "src/Dialect/Krnl/KrnlOps.hpp"
#include "src/MachineModel/MachineModel.hpp"
#include "src/Dialect/ONNX/ONNXDialect.hpp"
#include "src/Dialect/ONNX/ONNXOps.hpp"
#include "src/Pass/Passes.hpp"

using namespace mlir;

namespace onnx_mlir {

void setTargetDependentHelp(int argc, const char *const *argv) {
  std::string arch = scanOptionValue(argc, argv, "march");
  std::string cpu = scanOptionValue(argc, argv, "mcpu");
  if (arch.empty() && cpu.empty())
    return; // No target: the help says how to give one.
  if (arch == "native")
    arch = std::string(llvm::sys::getHostCPUName());
  std::unique_ptr<MachineModel> model =
      MachineModel::create(scanOptionValue(argc, argv, "mtriple"), arch, cpu);
  setParallelOptHelpDefault(
      model->getName(), model->parallelModel().expectedThreads);
}

void configurePasses() {
  // Handle deprecated mcpu.
  if (!mcpu.empty()) {
    if (!march.empty()) {
      llvm::outs() << "\nWarning: Got values for both --march and --mcpu, "
                      "ignore --mcpu. "
                      "Please remove deprecated --mcpu in the near future.\n\n";
    } else {
      llvm::outs()
          << "\nWarning: Got deprecated --mcpu option. Please switch to "
             "--march in the near future.\n\n";
    }
  }
  // Set the global machine model (vector, cost and parallel parts) of the
  // target.
  MachineModel::setGlobalMachineModel(mtriple, march, mcpu);
  configureConstPropONNXToONNXPass(onnxConstPropRoundFPToInt,
      onnxConstPropExpansionBound, onnxConstPropDisablePatterns,
      disableConstantProp);
  configureOnnxToKrnlLoweringPass(optReport == OptReport::Parallel,
      enableParallel, parallelizeOps, optReport == OptReport::Simd,
      !disableSimdOption);
}

void addONNXToMLIRPasses(mlir::PassManager &pm, bool targetCPU,
    bool donotScrubDisposableElementsAttr) {
  // Check if selective Linalg conversion is requested via --linalg-ops
  // This check is moved here to ensure all drivers (main compiler, NNPA
  // accelerator, etc.) share the same logic for the linalg path.
  extern std::string linalgOps;
  extern bool useLinalgPath;
  extern EmissionTargetType emissionTarget;
  // Only enable selective Linalg if --linalg-ops is set and not "NONE"
  // "NONE" means no operations should be converted to Linalg, so we should
  // use the Krnl path instead
  bool useSelectiveLinalg =
      !linalgOps.empty() && linalgOps.find("NONE") == std::string::npos;

  // Determine if we should call ONNX to MLIR passes
  // This is needed for both Krnl and Linalg paths when emitting MLIR or above
  bool shouldCallONNXToMLIR =
      emissionTarget >= EmitONNXIR ||
      (emissionTarget >= EmitMLIR && (useLinalgPath || useSelectiveLinalg));

  // Early return if we don't need to add passes
  if (!shouldCallONNXToMLIR) {
    return;
  }

  // Add ONNX to MLIR preprocessing passes
  // This is a transition from previous static passes to full dynamic passes
  // Static passes are kept and the dynamic pass is added as IF-THEN
  // with the static iteration.
  // The reasons are
  // 1. The debug flag, --print-ir-after/befor-all, can display IR for each
  //    static pass, but the dynamic pipeline will be viewed as one. MLIR
  //    may have solution that I am not aware of yet.
  // 2. Easy to compare two approaches.
  // In future, only the dynamic pass, ONNXOpTransformPass, will be used for
  // this function.

  // Append a decoding strategy to the main graph if required. This is mainly
  // used for decoding models.
  if (appendDecodingStrategy) {
    pm.addPass(onnx_mlir::createAppendDecodingStrategyPass());
  }

  if (!donotScrubDisposableElementsAttr)
    pm.addInstrumentation(
        std::make_unique<DisposableGarbageCollector>(pm.getContext()));

  // Replace ops with its operand. This is to bypass the operations.
  if (!replaceOpWithItsOperand.empty())
    pm.addNestedPass<func::FuncOp>(onnx_mlir::createReplaceOpWithItsOperandPass(
        /*nodeNameRegexList=*/replaceOpWithItsOperand));

  // Decompose first. Eliminates some unsupported ops without shape inference.
  pm.addNestedPass<func::FuncOp>(
      onnx_mlir::createDecomposeONNXToONNXPass("", /* enable conv to matmul */
          /* If we use hybrid, there will be a decompose there that can handle
             the decomposition of conv to matmul. By delaying to hybrid, we give
             the recompose of similar conv into one larger conv a chance. In
             such case, disable enableConvToMatmul here. */
          targetCPU && !disableConvToMatmul && !enableONNXHybridPass));
  if (!disableRecomposeOption)
    pm.addNestedPass<func::FuncOp>(onnx_mlir::createRecomposeONNXToONNXPass());
  if (enableONNXHybridPass) {
    pm.addNestedPass<func::FuncOp>(
        onnx_mlir::createONNXHybridTransformPass(!disableRecomposeOption,
            /* enableConvToMatmul */ targetCPU && !disableConvToMatmul));
    // Convolution Optimization for CPU: enable when there are no accelerators.
    // TODO: we may want to remove this pass.
    if (targetCPU && enableConvOptPass) {
      pm.addNestedPass<func::FuncOp>(onnx_mlir::createConvOptONNXToONNXPass(
          enableSimdDataLayout && !disableSimdOption));
      pm.addNestedPass<func::FuncOp>(
          onnx_mlir::createONNXHybridTransformPass(!disableRecomposeOption,
              /* enableConvToMatmul */ targetCPU && !disableConvToMatmul));
    }
  } else {
    pm.addNestedPass<func::FuncOp>(onnx_mlir::createShapeInferencePass());
    pm.addPass(mlir::createCanonicalizerPass());
    pm.addNestedPass<func::FuncOp>(onnx_mlir::createShapeInferencePass());
    // Convolution Optimization for CPU: enable when there are no accelerators.
    // TODO: we may want to remove this pass.
    if (targetCPU && enableConvOptPass) {
      pm.addNestedPass<func::FuncOp>(onnx_mlir::createConvOptONNXToONNXPass(
          enableSimdDataLayout && !disableSimdOption));
      pm.addNestedPass<func::FuncOp>(onnx_mlir::createShapeInferencePass());
    }
    pm.addNestedPass<func::FuncOp>(onnx_mlir::createConstPropONNXToONNXPass());
    if (onnxOpTransformThreshold > 0) {
      // Dynamic iterate in ONNXOpTransformPass
      pm.addPass(onnx_mlir::createONNXOpTransformPass(onnxOpTransformThreshold,
          onnxOpTransformReport, targetCPU,
          enableSimdDataLayout && !disableSimdOption, enableConvOptPass,
          !disableRecomposeOption));
    } else {
      // Statically add extra passes
      for (int i = 0; i < repeatOnnxTransform; i++) {
        pm.addPass(mlir::createCanonicalizerPass());
        pm.addNestedPass<func::FuncOp>(onnx_mlir::createShapeInferencePass());
        pm.addNestedPass<func::FuncOp>(
            onnx_mlir::createConstPropONNXToONNXPass());
      }
    }
  }

  // Simplify shape-related ops.
  pm.addPass(onnx_mlir::createSimplifyShapeRelatedOpsPass());

  // One more call to ONNX shape inference/canonicalization/... to update
  // shape if possible.
  if (enableONNXHybridPass) {
    pm.addNestedPass<func::FuncOp>(
        onnx_mlir::createONNXHybridTransformPass(!disableRecomposeOption,
            /* enableConvToMatmul */ targetCPU && !disableConvToMatmul));
  } else {
    pm.addNestedPass<func::FuncOp>(onnx_mlir::createShapeInferencePass());
    pm.addPass(mlir::createCanonicalizerPass());
    pm.addNestedPass<func::FuncOp>(onnx_mlir::createShapeInferencePass());
  }

  // Remove onnx.Dim operations that refer to the same dynamic dimension.
  pm.addPass(onnx_mlir::createRemoveSameONNXDimPass());

  // Replace ONNXReturnOp with func::ReturnOp.
  pm.addPass(onnx_mlir::createStandardFuncReturnPass());

  // Clean dead code.
  pm.addPass(mlir::createSymbolDCEPass());
  // Apply CSE while preserving onnx_node_name attributes.
  pm.addPass(onnx_mlir::createONNXCSEWithNodeNamePass());

  // Replace every DisposableElementsAttr with DenseElementsAttr.
  if (!donotScrubDisposableElementsAttr)
    pm.addPass(createScrubDisposablePass());

  // Fuse chains of ONNX operations into a single ONNXFusedOp (for kinds that
  // are not accelerator-specific -- see ONNXFusionOpHelper.hpp). Keep this
  // as late as possible, just before instrumentation, so other
  // optimizations don't disturb the fused op once formed -- mirroring where
  // NNPA's own fusion pass, FusionOpStickUnstick, sits relative to the end
  // of its own pass-building function. Gated on targetCPU (false under any
  // accelerator that merges these same patterns into its own fusion pass
  // instead, e.g. NNPA's FusionOpStickUnstick) so exactly one fusion pass
  // ever runs.
  if (targetCPU && !disableFusedOp)
    pm.addPass(onnx_mlir::createFusionOpTransformPass());

  // Set onnx_node_name if it is missing. Keep this pass at the end of this
  // function and just before instrumentation.
  pm.addPass(createSetONNXNodeNamePass());

  // Append tensors selected by --instrument-onnx-node-return as extra
  // outputs of the entry function(s). Not gated by
  // hasSignatureInstrumentation/--instrument-stage: that machinery
  // interlocks with the timing/memory instrumentation family, which is
  // unrelated to this. Must run here too, so onnx_node_name values are
  // final and the terminator is already func::ReturnOp (set above by
  // createStandardFuncReturnPass()).
  if (instrumentOnnxNodeReturn != "" && instrumentOnnxNodeReturn != "NONE")
    pm.addPass(onnx_mlir::createAppendInstrumentedOutputsPass(
        instrumentOnnxNodeReturn));

  // Add instrumentation for profiling/ signature for Onnx Ops. Keep this pass
  // at the end of this function.
  unsigned instrumentActions = instrumentControlBits;
  if (profileIR == onnx_mlir::ProfileIRs::Onnx ||
      profileIRWithSig == onnx_mlir::ProfileIRs::Onnx) {
    instrumentStage = onnx_mlir::InstrumentStages::Onnx;
    instrumentOps = "onnx.*";
    // Enable the first three bits for InstrumentBeforOp, InstrumentAfterOp
    // and InstrumentReportTime. Disable the last bit for
    // InstrumentReportMemory because of its big overhead. Users can
    // optionally enable the last bit by using
    // --InstrumentReportMemory option.
    instrumentActions |= (1 << 3) - 1;
    // Also enable instrumentation of signatures.
    if (profileIRWithSig == onnx_mlir::ProfileIRs::Onnx)
      instrumentSignatures = "onnx.*";
  }
  // Add createInstrument (timing) second so that it will guarantee not to
  // include timing of the signature printing.
  if (hasSignatureInstrumentation(onnx_mlir::InstrumentStages::Onnx))
    pm.addNestedPass<func::FuncOp>(onnx_mlir::createInstrumentONNXSignaturePass(
        instrumentSignatures, instrumentOnnxNode));
  if (hasInstrumentation(onnx_mlir::InstrumentStages::Onnx))
    pm.addNestedPass<func::FuncOp>(
        onnx_mlir::createInstrumentPass(instrumentOps, instrumentActions));

  // Convert ONNX to Linalg if requested (either --use-linalg-path or
  // --linalg-ops is specified)
  // This is called after preprocessing passes to ensure proper IR state
  if (useLinalgPath || useSelectiveLinalg) {
    addONNXToLinalgPasses(pm);
  }
}

void addONNXToKrnlPasses(mlir::PassManager &pm, int optLevel, bool enableCSE,
    std::string ONNXOpsStatFormat) {
  // Check if selective Linalg conversion is requested via --linalg-ops
  // This check is moved here to ensure all drivers share the same logic for
  // handling mixed IR (Linalg + ONNX operations)
  extern std::string linalgOps;
  extern bool useLinalgPath;
  // Only enable selective Linalg if --linalg-ops is set and not "NONE"
  // "NONE" means no operations should be converted to Linalg
  bool useSelectiveLinalg =
      !linalgOps.empty() && linalgOps.find("NONE") == std::string::npos;

  // In mixed IR scenarios (useSelectiveLinalg = true), we need to handle both
  // Linalg and ONNX operations. Lower Linalg to Affine first, then convert
  // remaining ONNX operations to Krnl.
  if (useLinalgPath || useSelectiveLinalg) {
    // Linalg path: Lower Linalg to Affine
    // This is called either when --use-linalg-path is set, or when
    // --linalg-ops is specified for selective conversion
    addLinalgToAffinePasses(pm);
  }

  if (enableCSE)
    // Eliminate common sub-expressions before lowering to Krnl.
    // TODO: enable this by default when we make sure it works flawlessly.
    pm.addPass(mlir::createCSEPass());
  // Verify ONNX ops before lowering to Krnl.
  pm.addNestedPass<func::FuncOp>(onnx_mlir::createONNXPreKrnlVerifyPass());
  // Print statistics about ONNX ops if enabled.
  if (ONNXOpsStatFormat.length() > 0) {
    transform(ONNXOpsStatFormat.begin(), ONNXOpsStatFormat.end(),
        ONNXOpsStatFormat.begin(), ::toupper);
    bool printAsJSON = ONNXOpsStatFormat.compare("JSON") == 0;
    bool printAsTXT = ONNXOpsStatFormat.compare("TXT") == 0;
    if (printAsJSON || printAsTXT) {
      // TODO: we should write the output of this pass in a file but I was not
      // able to use raw_fd_ostream of a file without it crashing.
      pm.addNestedPass<func::FuncOp>(
          mlir::createPrintOpStatsPass(llvm::outs(), printAsJSON));
    } else {
      llvm::errs() << "Skip onnx-ops-stats: expected JSON or TXT format, got \""
                   << ONNXOpsStatFormat << "\"\n";
    }
  }

  // Store the op statistics in an attribute of ModuleOp.
  pm.addPass(onnx_mlir::createWriteOpStatsToModuleAttributePass());

  pm.addPass(onnx_mlir::createLowerToKrnlPass(/*enableTiling*/ optLevel >= 3,
      /*enableSIMD*/ optLevel >= 3 && !disableSimdOption, enableParallel,
      /*enableCollapse*/ enableParallel && !disableCollapse,
      /*enableFastMath*/ optLevel >= 3 && enableFastMathOption,
      /*opsToCall*/ opsForCall));
  // An additional pass of canonicalization is helpful because lowering
  // from ONNX dialect to Standard dialect exposes additional canonicalization
  // opportunities.
  pm.addPass(mlir::createCanonicalizerPass());
}

void addKrnlToAffinePasses(mlir::PassManager &pm) {
  pm.addNestedPass<func::FuncOp>(
      onnx_mlir::krnl::createConvertKrnlToAffinePass(enableParallel));
  // Eliminate locally-allocated memrefs that are only written to (e.g.
  // shape buffers from concat ops used for shape inference but not needed
  // at runtime).
  if (!disableEliminateWriteOnlyAlloc)
    pm.addNestedPass<func::FuncOp>(createEliminateWriteOnlyAllocPass());
}

void addONNXToLinalgPasses(mlir::PassManager &pm) {
  // Convert ONNX operations to Linalg dialect
  // Similar to addONNXToKrnlPasses for Krnl path
  // Note: This assumes addONNXToMLIRPasses has been called first to:
  //   - Replace ONNXReturnOp with func::ReturnOp (createStandardFuncReturnPass)
  //   - Clean dead code (createSymbolDCEPass)
  //   - Other preprocessing passes

  // Get linalg options from driver options
  extern std::string linalgOps;
  extern bool useLinalgPath;
  pm.addPass(onnx_mlir::createConvertONNXToLinalg(linalgOps, useLinalgPath));

  // Convert ONNXEntryPointOp to KrnlEntryPointOp
  // This MUST be done BEFORE bufferization because getSignature() needs
  // tensor types, not memref types. After bufferization, function signatures
  // are converted to memref types which cannot be properly serialized.
  // This uses the same ONNXEntryPointLowering pattern as the Krnl pipeline
  // to ensure consistent signature generation.
  struct ConvertONNXEntryPointToKrnlPass
      : public mlir::PassWrapper<ConvertONNXEntryPointToKrnlPass,
            mlir::OperationPass<mlir::ModuleOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(
        ConvertONNXEntryPointToKrnlPass)
    void runOnOperation() override {
      mlir::ModuleOp module = getOperation();
      mlir::MLIRContext *context = &getContext();
      mlir::RewritePatternSet patterns(context);

      // Use the existing ONNXEntryPointLowering pattern from
      // ConvertONNXToKrnl.cpp This ensures identical signature generation as
      // Krnl pipeline
      populateLoweringONNXEntryPointOpPattern(patterns, context);

      // Apply patterns greedily
      mlir::GreedyRewriteConfig config;
      if (failed(mlir::applyPatternsGreedily(
              module, std::move(patterns), config))) {
        signalPassFailure();
      }
    }
    StringRef getArgument() const override {
      return "convert-onnx-entry-point-to-krnl";
    }
    StringRef getDescription() const override {
      return "Convert onnx.EntryPoint to krnl.EntryPoint for entry point "
             "function generation (same as Krnl pipeline)";
    }
  };
  pm.addPass(std::make_unique<ConvertONNXEntryPointToKrnlPass>());

  // One-shot bufferization (Tensor → Memref)
  // This must be a module-level pass to handle function boundaries
  bufferization::OneShotBufferizePassOptions bufferizeOptions;
  bufferizeOptions.bufferizeFunctionBoundaries = true;
  // Allow operations without BufferizableOpInterface (e.g., ONNX ops that will
  // be handled by Krnl later)
  bufferizeOptions.allowUnknownOps = true;
  pm.addPass(bufferization::createOneShotBufferizePass(bufferizeOptions));

  // An additional pass of canonicalization is helpful after conversion
  pm.addPass(mlir::createCanonicalizerPass());
}

void addLinalgToAffinePasses(mlir::PassManager &pm) {
  // Convert Linalg operations to Affine/SCF loops
  // Similar to addKrnlToAffinePasses for Krnl path
  auto &funcPM = pm.nest<func::FuncOp>();

  // 1. Linalg → Loops (creates structured control-flow loops: affine.for,
  // scf.for)
  funcPM.addPass(mlir::createConvertLinalgToLoopsPass());

  // 2. Buffer management (MUST be before convert-scf-to-cf)
  // buildBufferDeallocationPipeline requires structured control-flow loops
  // which are created by convert-linalg-to-loops above
  // convert-scf-to-cf removes structured loops, so buffer management must come
  // first
  funcPM.addPass(bufferization::createBufferLoopHoistingPass());
  bufferization::BufferDeallocationPipelineOptions bufferDeallocOptions;
  mlir::bufferization::buildBufferDeallocationPipeline(
      funcPM, bufferDeallocOptions);
  // The ownership of the entry function inputs and outputs is managed by the
  // runtime. Remove the clones of returned inputs added by the pipeline above.
  funcPM.addPass(onnx_mlir::createEliminateEntryArgClonePass());
  funcPM.addPass(mlir::bufferization::createOptimizeAllocationLivenessPass());
  funcPM.addPass(mlir::createConvertBufferizationToMemRefPass());

  // 3. Lower to Affine/SCF (after buffer management)
  funcPM.addPass(mlir::createLowerAffinePass());
  funcPM.addPass(mlir::createSCFToControlFlowPass());
}

void addLinalgToLLVMPasses(mlir::PassManager &pm, std::string outputNameNoExt) {
  // Convert remaining operations to LLVM dialect
  // Similar to addKrnlToLLVMPasses for Krnl path
  // Note: onnx.EntryPoint is already converted to krnl.EntryPoint in
  // addONNXToLinalgPasses, so we can use createConvertKrnlToLLVMPass()
  // to generate runtime functions (omQueryEntryPoints, omInputSignature,
  // omOutputSignature, etc.)

  // This pass handles:
  // 1. Entry point preprocessing (PostfixEntrypointNames,
  // removeUnhandledParamAttrs)
  // 2. Runtime information collection (recordInputOutputMemRefTypes,
  //    hasSingleEntryPoint, determineOwnershipForOutputOMTensors)
  // 3. KrnlEntryPointOp → LLVM conversion (dynamic entry point functions,
  //    OMTensor conversion, accelerator initialization, signature recording)
  // 4. Runtime function generation (omQueryEntryPoints, omInputSignature,
  //    omOutputSignature, omCompilationInfo)
  // 5. Other features (constants file storage, C wrapper, .lrodata section)
  pm.addPass(krnl::createConvertKrnlToLLVMPass(verifyInputTensors,
      /*useLRODATA=*/(modelSize == ModelSize::large),
      /*storeConstantsToFile=*/storeConstantsToFile,
      constantsToFileSingleThreshold, constantsToFileTotalThreshold,
      omitCompileInfo, outputNameNoExt, enableParallel));
  pm.addPass(mlir::createReconcileUnrealizedCastsPass());
  pm.addPass(mlir::createCanonicalizerPass());
}

void addKrnlToLLVMPasses(
    mlir::OpPassManager &pm, std::string outputNameNoExt, bool enableCSE) {
  // Check if selective Linalg conversion is requested via --linalg-ops
  // This check is moved here to ensure all drivers share the same logic for
  // handling mixed IR (Linalg + ONNX operations) when lowering to LLVM
  extern std::string linalgOps;
  extern bool useLinalgPath;
  // Only enable selective Linalg if --linalg-ops is set and not "NONE"
  // "NONE" means no operations should be converted to Linalg
  bool useSelectiveLinalg =
      !linalgOps.empty() && linalgOps.find("NONE") == std::string::npos;

  // In mixed IR scenarios (useSelectiveLinalg = true), Linalg ops are already
  // converted to Affine. We need to handle both Linalg (via Affine) and Krnl
  // operations when lowering to LLVM. For Linalg path, we can use a simpler
  // pass sequence since Linalg ops are already converted to Affine/SCF.
  if (useLinalgPath || useSelectiveLinalg) {
    // Linalg path: Lower remaining operations to LLVM
    // Uses createConvertKrnlToLLVMPass() to generate runtime functions
    // since onnx.EntryPoint is already converted to krnl.EntryPoint
    // This is called either when --use-linalg-path is set, or when
    // --linalg-ops is specified for selective conversion
    // Note: onnx.EntryPoint is already converted to krnl.EntryPoint in
    // addONNXToLinalgPasses, so we can use createConvertKrnlToLLVMPass()
    // to generate runtime functions (omQueryEntryPoints, omInputSignature,
    // omOutputSignature, etc.)
    pm.addPass(krnl::createConvertKrnlToLLVMPass(verifyInputTensors,
        /*useLRODATA=*/(modelSize == ModelSize::large),
        /*storeConstantsToFile=*/storeConstantsToFile,
        constantsToFileSingleThreshold, constantsToFileTotalThreshold,
        omitCompileInfo, outputNameNoExt, enableParallel));
    pm.addPass(mlir::createReconcileUnrealizedCastsPass());
    pm.addPass(mlir::createCanonicalizerPass());
    return;
  }

  if (enableCSE)
    // Eliminate common sub-expressions before lowering to Krnl.
    // TODO: enable this by default when we make sure it works flawlessly.
    pm.addPass(mlir::createCSEPass());
  pm.addNestedPass<func::FuncOp>(mlir::createConvertVectorToSCFPass());
  pm.addPass(mlir::createLowerAffinePass());

  // Early introduction of omp causes problems with bufferization, delay for
  // now. May revise this decision later.

  // After affine is lowered, KrnlRegion for affine scope can be removed.
  pm.addNestedPass<func::FuncOp>(krnl::createLowerKrnlRegionPass());

  if (enableParallel) {
    // Pass to ensure that memory allocated by parallel loops stay inside the
    // parallel region (privatization of memory). Otherwise, all threads would
    // end up sharing the same temporary data. This pass works on affine
    // parallel operations, and must be executed (in presence of OMP
    // parallelism) before bufferization. In practical terms, this pass add
    // memref.alloca_scope inside each parallel for.
    pm.addPass(onnx_mlir::createProcessScfParallelPrivatePass());
    // No canonicalize passes are allowed between that pass above and the buffer
    // management passes.
  }

  // Hoist allocations out of loop nests to avoid stack overflow.
  pm.addPass(bufferization::createBufferLoopHoistingPass());

  // Use MLIR buffer deallocation pass to emit buffer deallocs.
  // Currently this has to be done *after* lowering the affine dialect because
  // operations in that dialect do not conform to the requirements explained
  // in https://mlir.llvm.org/docs/BufferDeallocationInternals.
  bufferization::BufferDeallocationPipelineOptions bufferDeallocOptions;
  mlir::bufferization::buildBufferDeallocationPipeline(
      pm, bufferDeallocOptions);
  // The ownership of the entry function inputs and outputs is managed by the
  // runtime. Remove the clones of returned inputs added by the pipeline above.
  pm.addNestedPass<func::FuncOp>(onnx_mlir::createEliminateEntryArgClonePass());
  // This pass is necessary to move deallocation after the last user.
  pm.addPass(mlir::bufferization::createOptimizeAllocationLivenessPass());
  pm.addPass(mlir::createConvertBufferizationToMemRefPass());

  // Late introduction of OpenMP, after bufferization.
  if (enableParallel) {
    // Cannot have canonicalization before OpenMP... have seen loop disappear.
    pm.addPass(mlir::createConvertSCFToOpenMPPass());
    //  The alloca_scope ops are somewhat fragile; canonicalize remove them when
    //  redundant, which helps reliability of the compilation of these ops.
    pm.addPass(mlir::createCanonicalizerPass());
    pm.addPass(onnx_mlir::createProcessKrnlParallelClausePass());
    pm.addPass(onnx_mlir::createBufferOMPLoopHoistingPass());
    // Must run after the hoisting pass, which adds the deallocs after the
    // wsloops, and be the last pass that touches omp.parallel bodies: an op
    // added later between a nowait wsloop and the end of its region would
    // run without the barrier.
    if (!disableOMPNowait)
      pm.addPass(onnx_mlir::createOMPWsloopNowaitPass());
  }

  // The pass below is needed for subview and collapseShape.. Unfortunately,
  // MLIR supports only collapse for scalar loaded by scalar memory at this
  // time. Uncomment if subview/collapse are used.
  // pm.addNestedPass<func::FuncOp>(krnl::createConvertSeqToMemrefPass());

  pm.addPass(mlir::memref::createFoldMemRefAliasOpsPass());
  // This pass is required on s390x targets to ensure all vector operations
  // are properly lowered to LLVM dialect. (e.g., vector.to_elements)
  pm.addPass(mlir::createConvertVectorToLLVMPass());

  if (profileIR != onnx_mlir::ProfileIRs::None ||
      profileIRWithSig != onnx_mlir::ProfileIRs::None)
    pm.addNestedPass<func::FuncOp>(onnx_mlir::createInstrumentCleanupPass());

  if (enableBoundCheck)
    pm.addPass(mlir::createGenerateRuntimeVerificationPass());

  pm.addPass(krnl::createConvertKrnlToLLVMPass(verifyInputTensors,
      /*useLRODATA=*/(modelSize == ModelSize::large),
      /*storeConstantsToFile=*/storeConstantsToFile,
      constantsToFileSingleThreshold, constantsToFileTotalThreshold,
      omitCompileInfo, outputNameNoExt, enableParallel));
  pm.addPass(mlir::createReconcileUnrealizedCastsPass());
  pm.addPass(mlir::createCanonicalizerPass());
  if (enableDebugInfo)
    pm.addPass(mlir::LLVM::createDIScopeForLLVMFuncOpPass());
}

InputIRLevelType determineInputIRLevel(mlir::OwningOpRef<ModuleOp> &module) {
  Operation *moduleOp = module->getOperation();

  // Collect dialect namespaces.
  llvm::SmallDenseSet<StringRef> dialectNamespace;
  moduleOp->walk([&](mlir::Operation *op) {
    dialectNamespace.insert(op->getDialect()->getNamespace());
  });

  // If there are ONNX ops, the input level is ONNX.
  bool hasONNXOps = llvm::any_of(dialectNamespace,
      [&](StringRef ns) { return (ns == ONNXDialect::getDialectNamespace()); });
  if (hasONNXOps)
    return ONNXLevel;

  // If there are Krnl ops, the input level is MLIR.
  bool hasKrnlOps = llvm::any_of(dialectNamespace,
      [&](StringRef ns) { return (ns == KrnlDialect::getDialectNamespace()); });
  if (hasKrnlOps)
    return MLIRLevel;

  // Otherwise, set to the lowest level, LLVMLevel.
  return LLVMLevel;
}

void addPasses(mlir::OwningOpRef<ModuleOp> &module, mlir::PassManager &pm,
    EmissionTargetType emissionTarget, std::string outputNameNoExt) {
  InputIRLevelType inputIRLevel = determineInputIRLevel(module);

  // Check if selective Linalg conversion is requested via --linalg-ops
  extern std::string linalgOps;
  // Only enable selective Linalg if --linalg-ops is set and not "NONE"
  // "NONE" means no operations should be converted to Linalg, so we should
  // use the Krnl path instead
  bool useSelectiveLinalg =
      !linalgOps.empty() && linalgOps.find("NONE") == std::string::npos;

  // Step 1: Convert ONNX to intermediate representation (Krnl or Linalg)
  if (inputIRLevel <= ONNXLevel) {

    // Always call addONNXToMLIRPasses first for preprocessing (ONNXReturnOp ->
    // func::ReturnOp, etc.) This is needed for both Krnl and Linalg paths
    // The function now handles the shouldCallONNXToMLIR check internally and
    // automatically calls addONNXToLinalgPasses if needed.
    // CPU can handle fast matmul with any broadcast patterns.
    addONNXToMLIRPasses(pm, /*target CPU*/ targetNoAccelerators());
  }

  // Step 2: Lower to Affine dialect (for EmitMLIR)
  if (emissionTarget >= EmitMLIR) {
    if (inputIRLevel <= ONNXLevel) {
      // Convert ONNX to Krnl (and Linalg to Affine if needed)
      // The function now handles both Linalg and ONNX operations in mixed IR
      // scenarios, automatically calling addLinalgToAffinePasses if needed
      addONNXToKrnlPasses(
          pm, OptimizationLevel, /*enableCSE*/ true, ONNXOpStats);
    }
    // For Krnl path: Lower Krnl to Affine (when input is already at MLIR level)
    if (inputIRLevel <= MLIRLevel && !useLinalgPath && !useSelectiveLinalg) {
      addKrnlToAffinePasses(pm);
    }
  }

  // Step 3: Lower to LLVM dialect (for EmitLLVMIR)
  if (emissionTarget >= EmitLLVMIR) {
    // Lower to LLVM (handles both Linalg and Krnl operations in mixed IR)
    // The function now handles both Linalg and Krnl operations, automatically
    // calling addLinalgToLLVMPasses if needed
    if (inputIRLevel <= LLVMLevel)
      addKrnlToLLVMPasses(pm, outputNameNoExt, /*enableCSE=*/true);
  }
}

} // namespace onnx_mlir
