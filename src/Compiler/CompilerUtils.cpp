/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===-------------------------- CompilerUtils.cpp -------------------------===//
//
// Copyright 2019-2026 The IBM Research Authors.
//
// =============================================================================
//
// Functions for adding passes and processing input files.
//
//===----------------------------------------------------------------------===//

#include "CompilerUtils.hpp"

#include <ctime>
#include <fstream>
#include <iostream>
#include <memory>
#include <regex>

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/FileUtilities.h"
#include "mlir/Support/Timing.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Export.h"
#include "llvm/Bitcode/BitcodeWriter.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/GlobalValue.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/FileUtilities.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Program.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/ToolOutputFile.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Target/TargetMachine.h"

#include "llvm/Support/FileSystem.h"

#include "src/Accelerators/Accelerator.hpp"
#include "src/Builder/FrontendDialectTransformer.hpp"
#include "src/Builder/ModelInputShaper.hpp"
#include "src/Compiler/CommandUtils.hpp"
#include "src/Compiler/CompilerDialects.hpp"
#include "src/Compiler/CompilerOptions.hpp"
#include "src/Compiler/CompilerPasses.hpp"
#include "src/Compiler/HeapReporter.hpp"
#include "src/Runtime/OMOMPRuntimeLoader.h"
#include "src/Version/Version.hpp"

using namespace mlir;
using namespace onnx_mlir;

mlir::DefaultTimingManager timingManager;
mlir::TimingScope rootTimingScope;
namespace onnx_mlir {

// Values to report the current phase of compilation.
uint64_t CURRENT_COMPILE_PHASE = 1;
uint64_t TOTAL_COMPILE_PHASE = 0;
static DiagnosticEngine::HandlerID diagnosticHandlerID = 0;

// Make a function that forces preserving all files using the runtime arguments
// and/or the overridePreserveFiles enum.
enum class KeepFilesOfType { All, MLIR, LLVMIR, Bitcode, Object, None };

// Value below override at compile time by effectively setting the requested
// flags.
static constexpr KeepFilesOfType overridePreserveFiles = KeepFilesOfType::None;

// Get optimization level from onnx-mlir only when it is not specified
std::string getOptimizationLevelUniqueOption(
    std::vector<std::vector<std::string>> specialOptionsList) {
  if (std::any_of(specialOptionsList.begin(), specialOptionsList.end(),
          [](std::vector<std::string> specialOptions) {
            if (std::any_of(specialOptions.begin(), specialOptions.end(),
                    [](std::string str) {
                      std::regex optimization("^-O[0-9]");
                      std::smatch m;
                      return std::regex_match(str, m, optimization);
                    })) // End of one options
              return true;
            else
              return false;
          }))
    return std::string();
  else
    return getOptimizationLevelOption();
}

static bool keepFiles(KeepFilesOfType preserve) {
  // When wanting to preserve all files, do it regardless of isBitcode.
  if (overridePreserveFiles == KeepFilesOfType::All)
    return true;
  // When file is bitcode, check the runtime flag preserveBitcode.
  switch (preserve) {
  case KeepFilesOfType::Bitcode:
    return overridePreserveFiles == KeepFilesOfType::Bitcode || preserveBitcode;
  case KeepFilesOfType::LLVMIR:
    return overridePreserveFiles == KeepFilesOfType::LLVMIR || preserveLLVMIR;
  case KeepFilesOfType::MLIR:
    return overridePreserveFiles == KeepFilesOfType::MLIR || preserveMLIR;
  case KeepFilesOfType::Object:
    // Currently no option, enable using the overridePreserveFiles enum.
    return overridePreserveFiles == KeepFilesOfType::Object;
  default:
    // All, None should not be used in the parameter
    llvm_unreachable("illegal KeepFilesOfType enum value");
  }
  return false;
}

void showCompilePhase(std::string msg) {
  time_t rawTime = 0;
  struct tm *timeInfo;
  char buffer[80];
  // Remember first time.
  static time_t firstRawTime;
  static bool hasFirstRawTime = false;

  // Get current date.
  std::string currentTime("");
  if (time(&rawTime) == -1 || (timeInfo = localtime(&rawTime)) == NULL ||
      (strftime(buffer, 80, "%c", timeInfo)) == 0) {
    currentTime = "Error obtaining current time";
  } else {
    currentTime = buffer;
  }

  // Compute time difference in seconds.
  int diff = 0;
  if (hasFirstRawTime) {
    diff = difftime(rawTime, firstRawTime);
  } else {
    firstRawTime = rawTime;
    hasFirstRawTime = true;
  }
  llvm::outs() << "[" << CURRENT_COMPILE_PHASE++ << "/" << TOTAL_COMPILE_PHASE
               << "] " << currentTime << " (" << diff << "s) " << msg << "\n";
  // Flush so that if there are errors, we know where it came from.
  llvm::outs().flush();

  // Reset current phase.
  if (CURRENT_COMPILE_PHASE > TOTAL_COMPILE_PHASE) {
    CURRENT_COMPILE_PHASE = 1;
    hasFirstRawTime = false;
  }
}

} // namespace onnx_mlir

namespace onnx_mlir {
// =============================================================================
// Methods for compiling and file processing.

static void loadMLIR(std::string inputFilename, mlir::MLIRContext &context,
    mlir::OwningOpRef<ModuleOp> &module) {
  // Handle '.mlir' input to the ONNX-MLIR frontend.
  // The mlir format indicates that one or more of the supported
  // representations are used in the file.
  std::string errorMessage;
  auto input = openInputFile(inputFilename, &errorMessage);
  if (!input) {
    llvm::errs() << errorMessage << "\n";
    exit(1);
  }

  // Parse the input mlir.
  llvm::SourceMgr sourceMgr;
  SourceMgrDiagnosticHandler sourceMgrHandler(sourceMgr, &context);
  sourceMgr.AddNewSourceBuffer(std::move(input), llvm::SMLoc());
  module = mlir::parseSourceFile<ModuleOp>(sourceMgr, &context);
  if (!module) {
    llvm::errs() << "Error can't load file " << inputFilename << "\n";
    exit(1);
  }

  // Set shape information if required.
  // Only set shape if the module has a single function.
  uint64_t numOfFuncOp = 0;
  func::FuncOp funcOp;
  module->walk([&](func::FuncOp f) {
    funcOp = f;
    numOfFuncOp++;
  });
  if ((numOfFuncOp == 1) && (!shapeInformation.empty())) {
    ModelInputShaper modelInputShaper_;
    modelInputShaper_.setShapeInformation(shapeInformation);
    auto funcType = mlir::dyn_cast<FunctionType>(funcOp.getFunctionType());
    ArrayRef<Type> argTypes = funcType.getInputs();
    SmallVector<Type, 4> newArgTypes;
    for (uint64_t i = 0; i < argTypes.size(); ++i) {
      Type argTy = argTypes[i];
      // Get user's shape information.
      argTy = modelInputShaper_.reshape(i, argTy);
      // Update the arguments.
      funcOp.getBody().back().getArgument(i).setType(argTy);
      newArgTypes.emplace_back(argTy);
    }
    // Update the function type.
    FunctionType newType =
        FunctionType::get(&context, newArgTypes, funcType.getResults());
    funcOp.setType(newType);
  }
}

// Tailor LLVMIR to add features that cannot be done with MLIR LLVMIR.
static void tailorLLVMIR(llvm::Module &llvmModule) {
  llvm::LLVMContext &ctx = llvmModule.getContext();
  // Emit metadata "zos_le_char_mode" for z/OS. Use EBCDIC codepage by default.
  if (llvm::Triple(getTargetTripleOption()).isOSzOS()) {
    StringRef charModeKey = "zos_le_char_mode";
    if (!llvmModule.getModuleFlag(charModeKey)) {
      auto val = llvm::MDString::get(ctx, "ebcdic");
      llvmModule.addModuleFlag(llvm::Module::Error, charModeKey, val);
    }
  }

  // Emit the onnx-mlir version as llvm.ident metadata.
  llvm::NamedMDNode *identMetadata =
      llvmModule.getOrInsertNamedMetadata("llvm.ident");
  llvm::Metadata *identNode[] = {
      llvm::MDString::get(ctx, getOnnxMlirCommitVersion())};
  identMetadata->addOperand(llvm::MDNode::get(ctx, identNode));

#ifdef PRODUCT_VERSION_MAJOR
  int32_t ProductVersion = PRODUCT_VERSION_MAJOR;
  llvmModule.addModuleFlag(
      llvm::Module::Warning, "Product Major Version", ProductVersion);
#endif
#ifdef PRODUCT_VERSION_MINOR
  int32_t ProductRelease = PRODUCT_VERSION_MINOR;
  llvmModule.addModuleFlag(
      llvm::Module::Warning, "Product Minor Version", ProductRelease);
#endif
#ifdef PRODUCT_VERSION_PATCH
  int32_t ProductPatch = PRODUCT_VERSION_PATCH;
  llvmModule.addModuleFlag(
      llvm::Module::Warning, "Product Patchlevel", ProductPatch);
#endif
#ifdef PRODUCT_ID
  llvmModule.addModuleFlag(llvm::Module::Warning, "Product Id",
      llvm::MDString::get(ctx, PRODUCT_ID));
#endif

  // Annotate functions to be accessible from DLL on Windows.
#ifdef _WIN32
  SmallVector<StringRef, 4> exportedFuncs;
  std::string tag = "";
  assert(!modelTag.empty() && "Model tag was not set");
  if (!StringRef(modelTag).equals_insensitive("NONE"))
    tag = "_" + modelTag;
  // Signature functions.
  exportedFuncs.emplace_back(StringRef("omInputSignature"));
  exportedFuncs.emplace_back(StringRef("omOutputSignature"));
  exportedFuncs.emplace_back(StringRef("omQueryEntryPoints"));
  exportedFuncs.emplace_back(StringRef("omCompilationInfo"));
  if (!tag.empty()) {
    exportedFuncs.emplace_back(StringRef("omInputSignature" + tag));
    exportedFuncs.emplace_back(StringRef("omOutputSignature" + tag));
    exportedFuncs.emplace_back(StringRef("omQueryEntryPoints" + tag));
    exportedFuncs.emplace_back(StringRef("omCompilationInfo" + tag));
  }
  // Entry point fuctions.
  if (llvm::GlobalVariable *GV =
          llvmModule.getNamedGlobal(StringRef("_entry_point_arrays" + tag))) {
    if (GV->isConstant() && GV->hasDefinitiveInitializer()) {
      llvm::Constant *initializer = GV->getInitializer();
      llvm::ArrayType *AT =
          mlir::dyn_cast<llvm::ArrayType>(initializer->getType());
      for (uint64_t i = 0; i < AT->getNumElements() - 1; ++i) {
        llvm::GlobalVariable *entryGV = llvmModule.getNamedGlobal(
            StringRef("_entry_point_" + std::to_string(i) + tag));
        if (entryGV->isConstant()) {
          llvm::ConstantDataSequential *entry =
              mlir::dyn_cast<llvm::ConstantDataSequential>(
                  entryGV->getInitializer());
          exportedFuncs.emplace_back(entry->getAsCString());
        }
      }
    }
  }
  for (StringRef funcName : exportedFuncs)
    if (llvm::GlobalValue *GV = llvmModule.getNamedValue(funcName)) {
      GV->setDSOLocal(true);
      GV->setDLLStorageClass(llvm::GlobalValue::DLLExportStorageClass);
    }
#endif
}

// Write LLVM optimized bitcode.
// Returns 0 on success, error code on failure.
static int genLLVMBitcode(const mlir::OwningOpRef<ModuleOp> &module,
    std::string outputNameNoExt, std::string optimizedBitcodeNameWithExt) {
  std::string msg =
      "Translating MLIR Module to LLVM and Generating LLVM Optimized Bitcode";
  showCompilePhase(msg);
  auto llvmTiming = rootTimingScope.nest("[onnx-mlir] " + msg);
  std::error_code error;

  // Write bitcode to a file.
  std::string unoptimizedBitcodeNameWithExt =
      outputNameNoExt + ".unoptimized.bc";
  llvm::FileRemover unoptimizedBitcodeRemover(
      unoptimizedBitcodeNameWithExt, !keepFiles(KeepFilesOfType::Bitcode));

  // outputNameNoExt might contain a directory, which must exist.
  // Otherwise, a "No such file or directory" error will be returned.
  llvm::raw_fd_ostream moduleBitcodeStream(
      unoptimizedBitcodeNameWithExt, error, llvm::sys::fs::OF_None);
  if (error) {
    llvm::errs() << unoptimizedBitcodeNameWithExt << ": " << error.message()
                 << "\n";
    return InvalidTemporaryFileAccess;
  }

  // In the LLVM translation, we get some warnings, so disable in non-verbose
  // mode.
  if (diagnosticHandlerID && !VerboseOutput) {
    module.get().getContext()->getDiagEngine().eraseHandler(
        diagnosticHandlerID);
  }
  llvm::LLVMContext llvmContext;
  mlir::registerBuiltinDialectTranslation(*(module.get().getContext()));
  mlir::registerLLVMDialectTranslation(*(module.get().getContext()));
  std::unique_ptr<llvm::Module> llvmModule =
      mlir::translateModuleToLLVMIR(*module, llvmContext);
  if (!llvmModule) {
    llvm::errs() << "Failed to translate module to LLVMIR.\n";
    return CompilerFailureInMLIRToLLVM;
  }

  // Tailor LLVMIR to add features that cannot be done with MLIR LLVMIR.
  tailorLLVMIR(*llvmModule);

  // Write LLVMIR to a file.
  if (keepFiles(KeepFilesOfType::LLVMIR)) {
    std::string llvmirNameWithExt = outputNameNoExt + ".ll";
    llvm::FileRemover llvmirRemover(
        llvmirNameWithExt, !keepFiles(KeepFilesOfType::LLVMIR));
    llvm::raw_fd_ostream moduleLLVMIRStream(
        llvmirNameWithExt, error, llvm::sys::fs::OF_None);
    if (error) {
      llvm::errs() << llvmirNameWithExt << ": " << error.message() << "\n";
      return InvalidTemporaryFileAccess;
    }
    llvmModule->print(moduleLLVMIRStream, nullptr);
    moduleLLVMIRStream.flush();
  }

  // Write unoptimized bitcode to a file.
  llvm::WriteBitcodeToFile(*llvmModule, moduleBitcodeStream);
  moduleBitcodeStream.flush();

  // Use the LLVM's 'opt' command to optimize the bitcode.
  std::string optPath = getToolPath("opt");
  setXoptOption({"--code-model", modelSizeStr[modelSize]});
  int rc;
  try {
    Command optBitcode(/*exePath=*/optPath, VerboseOutput);
    rc = optBitcode
             .appendStr(getOptimizationLevelUniqueOption(
                 {getLLVMOptions(), getXoptOption()}))
             .appendStr(getTargetTripleOption())
             .appendStr(getTargetArchOption(/*forLLVM toolchain*/ true))
             .appendStr(getTargetCPUOption(/*forLLVM*/ true))
             .appendList(getXoptOption())
             .appendList(getLLVMOptions())
             .appendList({"-o", optimizedBitcodeNameWithExt})
             .appendStr(unoptimizedBitcodeNameWithExt)
             .exec();
  } catch (const onnx_mlir::CommandException &error) {
    if (VerboseOutput) {
      std::string errorMessage = error.what();
      fprintf(stderr, "Return message from command exception (opt): %s\n",
          errorMessage.c_str());
    }
    rc = 1; // Failure.
  }
  return rc != 0 ? CompilerFailureInLLVMOpt : CompilerSuccess;
}

// Compile LLVM bitcode to object file.
// Return 0 on success, error code on failure.
static int genModelObject(
    std::string bitcodeNameWithExt, std::string &modelObjNameWithExt) {
  std::string msg = "Generating Object from LLVM Bitcode";
  showCompilePhase(msg);
  auto objectTiming = rootTimingScope.nest("[onnx-mlir] " + msg);
  std::string llcPath = getToolPath("llc");
  setXllcOption({"--code-model", modelSizeStr[modelSize]});
  int rc;
  try {
    Command llvmToObj(/*exePath=*/llcPath, VerboseOutput);
    rc = llvmToObj
             .appendStr(getOptimizationLevelUniqueOption(
                 {getLLVMOptions(), getXllcOption()}))
             .appendStr(getTargetTripleOption())
             .appendStr(getTargetArchOption(/*LLVM toolchain*/ true))
             .appendStr(getTargetCPUOption(/*LLVM*/ true))
             .appendList(getXllcOption())
             .appendList(getLLVMOptions())
             .appendStr("-filetype=obj")
             .appendStr("-relocation-model=pic")
             .appendList({"-o", modelObjNameWithExt})
             .appendStr(bitcodeNameWithExt)
             .exec();
  } catch (const onnx_mlir::CommandException &error) {
    if (VerboseOutput) {
      std::string errorMessage = error.what();
      fprintf(stderr, "Return message from command exception (lc): %s\n",
          errorMessage.c_str());
    }
    rc = 1; // Failure.
  }
  return rc != 0 ? CompilerFailureInLLVMToObj : CompilerSuccess;
}

// Return 0 on success, error code on failure.
static int genJniObject(const mlir::OwningOpRef<ModuleOp> &module,
    std::string jniSharedLibPath, std::string jniObjPath) {
  std::string msg = "Generating JNI Object";
  showCompilePhase(msg);
  auto jniTiming = rootTimingScope.nest("[onnx-mlir] " + msg);
  int rc;
  try {
    Command ar(/*exePath=*/getToolPath("ar", true), VerboseOutput);
    rc = ar.appendStr("x")
             // old version of ar does not support --output so comment out
             // for now and use the optional wdir for exec() to get around
             // the problem.
             //.appendStr("--output")
             //.appendStr(llvm::sys::path::parent_path(jniObjPath).str())
             .appendStr(jniSharedLibPath)
             .appendStr(llvm::sys::path::filename(jniObjPath).str())
             .exec(llvm::sys::path::parent_path(jniObjPath).str());
  } catch (const onnx_mlir::CommandException &error) {
    if (VerboseOutput) {
      std::string errorMessage = error.what();
      fprintf(stderr, "Return message from command exception (ar): %s\n",
          errorMessage.c_str());
    }
    rc = 1; // Failure.
  }
  return rc != 0 ? CompilerFailureInGenJniObj : CompilerSuccess;
}

// Path of the shared OpenMP runtime (libomp.so/.dylib, OM_OMP_RUNTIME_NAME,
// in the library directory's OM_OMP_RUNTIME_SUBDIR) that a model links, or ""
// for the static form: with --omp-runtime=static, or when the shared runtime
// is not there (e.g. a package that ships only libompruntime.a), with a
// warning.
static std::string sharedOMPRuntimePath() {
  if (ompRuntime != OMPRuntimeShared)
    return "";
  static const std::string path = [] {
    llvm::SmallString<256> lib(getLibraryPath());
    llvm::sys::path::append(lib, OM_OMP_RUNTIME_SUBDIR, OM_OMP_RUNTIME_NAME);
    if (llvm::sys::fs::exists(lib))
      return lib.str().str();
    llvm::errs() << "warning: " << lib
                 << " not found, embedding the static OpenMP runtime "
                    "instead (as with --omp-runtime=static)\n";
    return std::string();
  }();
  return path;
}

// Whether the model being compiled depends on the shared OpenMP runtime: it
// links the OpenMP runtime (added by --parallel, or by NNPA when onnx-mlir is
// built with ZDNNX_WITH_OMP) in its shared form.
static bool modelNeedsSharedOMPRuntime() {
  return llvm::is_contained(getCompilerConfig(CCM_SHARED_LIB_DEPS),
             OM_OMP_RUNTIME_LIB_TOKEN) &&
         !sharedOMPRuntimePath().empty();
}

// Link argument for the OpenMP runtime, needed by models compiled with
// --parallel and by zDNNx with ZDNNX_WITH_OMP (OM_OMP_RUNTIME_LIB_TOKEN in the
// compiler config's libraries). Both forms are in the library directory, the
// shared onnx-mlir/libomp.so/.dylib and libompruntime.a; --omp-runtime selects
// which one the model uses. May add to sharedLibOpts.
static std::string ompRuntimeLinkArg(std::vector<std::string> &sharedLibOpts) {
  std::string sharedPath = sharedOMPRuntimePath();
  if (!sharedPath.empty()) {
    // Shared: the model depends on libomp.so, which the runtimes
    // (ExecutionSession, RunONNXLib, OMModel.java) load before the model, so
    // that all models in a process share one copy, or reuse a libomp another
    // library already loaded (see OMOMPRuntimeLoader.c). Linked by full path,
    // so that no other libomp in the linker's search path is picked; the
    // model records only its soname (Linux) or install name (macOS). A JNI
    // model's jar carries the runtime (see genJniJar).
#if defined(__linux__)
    // Bind all symbols at load time, so that a runtime lacking an entry point
    // the model needs fails at dlopen with a message, instead of killing the
    // process at the first call.
    sharedLibOpts.emplace_back("-Wl,-z,now");
#endif
    return sharedPath;
  }
  // Static: libompruntime.a (a static libomp) is embedded in the model. Keep
  // its symbols private to the model, so that the model's OpenMP code always
  // calls its own copy, even when the process has loaded another OpenMP
  // runtime (e.g. PyTorch's libomp on macOS, or another model's copy). If the
  // model exports them, the dynamic loader may bind the model's calls to the
  // other copy: on macOS, dyld merges libomp's weak C++ template symbols
  // across images, and the model crashes at its first parallel region with
  // more than one thread. Name the archive explicitly, so that no shared
  // library of the same name is picked.
#if defined(__APPLE__)
  llvm::SmallString<256> archive(getLibraryPath());
  llvm::sys::path::append(archive, "libompruntime.a");
  return "-Wl,-load_hidden," + archive.str().str();
#elif defined(__linux__)
  sharedLibOpts.emplace_back("-Wl,--exclude-libs,libompruntime.a");
  return "-l:libompruntime.a";
#else
  return "-lompruntime";
#endif
}

// Link everything into a shared object.
// Return 0 on success, error code on failure.
static int genSharedLib(std::string sharedLibNameWithExt,
    std::vector<std::string> opts, std::vector<std::string> objs,
    std::vector<std::string> libs, std::vector<std::string> libDirs) {
  std::string msg = "Linking and Generating the Output Shared Library";
  showCompilePhase(msg);
  auto sharedLibTiming = rootTimingScope.nest("[onnx-mlir] " + msg);
#ifdef _WIN32
  std::vector<std::string> outputOpt = {"/Fe:" + sharedLibNameWithExt};
  // link has to be before libpath since they need to be passed through to the
  // linker
  std::vector<std::string> sharedLibOpts = {"/LD", "/link", "/NOLOGO"};

  llvm::for_each(libs, [](std::string &lib) { lib = lib + ".lib"; });
  llvm::for_each(libDirs,
      [](std::string &libDir) { libDir = "/libpath:\"" + libDir + "\""; });
#else
  std::vector<std::string> outputOpt = {"-o", sharedLibNameWithExt};
  std::vector<std::string> sharedLibOpts = {"-shared", "-fPIC"};
  // `-g` here is what makes macOS ld write the N_OSO debugmap entries
  // dsymutil follows, and what makes Linux ld preserve DWARF in the
  // .so. We enable it whenever the IR carries debug info we want to
  // surface — either an explicit --enable-debug-info, or any of the
  // --profile-ir flavors (KrnlInstrument lowering attaches synthetic
  // DISubprograms whose DWARF emission depends on this).
  if (enableDebugInfo || profileIR != onnx_mlir::ProfileIRs::None ||
      profileIRWithSig != onnx_mlir::ProfileIRs::None)
    sharedLibOpts.emplace_back("-g");
  for (std::string &lib : libs)
    lib = (lib == OM_OMP_RUNTIME_LIB_TOKEN) ? ompRuntimeLinkArg(sharedLibOpts)
                                            : "-l" + lib;
  llvm::for_each(libDirs, [](std::string &libDir) { libDir = "-L" + libDir; });
#ifdef __s390x__
  llvm::SmallString<64> lds;
  if (modelSize == ModelSize::large) {
    if (auto ec =
            llvm::sys::fs::createTemporaryFile("s390x-lrodata", "ld", lds)) {
      llvm::errs() << ec.message() << "\n";
      return CompilerFailureInObjToLib;
    }

    std::string ldScript = std::string(lds);
    std::ofstream ofs(ldScript);
    ofs << getToolPath("lrodataScript", true);
    ofs.close();
    sharedLibOpts.push_back("-Wl,-T," + ldScript);
  }
  llvm::FileRemover ldsRemover(lds);
#endif
#endif
  int rc;
  try {
    Command link(getToolPath("cxx", true), VerboseOutput);
    rc = link.appendList(opts)
             .appendList(objs)
             .appendList(outputOpt)
             .appendList(sharedLibOpts)
             .appendList(libDirs)
             .appendList(libs)
             .exec();
  } catch (const onnx_mlir::CommandException &error) {
    if (VerboseOutput) {
      std::string errorMessage = error.what();
      fprintf(stderr, "Return message from command exception (cxx): %s\n",
          errorMessage.c_str());
    }
    rc = 1; // Failure.
  }
  if (rc != 0)
    return CompilerFailureInObjToLib;
#ifdef __APPLE__
  // On macOS, run dsymutil to generate .dSYM with debug info.
  try {
    Command dsym(/*exePath=*/"dsymutil", VerboseOutput);
    dsym.appendStr(sharedLibNameWithExt).exec();
  } catch (const onnx_mlir::CommandException &error) {
    if (Verbose) {
      std::string errorMessage = error.what();
      fprintf(stderr, "Return message from command exception (dsymutil): %s\n",
          errorMessage.c_str());
    }
    // dsymutil failure is non-fatal; continue without debug symbols.
  }
#endif
  return CompilerSuccess;
}

// Create jar containing java runtime and model shared library (which includes
// jni runtime).
// Return 0 on success, error code on failure.
static int genJniJar(const mlir::OwningOpRef<ModuleOp> &module,
    std::string modelSharedLibPath, std::string modelJniJarPath) {
  std::string msg = "Creating JNI Jar";
  showCompilePhase(msg);
  auto jniJarTiming = rootTimingScope.nest("[onnx-mlir] " + msg);
  llvm::SmallString<8> libraryPath(getLibraryPath());
  llvm::sys::path::append(libraryPath, "javaruntime.jar");
  std::string javaRuntimeJarPath = llvm::StringRef(libraryPath).str();

  // Copy javaruntime.jar to model jar.
  llvm::sys::fs::copy_file(javaRuntimeJarPath, modelJniJarPath);
  if (VerboseOutput)
    llvm::outs() << "cp " << javaRuntimeJarPath << " " << modelJniJarPath
                 << "\n";

  // Add shared library to model jar.
  int rc;
  try {
    Command jar(getToolPath("jar", true), VerboseOutput);
    jar.appendStr("uf")
        .appendStr(modelJniJarPath)
        .appendStr("-C")
        .appendStr(llvm::sys::path::parent_path(modelSharedLibPath).str())
        .appendStr(llvm::sys::path::filename(modelSharedLibPath).str());
#if defined(__linux__) || defined(__APPLE__)
    // A model linked with the shared OpenMP runtime needs libomp.so (with
    // --parallel, or for zDNNx with ZDNNX_WITH_OMP): the jar carries it, with
    // the small JNI library that OMModel.java uses to load it before the
    // model (unless a copy is already loaded, e.g. for another model).
    // Both go at the top of the jar, where OMModel.java extracts them.
    if (modelNeedsSharedOMPRuntime()) {
      llvm::SmallString<256> ompDir(getLibraryPath());
      llvm::sys::path::append(ompDir, OM_OMP_RUNTIME_SUBDIR);
      jar.appendStr("-C")
          .appendStr(ompDir.str().str())
          .appendStr(OM_OMP_RUNTIME_NAME);
      jar.appendStr("-C")
          .appendStr(getLibraryPath())
          .appendStr(std::string("libompruntimeloader") + OM_SHARED_LIB_EXT);
    }
#endif
    rc = jar.exec();
  } catch (const onnx_mlir::CommandException &error) {
    if (VerboseOutput) {
      std::string errorMessage = error.what();
      fprintf(stderr, "Return message from command exception (jar): %s\n",
          errorMessage.c_str());
    }
    rc = 1; // Failure.
  }
  return rc != 0 ? CompilerFailureInGenJni : CompilerSuccess;
}

// Return 0 on success, error code on failure
static int compileModuleToObject(const mlir::OwningOpRef<ModuleOp> &module,
    std::string outputNameWithoutExt, std::string &objectNameWithExt) {
  std::string bitcodeNameWithExt = outputNameWithoutExt + ".bc";
  int rc = genLLVMBitcode(module, outputNameWithoutExt, bitcodeNameWithExt);
  if (rc != CompilerSuccess)
    return rc;
  llvm::FileRemover bitcodeRemover(
      bitcodeNameWithExt, !keepFiles(KeepFilesOfType::Bitcode));
  objectNameWithExt = getTargetFilename(outputNameWithoutExt, EmitObj);
  return genModelObject(bitcodeNameWithExt, objectNameWithExt);
}

// Return 0 on success, error code on failure
static int compileModuleToSharedLibrary(
    const mlir::OwningOpRef<ModuleOp> &module, std::string outputNameNoExt,
    std::string &libNameWithExt) {
  std::string modelObjNameWithExt;
  int rc = compileModuleToObject(module, outputNameNoExt, modelObjNameWithExt);
  if (rc != CompilerSuccess)
    return rc;
  llvm::FileRemover modelObjRemover(
      modelObjNameWithExt, !keepFiles(KeepFilesOfType::Object));
  libNameWithExt = getTargetFilename(outputNameNoExt, EmitLib);
  return genSharedLib(libNameWithExt, {}, {modelObjNameWithExt},
      getCompilerConfig(CCM_SHARED_LIB_DEPS),
      getCompilerConfig(CCM_SHARED_LIB_PATH_DEPS));
}

// Return 0 on success, error code on failure
static int compileModuleToJniJar(
    const mlir::OwningOpRef<ModuleOp> &module, std::string outputNameNoExt) {
  std::string modelObjNameWithExt;
  int rc = compileModuleToObject(module, outputNameNoExt, modelObjNameWithExt);
  if (rc != CompilerSuccess)
    return rc;
  llvm::FileRemover modelObjRemover(
      modelObjNameWithExt, !keepFiles(KeepFilesOfType::Object));

  StringRef outputDir = llvm::sys::path::parent_path(outputNameNoExt);
  if (outputDir.empty())
    outputDir = StringRef(".");

  std::string jniSharedLibPath = getLibraryPath() + "/libjniruntime.a";

  llvm::SmallString<8> jniObjDir(outputDir);
  llvm::sys::path::append(jniObjDir, "jnidummy.c.o");
  std::string jniObjPath = llvm::StringRef(jniObjDir).str();

  rc = genJniObject(module, jniSharedLibPath, jniObjPath);
  if (rc != CompilerSuccess)
    return rc;
  llvm::FileRemover jniObjRemover(
      jniObjPath, !keepFiles(KeepFilesOfType::Object));

  llvm::SmallString<8> jniLibDir(outputDir);
  llvm::sys::path::append(jniLibDir, "libmodel");
  std::string jniLibBase = llvm::StringRef(jniLibDir).str();

#if defined(__APPLE__) && defined(__clang__)
#define NOEXECSTACK                                                            \
  {}
#else
#define NOEXECSTACK                                                            \
  { "-z", "noexecstack" }
#endif
  std::string modelSharedLibPath = getTargetFilename(jniLibBase, EmitLib);
  rc = genSharedLib(modelSharedLibPath, NOEXECSTACK,
      {modelObjNameWithExt, jniObjPath}, getCompilerConfig(CCM_SHARED_LIB_DEPS),
      getCompilerConfig(CCM_SHARED_LIB_PATH_DEPS));
  if (rc != CompilerSuccess)
    return rc;
  llvm::FileRemover modelSharedLibRemover(
      modelSharedLibPath, !keepFiles(KeepFilesOfType::Object));

  std::string modelJniJarPath = getTargetFilename(outputNameNoExt, EmitJNI);
  return genJniJar(module, modelSharedLibPath, modelJniJarPath);
}

void loadDialects(mlir::MLIRContext &context) {
  context.appendDialectRegistry(registerDialects(maccel));
  context.loadAllAvailableDialects();
}

namespace {
std::string dirName(StringRef inputFilename) {
  llvm::SmallVector<char> path(inputFilename.begin(), inputFilename.end());
  llvm::sys::path::remove_filename(path);
  return std::string(path.data(), path.size());
}

// TODO: Remove after onnx 1.21.0 update (see
// https://github.com/onnx/onnx-mlir/issues/3455).
// Check if a file is a hardlink. Hardlinks are detected by checking if the
// file has more than one link (link count > 1). This mitigates path traversal
// attacks (CVE-2026-34446) where a hardlink to a sensitive file bypasses
// symlink checks because it appears as a regular file.
bool isHardlink(StringRef filepath) {
  llvm::sys::fs::file_status fileStat;
  if (llvm::sys::fs::status(filepath, fileStat))
    return false; // Cannot stat file; let later code handle the error.
  return fileStat.getLinkCount() > 1;
}
} // namespace

// Return 0 on success, error number on failure.
int processInputFile(StringRef inputFilename, mlir::MLIRContext &context,
    mlir::OwningOpRef<ModuleOp> &module, std::string *errorMessage) {
  // Decide if the input file is an ONNX model (either ONNX protobuf, ONNX text,
  // or JSON) or a model specified in MLIR.
  // The extension of the file is the decider.
  bool inputIsSTDIN = (inputFilename == "-");
  bool inputIsONNX = inputFilename.ends_with(".onnx");
  bool inputIsONNXText = inputFilename.ends_with(".onnxtext");
  bool inputIsJSON = inputFilename.ends_with(".json");
  bool inputIsMLIR = inputFilename.ends_with(".mlir");

  if (!inputIsSTDIN && !inputIsONNX && !inputIsONNXText && !inputIsJSON &&
      !inputIsMLIR) {
    *errorMessage = "Invalid input file \"" + inputFilename.str() +
                    "\": Either an ONNX model (.onnx or .onnxtext or .json), "
                    "or an MLIR file (.mlir) needs to be provided.";
    return InvalidInputFile;
  }

  // TODO: Remove after onnx 1.21.0 update (see
  // https://github.com/onnx/onnx-mlir/issues/3455).
  // Reject hardlinks to prevent path traversal attacks (CVE-2026-34446).
  if (!inputIsSTDIN && isHardlink(inputFilename)) {
    *errorMessage = "Input file \"" + inputFilename.str() +
                    "\" is a hardlink, which is not allowed for "
                    "security reasons.";
    return InvalidInputFileLink;
  }

  if (inputIsSTDIN || inputIsONNX || inputIsONNXText || inputIsJSON) {
    ImportOptions options;
    options.verboseOutput = VerboseOutput;
    options.useOnnxModelTypes = useOnnxModelTypes;
    options.invokeOnnxVersionConverter = invokeOnnxVersionConverter;
    options.shapeInformation = shapeInformation;
    options.dimParams = dimParams;
    options.allowSorting = allowSorting;
    options.externalDataDir = dirName(inputFilename);
    options.functionsToDecompose.insert(options.functionsToDecompose.end(),
        functionsToDecompose.begin(), functionsToDecompose.end());
    return ImportFrontendModelFile(
        inputFilename, context, module, errorMessage, options);
  } else if (inputIsMLIR)
    loadMLIR(inputFilename.str(), context, module);
  return CompilerSuccess;
}

// Return 0 on success, error code on error.
int processInputArray(const void *onnxBuffer, int bufferSize,
    mlir::MLIRContext &context, mlir::OwningOpRef<ModuleOp> &module,
    std::string *errorMessage) {
  ImportOptions options;
  options.useOnnxModelTypes = useOnnxModelTypes;
  options.invokeOnnxVersionConverter = invokeOnnxVersionConverter;
  options.allowSorting = allowSorting;
  options.shapeInformation = shapeInformation;
  return ImportFrontendModelArray(
      onnxBuffer, bufferSize, context, module, errorMessage, options);
}

static void outputModule(mlir::OwningOpRef<ModuleOp> &module, raw_ostream &os,
    int64_t largeElementLimit = -1) {
  mlir::OpPrintingFlags flags;
  if (preserveLocations)
    flags.enableDebugInfo();
  if (largeElementLimit >= 0) {
    flags.elideLargeElementsAttrs(largeElementLimit);
    flags.elideLargeResourceString(largeElementLimit);
  }
  module->print(os, flags);
}

// Return 0 on success, error code on error.
int outputCode(mlir::OwningOpRef<ModuleOp> &module, std::string filenameWithExt,
    int64_t largeElementLimit) {
  std::string errorMessage;
  auto output = openOutputFile(filenameWithExt, &errorMessage);
  if (!output) {
    llvm::errs() << errorMessage << "\n";
    return InvalidOutputFileAccess;
  }
  outputModule(module, output->os(), largeElementLimit);
  output->keep();
  return CompilerSuccess;
}

// Return 0 on success, error code on failure.
static int emitOutputFiles(std::string outputNameNoExt,
    EmissionTargetType emissionTarget, mlir::MLIRContext &context,
    mlir::OwningOpRef<ModuleOp> &module) {
  // For EmitONNXIR and EmitMLIR the constant value are embedded in the code
  // thus making the code hard to read. These values can be elided by emitting
  // two versions of the same source code:
  // (1) a version with all the constant values included meant for being passed
  //     back to onnx-mlir for further processing and stored in:
  //
  //     <name>.onnx.mlir
  //
  // (2) a version without constants meant for being inspected by users and
  //     stored in:
  //
  //     <name>.tmp
  //
  // In the case of the LLVM Dialect IR the constant values are grouped
  // outside the function code at the beginning of the file in which case the
  // elision of these constants is not strictly required. Elision is also not
  // necessary when emitting the .bc file.
  std::string outputNameWithExt =
      getTargetFilename(outputNameNoExt, emissionTarget);
  switch (emissionTarget) {
  case EmitObj: {
    std::string modelObjNameWithExt;
    int rc =
        compileModuleToObject(module, outputNameNoExt, modelObjNameWithExt);
    if (rc != CompilerSuccess)
      return rc;
    if (keepFiles(KeepFilesOfType::MLIR)) {
      rc = outputCode(module, outputNameNoExt + ".llvm.mlir");
      if (rc != CompilerSuccess)
        return rc;
    }
    if (VerboseOutput)
      llvm::outs() << "Object file '" << modelObjNameWithExt
                   << "' has been compiled.\n";
  } break;
  case EmitLib: {
    std::string sharedLibNameWithExt;
    int rc = compileModuleToSharedLibrary(
        module, outputNameNoExt, sharedLibNameWithExt);
    if (rc != CompilerSuccess)
      return rc;
    if (keepFiles(KeepFilesOfType::MLIR)) {
      rc = outputCode(module, outputNameNoExt + ".llvm.mlir");
      if (rc != CompilerSuccess)
        return rc;
    }
    if (VerboseOutput)
      llvm::outs() << "Shared library '" << sharedLibNameWithExt
                   << "' has been compiled.\n";
  } break;
  case EmitJNI: {
    int rc = compileModuleToJniJar(module, outputNameNoExt);
    if (rc != CompilerSuccess)
      return rc;
    if (keepFiles(KeepFilesOfType::MLIR)) {
      rc = outputCode(module, outputNameNoExt + ".llvm.mlir");
      if (rc != CompilerSuccess)
        return rc;
    }
    if (VerboseOutput)
      llvm::outs() << "JNI archive '" << outputNameNoExt
                   << ".jar' has been compiled.\n";
  } break;
  default: {
    // Emit the version with all constants included.
    if (!doNotEmitFullMLIRCode) {
      int rc = outputCode(module, outputNameWithExt);
      if (VerboseOutput)
        llvm::outs() << "Full MLIR code written to:\n"
                     << "\t" << outputNameWithExt << "\n\n";
      if (rc != CompilerSuccess)
        return rc;
    }
    // Elide element attributes if larger than 100.
    if (emissionTarget == EmitONNXBasic || emissionTarget == EmitONNXIR ||
        emissionTarget == EmitMLIR) {
      std::string tempNameWithExt = outputNameNoExt + ".tmp";
      int rc = outputCode(module, tempNameWithExt, /*largeElementLimit=*/100);
      if (VerboseOutput) {
        llvm::outs() << "Constant-free MLIR Code written to:\n"
                     << "\t" << tempNameWithExt << "\n\n";
        llvm::outs() << "Use:\n"
                     << "\t" << outputNameWithExt
                     << "\nto continue lowering the code to other dialects.\n";
      }
      if (rc != CompilerSuccess)
        return rc;
    }
  }
  }
  std::string completeMsg =
      "Compilation completed. Generated \"" + outputNameWithExt + "\"";
  showCompilePhase(completeMsg);

  return CompilerSuccess;
} // end anonymous namespace

// Get the LLVM Target object corresponding to the target triple (if valid).
static const llvm::Target *getLLVMTarget(
    const std::string &targetTriple, const Location &loc) {
  std::string error;
  llvm::Triple triple(targetTriple);
  const llvm::Target *LLVMTarget =
      llvm::TargetRegistry::lookupTarget(triple, error);
  if (!LLVMTarget) {
    emitError(loc, Twine("Target architecture is unknown: ") + error);
    return nullptr;
  }

  return LLVMTarget;
}

/// Return the module data layout string. The data layout string is determined
/// by creating a target machine using the target triple and target cpu.
static std::string getDataLayout(const Location &loc) {
  const llvm::Target &LLVMTarget = *getLLVMTarget(mtriple, loc);
  llvm::TargetOptions ops;
  std::string mcpuForLLVMToolchain = getTargetCPUOption(
      /*forLLVM*/ true, /*cpu only*/ true);
  auto targetMachine = std::unique_ptr<llvm::TargetMachine>{
      LLVMTarget.createTargetMachine(llvm::Triple(mtriple),
          mcpuForLLVMToolchain, "" /*features*/, ops, std::nullopt)};
  if (!targetMachine) {
    emitError(loc, "failed to create target machine");
    return "";
  }

  const llvm::DataLayout &dl = targetMachine->createDataLayout();
  std::string dataLayoutString = dl.getStringRepresentation();
  assert(dataLayoutString != "" && "Expecting a valid target data layout");

  return dataLayoutString;
}

// Return 0 on success, error code on failure.
static int setupModule(mlir::OwningOpRef<ModuleOp> &module,
    mlir::MLIRContext &context, std::string outputNameNoExt) {
  // Initialize the targets support for all targets LLVM was configured for.
  llvm::InitializeAllTargets();
  llvm::InitializeAllTargetMCs();
  llvm::InitializeAllAsmPrinters();
  llvm::InitializeAllAsmParsers();

  // Set the module target triple and datalayout.
  Operation &moduleOp = *(module->getOperation());
  Location loc = moduleOp.getLoc();
  moduleOp.setAttr(LLVM::LLVMDialect::getTargetTripleAttrName(),
      StringAttr::get(&context, mtriple));
  moduleOp.setAttr(LLVM::LLVMDialect::getDataLayoutAttrName(),
      StringAttr::get(&context, getDataLayout(loc)));

  // Set a tag that will be used to postfix symbols in the generated
  // LLVMIR. By default, use the filename (without extension) of the input onnx
  // model or the value passed to `-o`.
  // This tag makes the symbols unique across multiple generated models.
  // In particular, it will be appended to global variable and function names.
  // For example, we will have two entry points: `run_main_graph` and
  // `run_main_graph_tag`, doing the same computation.
  if (modelTag.empty())
    modelTag = llvm::sys::path::filename(outputNameNoExt).lower();
  // Verify modelTag value.
  if (!StringRef(modelTag).equals_insensitive("NONE") &&
      !std::regex_match(modelTag, std::regex("([0-9a-z_.-]+)"))) {
    llvm::outs() << "Tag is " << modelTag << "\n";
    emitError(loc,
        "Invalid value for --tag. If --tag is not given, it takes "
        "value from the model's filename or -o option. Make sure the tag value "
        "matches regex ([0-9a-z_.-]+)");
    return InvalidCompilerOption;
  }
  if (StringRef(modelTag).equals_insensitive("NONE"))
    moduleOp.setAttr("onnx-mlir.symbol-postfix", StringAttr::get(&context, ""));
  else
    moduleOp.setAttr(
        "onnx-mlir.symbol-postfix", StringAttr::get(&context, modelTag));

  // Set the module target accelerators.
  SmallVector<Attribute, 2> accelsAttr;
  for (auto *accel : onnx_mlir::accel::Accelerator::getAccelerators()) {
    std::ostringstream versionNumber;
    versionNumber << std::hex << accel->getVersionNumber();
    std::string accelStr = accel->getName() + "-0x" + versionNumber.str();
    accelsAttr.emplace_back(StringAttr::get(&context, accelStr));
  }
  if (!accelsAttr.empty())
    moduleOp.setAttr("onnx-mlir.accels", ArrayAttr::get(&context, accelsAttr));

  if (keepFiles(KeepFilesOfType::MLIR)) {
    std::string mlirNameWithExt = outputNameNoExt + ".input.mlir";
    int rc = outputCode(module, mlirNameWithExt);
    if (rc != CompilerSuccess)
      return rc;
    module.release();
    loadMLIR(mlirNameWithExt, context, module);
  }
  return CompilerSuccess;
}

static int emitOutput(mlir::OwningOpRef<ModuleOp> &module,
    mlir::MLIRContext &context, std::string outputNameNoExt,
    mlir::PassManager &pm, EmissionTargetType emissionTarget) {
  if (printIR) {
    outputModule(module, llvm::outs());
    return CompilerSuccess;
  }
  return emitOutputFiles(outputNameNoExt, emissionTarget, context, module);
}

// Return 0 on success, error code on error.
int compileModule(mlir::OwningOpRef<ModuleOp> &module,
    mlir::MLIRContext &context, std::string outputNameNoExt,
    EmissionTargetType emissionTarget) {
  // When a C++ program calls this function directly without using onnx-mlir
  // driver, there is no importing phase (e.g. the model is .mlir, not .onnx).
  // Thus, decrease the total number of phases.
  if (CURRENT_COMPILE_PHASE == 1) {
    SET_TOTAL_COMPILE_PHASE(emissionTarget);
    TOTAL_COMPILE_PHASE--;
  }

  // Print out the ONNXBasicIR if requested.
  if (printONNXBasicIR > 0)
    outputModule(module, llvm::outs(), /*largeElementLimit=*/printONNXBasicIR);

  std::string msg = "Compiling and Optimizing MLIR Module";
  showCompilePhase(msg);
  auto compileModuleTiming = rootTimingScope.nest("[onnx-mlir] " + msg);

  int rc = setupModule(module, context, outputNameNoExt);
  if (rc != CompilerSuccess)
    return rc;

  configurePasses();

  // Enable printing for error handler on llvm error stream. Save ID if we want
  // to disable it later. We currently disable for the llvm lowering, as
  // otherwise we currently get an unrecognized warning for the "onnx.name"
  // attribute in function operations. In Verbose mode, we keep the error
  // handling all the way to the end.
  diagnosticHandlerID =
      context.getDiagEngine().registerHandler([](Diagnostic &diag) {
        llvm::errs() << diag << "\n";
        return mlir::LogicalResult::success();
      });

  mlir::PassManager pm(
      module.get()->getName(), mlir::OpPassManager::Nesting::Implicit);
  // TODO(tung): Revise adding passes. The current mechanism does not work if
  // there are multiple accelerators enabled at the same time. It's because
  // each `accel->addPasses` is independent and controls the whole compilation
  // pipeline.
  bool hasAccel = false;
  for (auto *accel : onnx_mlir::accel::Accelerator::getAccelerators()) {
    hasAccel = true;
    accel->configurePasses();
    accel->addPasses(module, pm, emissionTarget, outputNameNoExt);
  }
  if (!hasAccel)
    addPasses(module, pm, emissionTarget, outputNameNoExt);
  if (!reportHeapBefore.empty() || !reportHeapAfter.empty()) {
    std::string heapLogFileame = outputNameNoExt + ".heap.log";
    pm.addInstrumentation(std::make_unique<HeapReporter>(
        heapLogFileame, reportHeapBefore, reportHeapAfter));
  }
  static_cast<void>(mlir::applyPassManagerCLOptions(pm));

  if (enableTiming) {
    pm.enableTiming(compileModuleTiming);
  }

  if (mlir::failed(pm.run(*module)))
    return CompilerFailure;
  compileModuleTiming.stop();
  return emitOutput(module, context, outputNameNoExt, pm, emissionTarget);
}

} // namespace onnx_mlir
