//===- ONNXToLinalgCommon.hpp - Common functions for ONNX to Linalg ------===//
//
// Copyright 2019-2026 The IBM Research Authors.
//
// =============================================================================
//
// This file contains common code for lowering ONNX operations to Linalg.
//
//===----------------------------------------------------------------------===//

#pragma once

#include <memory>
#include <string>

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/DialectConversion.h"

#include "src/Compiler/OptionUtils.hpp"
#include "src/Dialect/ONNX/ONNXOps.hpp"
#include "src/Pass/Passes.hpp"

//===----------------------------------------------------------------------===//
// Functions to add lowering patterns for frontend operations.
//===----------------------------------------------------------------------===//

namespace onnx_mlir {

// Utility function to check if an operation should be converted to Linalg
// based on the --linalg-ops option. Returns true if the operation name
// matches the specified patterns, or if --linalg-ops is not set and
// --use-linalg-path is enabled.
// Note: When convert-onnx-to-linalg pass is explicitly run (e.g., via
// onnx-mlir-opt), we default to converting operations if no options are set.
inline bool shouldConvertToLinalg(
    mlir::Operation *op, const std::string &linalgOps, bool useLinalgPath) {
  // When convert-onnx-to-linalg pass is explicitly run (e.g., via
  // onnx-mlir-opt), we default to converting all operations unless linalgOps
  // is explicitly set
  if (linalgOps.empty()) {
    // If linalgOps is not specified, check useLinalgPath flag
    // If useLinalgPath is true, convert all operations to Linalg
    // Otherwise, default to true for onnx-mlir-opt usage (when pass is
    // explicitly run) Note: In onnx-mlir-opt, useLinalgPath may not be
    // initialized, so we default to true
    return true;
  }

  // Get operation name with dialect prefix (e.g., "onnx.MatMul") for precise
  // control. This allows matching specific dialects (e.g., "onnx.MatMul") or
  // multiple dialects using patterns (e.g., "*.MatMul"). This prevents
  // accidental conversion of operations from undesired dialects.
  std::string opNameWithDialect = op->getName().getStringRef().str();

  // Use EnableByRegexOption to check if operation matches
  // Use static variable with lazy initialization to ensure linalgOps is set
  // emptyIsNone=false means empty string enables all (but we already checked)
  static std::string cachedLinalgOps;
  static std::unique_ptr<EnableByRegexOption> linalgOpsMatcher;

  // Reinitialize if linalgOps has changed or if matcher is not initialized
  // (shouldn't happen in practice, but safe)
  if (cachedLinalgOps != linalgOps || !linalgOpsMatcher) {
    cachedLinalgOps = linalgOps;
    linalgOpsMatcher = std::make_unique<EnableByRegexOption>(false, linalgOps);
  }

  // Match only against the full dialect-qualified name to ensure precise
  // control. Examples:
  // - "onnx.MatMul" matches only ONNX dialect MatMul
  // - "*.MatMul" matches MatMul from any dialect
  // - "onnx.*" matches all ONNX operations
  // This prevents accidental conversion of operations from undesired dialects
  // (e.g., "my.MatMul" won't match "MatMul" pattern)
  return linalgOpsMatcher->isEnabled(opNameWithDialect);
}

// Math operations
void populateLoweringONNXMatMulOpToLinalgPattern(
    mlir::RewritePatternSet &patterns, mlir::TypeConverter &typeConverter,
    mlir::MLIRContext *ctx, const std::string &linalgOps, bool useLinalgPath);

// NN operations
void populateLoweringONNXConvOpToLinalgPattern(
    mlir::RewritePatternSet &patterns, mlir::TypeConverter &typeConverter,
    mlir::MLIRContext *ctx, const std::string &linalgOps, bool useLinalgPath);

// Tensor operations
void populateLoweringONNXConcatOpToLinalgPattern(
    mlir::RewritePatternSet &patterns, mlir::TypeConverter &typeConverter,
    mlir::MLIRContext *ctx, const std::string &linalgOps, bool useLinalgPath);

void populateLoweringONNXConstantOpToLinalgPattern(
    mlir::RewritePatternSet &patterns, mlir::TypeConverter &typeConverter,
    mlir::MLIRContext *ctx, const std::string &linalgOps, bool useLinalgPath);

void populateLoweringONNXConstantOfShapeOpToLinalgPattern(
    mlir::RewritePatternSet &patterns, mlir::TypeConverter &typeConverter,
    mlir::MLIRContext *ctx, const std::string &linalgOps, bool useLinalgPath);

void populateLoweringONNXIdentityOpToLinalgPattern(
    mlir::RewritePatternSet &patterns, mlir::TypeConverter &typeConverter,
    mlir::MLIRContext *ctx, const std::string &linalgOps, bool useLinalgPath);

void populateLoweringONNXReshapeOpToLinalgPattern(
    mlir::RewritePatternSet &patterns, mlir::TypeConverter &typeConverter,
    mlir::MLIRContext *ctx, const std::string &linalgOps, bool useLinalgPath,
    const DimAnalysis *dimAnalysis);

void populateLoweringONNXShapeOpToLinalgPattern(
    mlir::RewritePatternSet &patterns, mlir::TypeConverter &typeConverter,
    mlir::MLIRContext *ctx, const std::string &linalgOps, bool useLinalgPath);

void populateLoweringONNXTransposeOpToLinalgPattern(
    mlir::RewritePatternSet &patterns, mlir::TypeConverter &typeConverter,
    mlir::MLIRContext *ctx, const std::string &linalgOps, bool useLinalgPath);

} // namespace onnx_mlir
