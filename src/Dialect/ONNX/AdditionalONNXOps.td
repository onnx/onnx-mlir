// SPDX-License-Identifier: Apache-2.0

//===-- AdditionalONNXOps.td -- ONNX Dialect Additional Ops  -*- tablegen -===//
//
// Copyright 2019-2026 The IBM Research Authors
//
// =============================================================================
//
// Defines Additional ONNX Dialect operations that are introduced to assist
// onnx-mlir.
//
// Ops are listed in alphabetical order, in 2 sections.
//
// * First are ops that are used to assist the processing of ONNX dialect.
//   Examples are NoneOp, YieldOp,...
//
// * Second are ops that are used to handle optional arguments/special cases
//   of original ONNX ops. These ops may possibly be removed in the future.
//   Example are ONNXBatchNormalizationInferenceModeOp, ...
//
// After changes that impact ONNX, run "make OMONNXOpsIncTranslation".
// After changes that impact the documentation of the ops, run
// "make onnx-mlir-docs".
//
//===----------------------------------------------------------------------===//

include "mlir/Interfaces/CallInterfaces.td"
include "mlir/IR/RegionKindInterface.td"
include "mlir/IR/SymbolInterfaces.td"
include "src/IR/AttrBase.td"

//===----------------------------------------------------------------------===//
// ONNX Ops to assist lowering of ONNX.
//===----------------------------------------------------------------------===//

/*
  Note: each operation ONNXxxxOp that interact with shape helper should have
  the following def.

  let extraClassDeclaration = [{
    onnx_mlir::ONNXOpShapeHelper * ONNXxxxOp::getShapeHelper(mlir::Operation *op, mlir::ArrayRef<mlir::Value> oper, 
        onnx_mlir::IndexExprBuilder *ieb, onnx_mlir::IndexExprScope *scope) {
      onnx_mlir::ONNXOpShapeHelper *sh = new onnx_mlir::ONNXxxxOpShapeHelper(op, oper, ieb, scope);
      assert(sh && "failed to allocate shape helper");
      return sh;
    }
  }];

  Then, in ShapeHelper.hpp, the class

  ONNXxxxOpShapeHelper

  should also be defined accordingly. Using ONNXxxxOpShapeHelper as an alias
  for ONNXUnimplementedOpShapeHelper is always a possibility.
*/

//===----------------------------------------------------------------------===//
// ONNX ReturnOp
def ONNXReturnOp : ONNX_Op<"Return",
    [Pure, HasParent<"func::FuncOp">, ReturnLike, Terminator]> {
  let summary = "Function return operation";
  let description = [{
    The `onnx.Return` operation represents a return operation within a function.
    The operation takes variable number of operands and produces no results.
    The operand number and types must match the signature of the function
    that contains the operation, with the exception that shaped types may have
    more specific shapes than the function signature result types, which allows
    rewrites of defining ops of operands to make their result shapes more specific.
    This operation terminates a func::FuncOp in the ONNX dialect and is replaced
    by func::ReturnOp in StandardFuncReturnPass before lowering to Krnl or other
    dialects.
  }];

  let arguments = (ins Variadic<AnyType>:$operands);

  let assemblyFormat = "attr-dict ($operands^ `:` type($operands))?";
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// ONNX CustomOp
def ONNXCustomOp:ONNX_Op<"Custom",
    [Pure, DeclareOpInterfaceMethods<ShapeInferenceOpInterface>,
     DeclareOpInterfaceMethods<ShapeHelperOpInterface>]> {
  let summary = "ONNX Custom operation";
  let description = [{
    CustomOp is not an Op defined in onnx standard and was added to support
    extention of Op that can be transformed or finally call a user-defined
    external function."

    It allows for calling a user-defined operation, with a single required
    attribute being a string that names the operation. Other inputs are passed
    to the user operation.

    The number of inputs and outputs can vary.

    NoneType is allowed for both input and output, as the CustomOp may require
    a fixed number of inputs/outputs for the external function call.

    In addition to the values passed to the user-defined operation, certain
    attributes are introduced to facilitate the analysis and transformation of
    CustomOp.

    Since the compiler does not define the semantics of CustomOp, onnx-mlir
    cannot infer the shape of its output. Consequently, specific attributes are
    introduced to specify how shape inference should be performed on a CustomOp.
    These attributes are:
      'inputs_for_infer':
           Optional. The index of inputs used for shape inference.
           The value of index should be [0, the number of inputs).
           If not specified, all the inputs of the CustomOp will be used for
           shape inference.
      'shape_infer_pattern':
           Optional. Specify how to propagate the shape info from the inputs
           (may be limited by inputs_for_infer) to output. Current supported
           patterns are `SameAs`, `MDBroadcast`.
      'output_element_type':
           Optional. The element type for the output tensor. If not specified,
           follow the shape infer pattern behavior. Usually the element type of
           the first input is used.
    Each instance of CustomOp can have its own attributes for shape inference,
    allowing for customization. However, CustomOps with the same function_name
    typically behave similarly in terms of shape inference, and therefore have
    the same attributes.

    The existing shape inference patterns for ONNX ops are reused for CustomOp,
    with the polymorphism in shape inference based on its attribute values.
    Due to the current implementation for ONNX Ops, a CustomOp with specified
    shape inference attributes supports only a single output, rather than
    variadic outputs.

    When attributes for shape inference are not provided, the shape inference
    for CustomOp will simply pass through. Without a shape_infer_pattern,
    generic Krnl lowering requires all results to have static shapes.

    All of these additional attributes are optional, designed to be less
    intrusive. The .mlir file can remain the same when a new attribute is
    added.
  }];

  let arguments = (ins Variadic<AnyTypeOf<[AnyTensor, AnyMemRef, NoneType]>>:$inputs,
        StrAttr:$function_name,
        // Attributs for shape inference
        OptionalAttr<TypeAttr>:$output_element_type,
        OptionalAttr<StrAttr>:$shape_infer_pattern,
        OptionalAttr<I64ArrayAttr >:$inputs_for_infer
        );
  let results = (outs Variadic<AnyTypeOf<[AnyTensor, AnyMemRef, NoneType]>>:$outputs);

  let extraClassDeclaration = [{
    static int getNumberOfOperands() {
      return -1;
    }
    static int getNumberOfResults() {
      return -1;
    }
    static std::vector<int> getTypeMap() {
      // Assume the element type of the output is the same as the first input
      return {30}; 
    }
  }];

  let extraClassDefinition = [{
    onnx_mlir::ONNXOpShapeHelper * ONNXCustomOp::getShapeHelper(mlir::Operation *op, mlir::ArrayRef<mlir::Value> oper, 
        onnx_mlir::IndexExprBuilder *ieb, onnx_mlir::IndexExprScope *scope) {
      onnx_mlir::ONNXOpShapeHelper *sh = new onnx_mlir::ONNXCustomOpShapeHelper(op, oper, ieb, scope);
      assert(sh && "failed to allocate shape helper");
      return sh;
    }
  }];
}

//===----------------------------------------------------------------------===//
// ONNX DimOp
def ONNXDimOp : ONNX_Op<"Dim",
    [Pure, DeclareOpInterfaceMethods<ShapeInferenceOpInterface>,
    DeclareOpInterfaceMethods<ShapeHelperOpInterface>]> {
  let summary = "ONNX dimensions operation.";
  let description = [{
    This operation is to obtain the dimension of a Tensor;

    ```
    "onnx.Dim"(%tensor) {axis = 0 : si64} : (tensor<?x3x5xf32>) -> tensor<1xi64>
    ```

    The axis identifies the dimension within the shape which is going to be obtained.

    This operation is not part of the standard and was added to assist onnx-mlir.
  }];

  let arguments = (ins AnyTypeOf<[TensorOf<[UI8]>, TensorOf<[UI16]>, TensorOf<[UI32]>, TensorOf<[UI64]>, TensorOf<[I8]>, TensorOf<[I16]>, TensorOf<[I32]>, TensorOf<[I64]>, TensorOf<[BF16]>, TensorOf<[F16]>, TensorOf<[F32]>, TensorOf<[F64]>, TensorOf<[StringType]>, TensorOf<[I1]>, TensorOf<[Complex<F32>]>, TensorOf<[Complex<F64>]>]>:$data,
                       DefaultValuedAttr<SI64Attr, "0">:$axis);
  let results = (outs TensorOf<[I64]>:$dim);
  let hasCanonicalizer = 1;
  let hasVerifier = 1;
  let extraClassDefinition = [{
    onnx_mlir::ONNXOpShapeHelper * ONNXDimOp::getShapeHelper(mlir::Operation *op, mlir::ArrayRef<mlir::Value> oper, 
        onnx_mlir::IndexExprBuilder *ieb, onnx_mlir::IndexExprScope *scope) {
      onnx_mlir::ONNXOpShapeHelper *sh = new onnx_mlir::ONNXDimOpShapeHelper(op, oper, ieb, scope);
      assert(sh && "failed to allocate shape helper");
      return sh;
    }
  }];

}

// ONNX DimGroupOp
def ONNXDimGroupOp : ONNX_Op<"DimGroup"> {
  let summary = "ONNX dimension group operation.";
  let description = [{
    This operation is to link a compile-time unknown dimension of a Tensor
    to a group id. Two dimensions that have the same group id are expected
    to be equal at runtime.

    ```
    "onnx.DimGroup"(%tensor) {axis = 0 : si64, group_id = 1: si64} : (tensor<?x3x5xf32>) -> ()
    ```

    `axis` identifies the dimension position in the tensor.

    `group_id` identifies the group id of the dimension. It is non-negative.
    Value -1 for `group_id` means the dimension does not belong to any group.

    `group_name` is the symbolic name of the group when it is known, either
    from the `onnx.dim_params` attribute of a function argument/result or
    synthesized from a function argument, e.g. `X_0` or `arg0_0`. It is absent
    when the group has no known name.

    This operation is currently used in the pass `--onnx-dim-analysis`
    for testing the unknown dimension analysis class.

    This operation is not part of the standard and was added to assist onnx-mlir.
  }];

  let arguments = (ins AnyTypeOf<[TensorOf<[UI8]>, TensorOf<[UI16]>, TensorOf<[UI32]>, TensorOf<[UI64]>, TensorOf<[I8]>, TensorOf<[I16]>, TensorOf<[I32]>, TensorOf<[I64]>, TensorOf<[BF16]>, TensorOf<[F16]>, TensorOf<[F32]>, TensorOf<[F64]>, TensorOf<[StringType]>, TensorOf<[I1]>, TensorOf<[Complex<F32>]>, TensorOf<[Complex<F64>]>]>:$data,
                       DefaultValuedAttr<SI64Attr, "0">:$axis,
                       DefaultValuedAttr<SI64Attr, "-1">:$group_id,
                       OptionalAttr<StrAttr>:$group_name);
}

//===----------------------------------------------------------------------===//
// ONNX EntryPoint: Indicate entry point functions of ONNX graph.
def ONNXEntryPointOp: ONNX_Op<"EntryPoint"> {
  let summary = "Indicate ONNX entry point";
  let description = [{
    The "onnx.EntryPoint" function indicates the main entry point of ONNX model.

    This operation is not part of the standard and was added to assist onnx-mlir.
  }];

  let arguments = (ins SymbolRefAttr:$func);

  let builders = [OpBuilder<(ins "func::FuncOp":$function)>];

  let extraClassDeclaration = [{
    static ONNXEntryPointOp create(Location location, func::FuncOp& func);

    static StringRef getEntryPointFuncAttrName() { return "func"; }
  }];
}

//===----------------------------------------------------------------------===//
// LayoutTransform.
def ONNXLayoutTransformOp:ONNX_Op<"LayoutTransform", [Pure,
    DeclareOpInterfaceMethods<ShapeInferenceOpInterface>,
    DeclareOpInterfaceMethods<ShapeHelperOpInterface>]> {
  let summary = "An operation that transforms data between different layout formats";
  let description = [{
    An operation that transforms a tensor from a layout to another layout. 
    A layout is defined by an attribute, i.e. `target_layout`, which allows this
    operation work with an arbitrary layout (e.g. a layout used for accelerators).

    `target_layout` is optional. If it is not given, the input tensor will be
    transformed to a normal tensor that does not have layout.

    If `target_layout` is the same as the input's layout, this operation will
    become an no-op by canonicalization. 

    The input and output tensors must have the same shape.

    This operation is not part of the standard and was added to assist onnx-mlir.
  }];
  let arguments = (ins AnyTypeOf<[TensorOf<[F16, F32]>]>:$data,
                       OptionalAttr<AnyAttrOf<[LayoutAttr]>>:$target_layout
  );
  let results = (outs AnyTypeOf<[TensorOf<[F16, F32]>]>:$output);
  let builders = [
    OpBuilder<(ins "::mlir::Value":$data, "::mlir::Attribute":$target_layout)>, // Defined layouts.
  ];
  let hasCanonicalizer = 1;
  let hasVerifier = 1;

  let extraClassDefinition = [{
    onnx_mlir::ONNXOpShapeHelper * ONNXLayoutTransformOp::getShapeHelper(mlir::Operation *op, mlir::ArrayRef<mlir::Value> oper, 
        onnx_mlir::IndexExprBuilder *ieb, onnx_mlir::IndexExprScope *scope) {
      onnx_mlir::ONNXOpShapeHelper *sh = new onnx_mlir::ONNXLayoutTransformOpShapeHelper(op, oper, ieb, scope);
      assert(sh && "failed to allocate shape helper");
      return sh;
    }
  }];
}

//===----------------------------------------------------------------------===//
// NoneOp.
// Note: Do NOT mark this op as ConstantLike. It is a sentinel for "no value"
// and does not behave like a regular foldable constant tensor. Marking it
// ConstantLike causes MLIR's generic constant matchers (m_Constant) to assert
// when folding fails. Keeping only Pure here avoids those issues while still
// allowing ONNX to model optional inputs.
def ONNXNoneOp : ONNX_Op<"NoValue", [Pure]> {
  let summary = "An operation representing the absence of a value.";
  let description = [{
    This operation can be used to represent the absence of a value. It is typically
    used as an argument to operators that have optional parameters.

    Example:
    ```MLIR
      %cst = "onnx.NoValue"() {value} : () -> none
      %0, %1 = "onnx.Split"(%arg0, %cst) { axis=1 : si64 } : (tensor<?xf32>, none) -> (tensor<*xf32>, tensor<*xf32>)
    ```

    This operation is not part of the standard and was added to assist onnx-mlir.
  }];

  let arguments = (ins UnitAttr:$value);
  let results = (outs NoneType:$none_val);

  // Keep a simple folder (returning the attribute) but do NOT mark this op as
  // ConstantLike. This avoids triggering generic m_Constant matchers while
  // still allowing specialized folds if needed.
  let hasFolder = 1;
  let builders = [
    OpBuilder<(ins),[{
      build($_builder, $_state, $_builder.getNoneType(), $_builder.getUnitAttr());
    }]>];
}

//===----------------------------------------------------------------------===//
// ONNX PrintSignatureOp.
def ONNXPrintSignatureOp:ONNX_Op<"PrintSignature", []> {
  let summary = "ONNX Op to print type signature or data of its input operands";
  let description = [{
    Print type signature or data of the input operands of this op.
    The parameter op_name specifies a string to be printed before the tensors.
    and usually the op_name and onnx_node_name are used.
    This operation is introduced early so as to preserve the name of the original ONNX op.
    The argument print_data control whether the data of the tensors to be printed.
    When print_data == 1, the data of the tensor will be printed. Otherwise, just shape.
    The argument input specifies the tensor to be printed. They could be a list
    of the inputs and outputs of an ONNX op.
    The optional argument io_labels, when present and of the same length as
    input, gives a per-tensor label (e.g. "in0", "out1") printed right before
    that tensor's signature/data, so a caller-selected subset of a node's
    operands/results can still be told apart in the printed output.

    This operation is not part of the standard and was added to assist onnx-mlir.
  }];

  let arguments = (ins StrAttr:$op_name, SI64Attr:$print_data,
      OptionalAttr<StrArrayAttr>:$io_labels,
      Variadic<AnyTypeOf<[AnyTensor, NoneType]>>:$input);
}

//===----------------------------------------------------------------------===//
// ONNXFusedOp
def ONNXFusedOp : ONNX_Op<"Fused", [
    Pure,
    IsolatedFromAbove,
    DeclareOpInterfaceMethods<RegionKindInterface>,
    DeclareOpInterfaceMethods<ShapeInferenceOpInterface>,
    DeclareOpInterfaceMethods<ShapeHelperOpInterface>,
    OpInterface<"HasOnnxSubgraphOpInterface">]> {
  let summary = "Fused ONNX operation container";
  let description = [{
    A container for a sequence of ONNX operations to be lowered jointly in one
    custom code-generation step.  The `kind` attribute identifies the specific
    fusion pattern so the lowering pass can dispatch to the right generator.

    The body region is IsolatedFromAbove: all external tensor values must be
    listed as `inputs` and are available inside as block arguments in the same
    order.  Optional (NoneType) values are NOT threaded through `inputs`;
    instead an ONNXNoneOp is created inside the body for each None operand.

    Shape inference delegates to the contained operations: the greedy rewriter
    visits every inner op and infers its output types; the YieldOp terminator
    then drives re-inference of the FusedOp's own result types.

    This operation is not part of the ONNX standard and was added to assist
    onnx-mlir.
  }];
  let arguments = (ins
      StrAttr:$kind,
      Variadic<AnyType>:$inputs);
  let results = (outs
      Variadic<AnyType>:$outputs);
  let regions = (region SizedRegion<1>:$body);

  let extraClassDeclaration = [{
    int64_t getSubgraphRegionIdx(const std::string &name) {
      if (name == "body") return 0;
      llvm_unreachable("unknown subgraph name for ONNXFusedOp");
    }
  }];

  let hasVerifier = 1;

  let extraClassDefinition = [{
    onnx_mlir::ONNXOpShapeHelper *ONNXFusedOp::getShapeHelper(
        mlir::Operation *op, mlir::ArrayRef<mlir::Value> oper,
        onnx_mlir::IndexExprBuilder *ieb, onnx_mlir::IndexExprScope *scope) {
      auto *sh = new onnx_mlir::ONNXFusedOpShapeHelper(op, oper, ieb, scope);
      assert(sh && "failed to allocate shape helper");
      return sh;
    }
  }];
}

//===----------------------------------------------------------------------===//
// ONNX YieldOp
def ONNXYieldOp : ONNX_Op<"Yield", [Pure, ReturnLike, Terminator]> {
  let summary = "ONNX yield operation";
  let description = [{
    The `onnx.Yield` operation represents a yield operation within an ONNX subgraph.
    The operation takes variable number of operands and produces no results.

    This operation is not part of the standard and was added to assist onnx-mlir.
    It terminates a ONNXLoop/Scan/IfOp region.
  }];

  let arguments = (ins Variadic<AnyType>:$operands);

  let builders = [
    OpBuilder<(ins),
    [{ build($_builder, $_state, llvm::ArrayRef<mlir::Value>()); }]>];

  let assemblyFormat = "attr-dict ($operands^ `:` type($operands))?";
}

//===----------------------------------------------------------------------===//
// ONNX Operations for handling optional arguments
//===----------------------------------------------------------------------===//

// To allow pattern matching on operations with optional arguments/outputs we
// implement variants of the original ONNX dialect operations. The ONNX
// operations automatically generated by the `gen_doc.py` script and included
// in the `onnxop.inc` file have all optional arguments and outputs present.
// In the operations below we include the variants with missing operands
// or outputs. This decision affects only ONNX operations with optional
// arguments not ONNX operations with variadic operands.

//===----------------------------------------------------------------------===//
// BatchNorm in Inference mode.
def ONNXBatchNormalizationInferenceModeOp: ONNX_Op<"BatchNormalizationInferenceMode",
    [Pure, DeclareOpInterfaceMethods<ShapeInferenceOpInterface>,
    DeclareOpInterfaceMethods<ShapeHelperOpInterface>]> {
  let summary = "ONNX BatchNormalization operation in test mode";
  let description = [{
    Carries out batch normalization as described in the paper
    https://arxiv.org/abs/1502.03167. Depending on the mode it is being run,
    there are multiple cases for the number of outputs, which we list below:

    Output case #1: Y, mean, var, saved_mean, saved_var (training mode)
    Output case #2: Y (test mode)"

    For previous (depreciated) non-spatial cases, implementors are suggested
    to flatten the input shape to (N x C*D1*D2 ..*Dn) before a BatchNormalization Op.
    This operator has **optional** inputs/outputs. See [the doc](IR.md)
    for more details about the representation of optional arguments.
    An empty string may be used in the place of an actual argument's name to
    indicate a missing argument. Trailing optional arguments (those not followed
    by an argument that is present) may also be simply omitted.

    This operation is not part of the standard and was added to assist onnx-mlir.
  }];

  let arguments = (ins AnyTypeOf<[AnyMemRef, AnyTensor]>:$X,
                       AnyTypeOf<[AnyMemRef, AnyTensor]>:$scale,
                       AnyTypeOf<[AnyMemRef, AnyTensor]>:$B,
                       AnyTypeOf<[AnyMemRef, AnyTensor]>:$mean,
                       AnyTypeOf<[AnyMemRef, AnyTensor]>:$var,
                       DefaultValuedAttr<F32Attr, "1e-05">:$epsilon,
                       DefaultValuedAttr<F32Attr, "0.9">:$momentum);
  let results = (outs AnyTypeOf<[AnyMemRef, AnyTensor]>:$o_Y);

  let hasCanonicalizer = 1;

  let extraClassDeclaration = [{
    static int getNumberOfOperands() { return 5; }
    static int getNumberOfResults() { return 1; }
    static std::vector<int> getTypeMap() { return {30}; }
  }];
  
  let extraClassDefinition = [{  
    onnx_mlir::ONNXOpShapeHelper * ONNXBatchNormalizationInferenceModeOp::getShapeHelper(mlir::Operation *op, mlir::ArrayRef<mlir::Value> oper, 
        onnx_mlir::IndexExprBuilder *ieb, onnx_mlir::IndexExprScope *scope) {
      onnx_mlir::ONNXOpShapeHelper *sh = new onnx_mlir::ONNXBatchNormalizationInferenceModeOpShapeHelper(op, oper, ieb, scope);
      assert(sh && "failed to allocate shape helper");
      return sh;
    }
  }];
}

//===----------------------------------------------------------------------===//
// MaxPoolSingleOutOp
def ONNXMaxPoolSingleOutOp: ONNX_Op<"MaxPoolSingleOut",
    [Pure, DeclareOpInterfaceMethods<ShapeInferenceOpInterface>,
    DeclareOpInterfaceMethods<ShapeHelperOpInterface>]> {
  let summary = "ONNX MaxPool operation with a single output.";
  let description = [{
    ONNX MaxPool operation with a single output.
    See ONNXMaxPoolOp for a full description of the MaxPool semantics.

    This operation is not part of the standard and was added to assist onnx-mlir.
  }];

  let arguments = (ins AnyTypeOf<[AnyMemRef, AnyTensor]>:$X,
                       DefaultValuedStrAttr<StrAttr, "NOTSET">:$auto_pad,
                       DefaultValuedAttr<SI64Attr, "0">:$ceil_mode,
                       OptionalAttr<I64ArrayAttr>:$dilations,
                       DefaultValuedAttr<I64ArrayAttr, "{}">:$kernel_shape,
                       OptionalAttr<I64ArrayAttr>:$pads,
                       DefaultValuedAttr<SI64Attr, "0">:$storage_order,
                       OptionalAttr<I64ArrayAttr>:$strides);
  let results = (outs AnyTypeOf<[AnyMemRef, AnyTensor]>:$o_Y);

  let hasCanonicalizer = 1;
  let hasVerifier = 1;

  let extraClassDeclaration = [{
    static int getNumberOfOperands() { return 1; }
    static int getNumberOfResults() { return 1; }
    static std::vector<int> getTypeMap() { return {30}; }
  }];
  
  let extraClassDefinition = [{  
    onnx_mlir::ONNXOpShapeHelper * ONNXMaxPoolSingleOutOp::getShapeHelper(mlir::Operation *op, mlir::ArrayRef<mlir::Value> oper, 
        onnx_mlir::IndexExprBuilder *ieb, onnx_mlir::IndexExprScope *scope) {
      onnx_mlir::ONNXOpShapeHelper *sh = new onnx_mlir::ONNXMaxPoolSingleOutOpShapeHelper(op, oper, ieb, scope);
      assert(sh && "failed to allocate shape helper");
      return sh;
    }
  }];
}

//===----------------------------------------------------------------------===//
// ConcatShapeTransposeOp
def ONNXConcatShapeTransposeOp: ONNX_Op<"ConcatShapeTranspose", [Pure,
    DeclareOpInterfaceMethods<ShapeInferenceOpInterface>,
    DeclareOpInterfaceMethods<ShapeHelperOpInterface>]> {
  let summary = "ONNX merged operation";
  let description = [{
    Merge the following sequence of ops into one op
    v1 = onnx.concat
    v2 = onnx.shape(v1)
    v3 = onnx.transpose(v1)

    This operation is not part of the standard and was added to assist onnx-mlir.
  }];
  let arguments = (ins Variadic<AnyTypeOf<[TensorOf<[UI8]>, TensorOf<[UI16]>, TensorOf<[UI32]>, TensorOf<[UI64]>, TensorOf<[I8]>, TensorOf<[I16]>, TensorOf<[I32]>, TensorOf<[I64]>, TensorOf<[BF16]>, TensorOf<[F16]>, TensorOf<[F32]>, TensorOf<[F64]>, TensorOf<[StringType]>, TensorOf<[I1]>, TensorOf<[Complex<F32>]>, TensorOf<[Complex<F64>]>]>>:$inputs,
  SI64Attr:$axis,
  OptionalAttr<SI64Attr>:$end,
  DefaultValuedAttr<SI64Attr, "0">:$start,
  OptionalAttr<I64ArrayAttr>:$perm);
  let results = (outs TensorOf<[I64]>:$shape,
     AnyTypeOf<[TensorOf<[UI8]>, TensorOf<[UI16]>, TensorOf<[UI32]>, TensorOf<[UI64]>, TensorOf<[I8]>, TensorOf<[I16]>, TensorOf<[I32]>, TensorOf<[I64]>, TensorOf<[BF16]>, TensorOf<[F16]>, TensorOf<[F32]>, TensorOf<[F64]>, TensorOf<[StringType]>, TensorOf<[I1]>, TensorOf<[Complex<F32>]>, TensorOf<[Complex<F64>]>]>:$transposed);

  let extraClassDefinition = [{
    onnx_mlir::ONNXOpShapeHelper * ONNXConcatShapeTransposeOp::getShapeHelper(mlir::Operation *op, mlir::ArrayRef<mlir::Value> oper, 
        onnx_mlir::IndexExprBuilder *ieb, onnx_mlir::IndexExprScope *scope) {
      onnx_mlir::ONNXOpShapeHelper *sh = new onnx_mlir::ONNXConcatShapeTransposeOpShapeHelper(op, oper, ieb, scope);
      assert(sh && "failed to allocate shape helper");
      return sh;
    }
  }];
}
 
//===----------------------------------------------------------------------===//
// ONNXShapeTransformOp
def ONNXShapeTransformOp: ONNX_Op<"ShapeTransform", [Pure,
    DeclareOpInterfaceMethods<ShapeInferenceOpInterface>,
    DeclareOpInterfaceMethods<ShapeHelperOpInterface>]> {
  let summary = "ONNX Element-wise shape transformation operation";
  let description = [{
    This operator transforms a tensor into another tensor whose shape is changed
    by a given affine map. This is elemement-wise transformation, so each element
    in the input will be copied to an element in the output via the affine map.
    The affine map must be bijective.

    For example, the following code is using `onnx.ShapeTransform` to reshape
    a tensor from 2D to 4D.
    ```mlir
    #reshape = affine_map(d0, d1) -> (d0/32, d0%32, d1/64, d1%64)
    %Y = onnx.ShapeTransform(%arg0) {index_map = #reshape} :  (tensor<128x128xf32>) -> tensor<4x32x2x64xf32>
    ```

    `onnx.ShapeTransform` will be finally materialized into an `affine.for` via
    lowering to `krnl` dialect, e.g.
    ```mlir
    %alloc = memref.alloc() {alignment = 16 : i64} : memref<4x32x2x64xf32>
    affine.for %arg1 = 0 to 128 {
      affine.for %arg2 = 0 to 128 {
        %0 = affine.load %arg0[%arg1, %arg2] : memref< 128x128xf32 >
        affine.store %0, %alloc[%arg1 / 32, %arg1 % 32, %arg2 / 64, %arg2 % 64] : memref<4x32x2x64xf32>
      }
    }
    ```

    When being canonicalized, ShapeTransform operations are composed into
    a new ShapeTransform operation by composing their affine maps.

    At this moment, this operation only supports static dimensions.

    This operation is not part of the standard and was added to assist onnx-mlir.
  }];
  let arguments = (ins AnyTypeOf<[TensorOf<[F32]>]>:$input,
                       AffineMapAttr:$index_map);
  let results = (outs AnyTypeOf<[TensorOf<[F32]>]>:$output);

  let extraClassDefinition = [{
    onnx_mlir::ONNXOpShapeHelper * ONNXShapeTransformOp::getShapeHelper(mlir::Operation *op, mlir::ArrayRef<mlir::Value> oper, 
        onnx_mlir::IndexExprBuilder *ieb, onnx_mlir::IndexExprScope *scope) {
      onnx_mlir::ONNXOpShapeHelper *sh = new onnx_mlir::ONNXShapeTransformOpShapeHelper(op, oper, ieb, scope);
      assert(sh && "failed to allocate shape helper");
      return sh;
    }
  }];

  let hasCanonicalizer = 1;
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// ONNXRMSNormOp (Variant of LayerNormalization found in T5 model)

// TODO: When upgrading ONNX to 23, it introduces RMSNormalization, which is
// the operation listed below EXCEPT:
// * does not have a B input
// * does not have a InvStdDev output. 
// This operation ONNXRMSLayerNormalizationOp should be replaced by the standard op,
// and some care should be used in onnx-mlir/src/Conversion/ONNXToKrnl/NN/Normalization.cpp
// to ensure we don't use a `getB()`. Can be predicated by the code below.
//
//     if constexpr (std::is_same<OP_TYPE, ONNXLayerNormalizationOp>::value)...
//

def ONNXRMSLayerNormalizationOp:ONNX_Op<"RMSLayerNormalization",
  [Pure, DeclareOpInterfaceMethods<ShapeInferenceOpInterface>, DeclareOpInterfaceMethods<ShapeHelperOpInterface>]> {
  let summary = "ONNX RMSLayerNormalization operation";
  let description = [{
  This is RMS layer normalization defined in ONNX as function.
        The overall computation can be split into two stages.
        The first stage is an approximate standardization, which makes the
        normalized elements have zero mean and unit variances.
        See Equation (4) in [this paper](https://arxiv.org/pdf/1910.07467.pdf).
        The computation required by standardization can be
        described by the following equations.
        ```
        DD = Mul(X, X)
        Var = ReduceMean<axes=normalized_axes>(DD)
        VarEps = Add(Var, epsilon)
        StdDev = Sqrt(VarEps)
        InvStdDev = Reciprocal(StdDev)
        Normalized = Mul(X, InvStdDev)
        ```
        where `normalized_axes` is `[axis, ..., rank of X - 1]`.
        The variables `Var` and `StdDev` stand for approximate variance and
        standard deviation, respectively.
        Depending on `stash_type` attribute, the actual computation
        must happen in different floating-point precision.
        For example, if `stash_type` is 1, this operator casts
        all input variables to 32-bit float, perform the computation, and
        finally cast `Normalized` back to the original type of `X`.
        The second stage then scales and shifts the outcome of the
        first stage using
        ```
        NormalizedScaled = Mul(Normalized, Scale)
        Y = Add(NormalizedScaled, B)
        ```
        The second stage doesn't depends on `stash_type`.
        All equations are in [this syntax](https://github.com/onnx/onnx/blob/main/docs/Syntax.md).
        The same variable (i.e., input, output, and attribute) uses
        the same name in the equations above and this operator's definition.
        Let `d[i]` indicate the i-th dimension of `X`.
        If `X`'s shape is `[d[0], ..., d[axis-1], d[axis], ..., d[rank-1]]`,
        the shape of `Mean` and `InvStdDev` is `[d[0], ..., d[axis-1], 1, ..., 1]`.
        `Y` and `X` have the same shape.
  }];
  let arguments = (ins AnyTypeOf<[TensorOf<[F16]>, TensorOf<[F32]>, TensorOf<[F64]>, TensorOf<[BF16]>]>:$X,
    AnyTypeOf<[TensorOf<[F16]>, TensorOf<[F32]>, TensorOf<[F64]>, TensorOf<[BF16]>]>:$Scale,
    AnyTypeOf<[TensorOf<[F16]>, TensorOf<[F32]>, TensorOf<[F64]>, TensorOf<[BF16]>, NoneType]>:$B,
    DefaultValuedAttr<SI64Attr, "-1">:$axis,
    DefaultValuedAttr<F32Attr, "1e-05">:$epsilon,
    DefaultValuedAttr<SI64Attr, "1">:$stash_type);
  let results = (outs AnyTypeOf<[TensorOf<[F16]>, TensorOf<[F32]>, TensorOf<[F64]>, TensorOf<[BF16]>]>:$Y,
    AnyTypeOf<[TensorOf<[F32]>, TensorOf<[BF16]>, NoneType]>:$InvStdDev);
  let extraClassDeclaration = [{
    static int getNumberOfOperands() {
      return 3;
    }
    static int getNumberOfResults() {
      return 2;
    }
    static std::vector<int> getTypeMap() {
      return {30,1};
    }
  }];
  let extraClassDefinition = [{
    onnx_mlir::ONNXOpShapeHelper * $cppClass::getShapeHelper(mlir::Operation *op, llvm::ArrayRef<mlir::Value> oper,
        onnx_mlir::IndexExprBuilder *ieb, onnx_mlir::IndexExprScope *scope) {
      onnx_mlir::ONNXOpShapeHelper *sh = new onnx_mlir::ONNXRMSLayerNormalizationOpShapeHelper(op, oper, ieb, scope);
      assert(sh && "failed to allocate shape helper");
      return sh;
    }
  }];
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// ONNXUpsampleAndPadOp
def ONNXUpsampleAndPadOp : ONNX_Op<"UpsampleAndPad",
  [Pure, DeclareOpInterfaceMethods<ShapeInferenceOpInterface>,
   DeclareOpInterfaceMethods<ShapeHelperOpInterface>]> {
  let hasCanonicalizer = 1;
  let summary = "ONNX UpsampleAndPad operation";
  let description = [{
    This operation performs upsampling followed by padding on an n-dimensional tensor.

    Given an input tensor X of rank n, strides of size k, and pads of size 2*k,
    the operation proceeds in two steps:

    1. Upsampling: For each of the innermost k dimensions, insert zeros between
       elements according to the stride values. The upsampled size for dimension i is:
       upsampled_size[i] = (input_size[i] - 1) * strides[i] + 1

    2. Padding: Apply constant padding (value=0) to the upsampled result.
       The first k elements of pads specify the beginning padding, and the last k
       elements specify the ending padding for each of the innermost k dimensions.
       A negative pad removes that many elements of the upsampled tensor (zeros
       included) from that side. The ConvTranspose decomposition produces such
       pads when a ConvTranspose begin pad exceeds (kernel - 1) * dilation, or
       an end pad exceeds (kernel - 1) * dilation + output_padding.

    Example for 2D case with X=(N,C,H,W) and strides=(sH,sW):
      H_up = (H - 1) * sH + 1
      W_up = (W - 1) * sW + 1
      x_up[:, :, ::sH, ::sW] = x  (with zeros elsewhere)
      output = pad(x_up, pads)
    Optional attributes:
    - strides: If not specified, defaults to all 1s (no upsampling).
    - pads: If not specified, defaults to all 0s (no padding).

    Constraints:
    - k <= n (number of stride dimensions must not exceed input rank)
    - pads must have size 2*k
    - All stride values must be positive

    This operation is not part of the standard and was added to assist onnx-mlir.
  }];

  let arguments = (ins AnyTypeOf<[TensorOf<[UI8]>, TensorOf<[UI16]>, TensorOf<[UI32]>,
                                   TensorOf<[UI64]>, TensorOf<[I8]>, TensorOf<[I16]>,
                                   TensorOf<[I32]>, TensorOf<[I64]>, TensorOf<[BF16]>,
                                   TensorOf<[F16]>, TensorOf<[F32]>, TensorOf<[F64]>]>:$X,
                       OptionalAttr<I64ArrayAttr>:$strides,
                       OptionalAttr<I64ArrayAttr>:$pads);

  let results = (outs AnyTypeOf<[TensorOf<[UI8]>, TensorOf<[UI16]>, TensorOf<[UI32]>,
                                  TensorOf<[UI64]>, TensorOf<[I8]>, TensorOf<[I16]>,
                                  TensorOf<[I32]>, TensorOf<[I64]>, TensorOf<[BF16]>,
                                  TensorOf<[F16]>, TensorOf<[F32]>, TensorOf<[F64]>]>:$output);

  let extraClassDeclaration = [{
    static int getNumberOfOperands() {
      return 1;
    }
    static int getNumberOfResults() {
      return 1;
    }
    static std::vector<int> getTypeMap() {
      return {30};
    }
  }];

  let extraClassDefinition = [{
    onnx_mlir::ONNXOpShapeHelper * ONNXUpsampleAndPadOp::getShapeHelper(mlir::Operation *op,
        llvm::ArrayRef<mlir::Value> oper,
        onnx_mlir::IndexExprBuilder *ieb, onnx_mlir::IndexExprScope *scope) {
      onnx_mlir::ONNXOpShapeHelper *sh = new onnx_mlir::ONNXUpsampleAndPadOpShapeHelper(op, oper, ieb, scope);
      assert(sh && "failed to allocate shape helper");
      return sh;
    }
  }];

  let hasVerifier = 1;
}
//===----------------------------------------------------------------------===//
// ONNXIm2ColOp
def ONNXIm2ColOp: ONNX_Op<"Im2Col",
    [Pure, DeclareOpInterfaceMethods<ShapeInferenceOpInterface>,
     DeclareOpInterfaceMethods<ShapeHelperOpInterface>]> {
  let summary = "ONNX Im2Col operation for convolution via matrix multiplication";
  let description = [{
    Transforms N-dimensional convolution input into column format to enable
    convolution via matrix multiplication.
    
    For input X: [N, CI, D1, D2, ..., DN]
    With kernel: [K1, K2, ..., KN]
    And output spatial dims: [O1, O2, ..., ON]
    
    Output shape: [N, CI * K1 * K2 * ... * KN, O1 * O2 * ... * ON]
                   ↑  ↑                             ↑
                 batch flattened receptive field    flattened output positions
    
    For each batch n and output position q, output[n, :, q] contains the
    flattened receptive field ordered as:
    [c0_k0...kN, c1_k0...kN, ..., cCI_k0...kN]
    where c is the channel index and k0...kN are kernel spatial indices.
  
    This layout matches the common lowering pattern where weights are reshaped
    to [CO, CI * K1 * ... * KN], Im2Col(X)[n] is viewed as
    [CI * K1 * ... * KN, O1 * ... * ON], and convolution is computed as a
    matrix multiplication for each batch.
    
    Parameters match ONNX Conv operation (excluding group):
    - auto_pad: Padding strategy (NOTSET, SAME_UPPER, SAME_LOWER, VALID).
                Default is NOTSET.
    - dilations: Dilation values for each spatial dimension.
                 Default is 1 for each spatial dimension.
    - kernel_shape: Size of convolution kernel (required).
    - pads: Padding for each spatial dimension. Format is [x1_begin, x2_begin, ..., x1_end, x2_end, ...]
            where n is the number of spatial dimensions. Total length is 2*n.
            Default is 0 for all dimensions.
    - strides: Stride values for each spatial dimension.
               Default is 1 for each spatial dimension.
    
    This operation is not part of the standard and was added to assist onnx-mlir.
  }];

  let arguments = (ins 
    AnyTypeOf<[TensorOf<[F16]>, TensorOf<[F32]>, TensorOf<[F64]>]>:$X,
    DefaultValuedStrAttr<StrAttr, "NOTSET">:$auto_pad,
    OptionalAttr<I64ArrayAttr>:$dilations,
    I64ArrayAttr:$kernel_shape,
    OptionalAttr<I64ArrayAttr>:$pads,
    OptionalAttr<I64ArrayAttr>:$strides
  );
  
  let results = (outs 
    AnyTypeOf<[TensorOf<[F16]>, TensorOf<[F32]>, TensorOf<[F64]>]>:$output
  );

  let hasVerifier = 1;

  let extraClassDeclaration = [{
    static int getNumberOfOperands() { return 1; }
    static int getNumberOfResults() { return 1; }
    static std::vector<int> getTypeMap() { return {30}; }
  }];

  let extraClassDefinition = [{
    onnx_mlir::ONNXOpShapeHelper * ONNXIm2ColOp::getShapeHelper(
        mlir::Operation *op, mlir::ArrayRef<mlir::Value> oper,
        onnx_mlir::IndexExprBuilder *ieb, onnx_mlir::IndexExprScope *scope) {
      onnx_mlir::ONNXOpShapeHelper *sh = 
          new onnx_mlir::ONNXIm2ColOpShapeHelper(op, oper, ieb, scope);
      assert(sh && "Failed to allocate shape helper.");
      return sh;
    }
  }];
}


