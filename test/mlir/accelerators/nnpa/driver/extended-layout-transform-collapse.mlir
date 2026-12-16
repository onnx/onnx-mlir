// RUN: onnx-mlir --march=z16 --maccel=NNPA --EmitZLowIR --parallel --printIR %s | FileCheck %s
// RUN: onnx-mlir --march=z16 --maccel=NNPA --EmitZLowIR --parallel --disable-collapse --printIR %s | FileCheck --check-prefix=NOCOLLAPSE %s

// Parallel region placement for the zhigh.extended_layout_transform FusedOp
// kind, the split + transpose (+ merge) + dlf16/f32 conversion used around
// attention. Its loop nest is the split source space with the innermost level
// tiled by sticks. The pattern reads the global --parallel / --disable-collapse
// driver flags through the NNPA accelerator, so it can only be exercised
// through the onnx-mlir driver, not onnx-mlir-opt.
//
// No GROUND directives: an NNPA model cannot run on a non-z host, so these are
// compile-time assertions only.
//
// Both windows stop at the top two levels: the group is at most [batch, seq],
// and the 12-head level stays a sequential loop inside each fused iteration,
// so recovering indices costs one divide by the dynamic seq rather than
// several per stick.

// BERT Q/K/V head split, [batch, seq, 768] -> [batch, 12, seq, 64]. The nest is
// (batch, seq, 12, 1 stick). With a dynamic batch, the region used to sit on
// batch alone, which runs on one thread at batch 1; collapse fuses batch x seq.
func.func @split_heads_dyn_batch(%arg0: tensor<?x?x768xf16, #zhigh.layout<{dataLayout = "3DS"}>>, %arg1: tensor<4xi64>) -> tensor<?x12x?x64xf32> {
  %0 = "onnx.Fused"(%arg0, %arg1) <{kind = "zhigh.extended_layout_transform"}> ({
  ^bb0(%arg2: tensor<?x?x768xf16, #zhigh.layout<{dataLayout = "3DS"}>>, %arg3: tensor<4xi64>):
    %1 = "onnx.LayoutTransform"(%arg2) : (tensor<?x?x768xf16, #zhigh.layout<{dataLayout = "3DS"}>>) -> tensor<?x?x768xf16>
    %2 = "onnx.Reshape"(%1, %arg3) <{allowzero = 0 : si64}> : (tensor<?x?x768xf16>, tensor<4xi64>) -> tensor<?x?x12x64xf16>
    %3 = "onnx.Transpose"(%2) <{perm = [0, 2, 1, 3]}> : (tensor<?x?x12x64xf16>) -> tensor<?x12x?x64xf16>
    %4 = "zhigh.DLF16ToF32"(%3) : (tensor<?x12x?x64xf16>) -> tensor<?x12x?x64xf32>
    onnx.Yield %4 : tensor<?x12x?x64xf32>
  }) {dlf16ToF32 = true, reshapeMergeAxis = -1 : i64, reshapeSplitAxis = 2 : i64, reshapeSplitFactor = 64 : i64, transposePattern = [0, 2, 1, 3]} : (tensor<?x?x768xf16, #zhigh.layout<{dataLayout = "3DS"}>>, tensor<4xi64>) -> tensor<?x12x?x64xf32>
  return %0 : tensor<?x12x?x64xf32>

// CHECK-LABEL: func.func @split_heads_dyn_batch
// CHECK:       [[LOOP_0_:%.+]]:4 = krnl.define_loops 4
// CHECK:       [[COLL_:%.+]] = krnl.collapse([[LOOP_0_]]#0, [[LOOP_0_]]#1) : (!krnl.loop, !krnl.loop) -> !krnl.loop
// CHECK:       krnl.parallel([[COLL_]]) : !krnl.loop
// CHECK:       krnl.iterate([[COLL_]], [[LOOP_0_]]#2, [[LOOP_0_]]#3) with

// Flag off: the region sits on the dynamic batch loop alone.
// NOCOLLAPSE-LABEL: func.func @split_heads_dyn_batch
// NOCOLLAPSE-NOT:   krnl.collapse
// NOCOLLAPSE:       krnl.parallel([[LOOP_0_:%.+]]#0) : !krnl.loop
// NOCOLLAPSE:       return
}

// Batch 1: the batch loop is never worth a region, so the dynamic seq loop is
// parallelized alone, with or without collapse.
func.func @split_heads_batch_1(%arg0: tensor<1x?x768xf16, #zhigh.layout<{dataLayout = "3DS"}>>, %arg1: tensor<4xi64>) -> tensor<1x12x?x64xf32> {
  %0 = "onnx.Fused"(%arg0, %arg1) <{kind = "zhigh.extended_layout_transform"}> ({
  ^bb0(%arg2: tensor<1x?x768xf16, #zhigh.layout<{dataLayout = "3DS"}>>, %arg3: tensor<4xi64>):
    %1 = "onnx.LayoutTransform"(%arg2) : (tensor<1x?x768xf16, #zhigh.layout<{dataLayout = "3DS"}>>) -> tensor<1x?x768xf16>
    %2 = "onnx.Reshape"(%1, %arg3) <{allowzero = 0 : si64}> : (tensor<1x?x768xf16>, tensor<4xi64>) -> tensor<1x?x12x64xf16>
    %3 = "onnx.Transpose"(%2) <{perm = [0, 2, 1, 3]}> : (tensor<1x?x12x64xf16>) -> tensor<1x12x?x64xf16>
    %4 = "zhigh.DLF16ToF32"(%3) : (tensor<1x12x?x64xf16>) -> tensor<1x12x?x64xf32>
    onnx.Yield %4 : tensor<1x12x?x64xf32>
  }) {dlf16ToF32 = true, reshapeMergeAxis = -1 : i64, reshapeSplitAxis = 2 : i64, reshapeSplitFactor = 64 : i64, transposePattern = [0, 2, 1, 3]} : (tensor<1x?x768xf16, #zhigh.layout<{dataLayout = "3DS"}>>, tensor<4xi64>) -> tensor<1x12x?x64xf32>
  return %0 : tensor<1x12x?x64xf32>

// CHECK-LABEL: func.func @split_heads_batch_1
// CHECK-NOT:   krnl.collapse
// CHECK:       [[LOOP_0_:%.+]]:4 = krnl.define_loops 4
// CHECK-NOT:   krnl.collapse
// CHECK:       krnl.parallel([[LOOP_0_]]#1) : !krnl.loop

// NOCOLLAPSE-LABEL: func.func @split_heads_batch_1
// NOCOLLAPSE:       [[LOOP_0_:%.+]]:4 = krnl.define_loops 4
// NOCOLLAPSE:       krnl.parallel([[LOOP_0_]]#1) : !krnl.loop
}
