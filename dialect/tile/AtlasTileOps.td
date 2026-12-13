#ifndef ATLAS_TILE_OPS
#define ATLAS_TILE_OPS
include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def AtlasTile_Dialect : Dialect {
  let name = "atlas_tile";
  let cppNamespace = "::mlir::atlas_tile";
  let summary = "Functional Atlas tile contractions";
}

class AtlasTile_Op<string name, list<Trait> traits> :
    Op<AtlasTile_Dialect, name, traits>;
class AtlasTileTensor<Type element> : RankedTensorOf<[element], [
    CPred<[{::llvm::cast<::mlir::RankedTensorType>($_self).getShape() ==
            ::llvm::ArrayRef<int64_t>({::mlir::atlas::kAtlasTileSide, ::mlir::atlas::kAtlasTileSide}) &&
            !::llvm::cast<::mlir::RankedTensorType>($_self).getEncoding()}]>]>;

def AtlasTile_MXU0MatmulOp : AtlasTile_Op<"mxu0_matmul", [Pure]> {
  let summary = "One K32 MXU0 contraction of A[M,K] with W[N,K]";
  let description = [{
    Raw finite FP8 operands and a BF16 result rounded after each sequential
    reduction step. This binding resets the accumulator for each contraction.
  }];
  let arguments = (ins AtlasTileTensor<F8E4M3FN>:$activation,
                       AtlasTileTensor<F8E4M3FN>:$weight);
  let results = (outs AtlasTileTensor<BF16>:$result);
}

def AtlasTile_MXU1MatmulOp : AtlasTile_Op<"mxu1_matmul", [Pure]> {
  let summary = "One model47 MXU1 K32 contraction of A[M,K] with W[N,K]";
  let description = [{
    The optional BF16 partial seeds the accumulator for a continuation tile.
    FP8/E8M0 quantization and result rescaling belong to the surrounding
    program. The physical contraction operates on the raw E4M3FN operands.
  }];
  let arguments = (ins AtlasTileTensor<F8E4M3FN>:$activation,
                       AtlasTileTensor<F8E4M3FN>:$weight,
                       Optional<AtlasTileTensor<BF16>>:$partial);
  let results = (outs AtlasTileTensor<BF16>:$result);
}

def AtlasTile_VPUQuantizeStaticOp : AtlasTile_Op<"vpu_quantize_static", [Pure]> {
  let summary = "One static E4M3FN quantization of a BF16 tile with its declared E8M0 scale";
  let arguments = (ins AtlasTileTensor<BF16>:$source, I64Attr:$scale_code);
  let results = (outs AtlasTileTensor<F8E4M3FN>:$result, StaticShapeTensorOf<[UI8]>:$scale);
}

def AtlasTile_MXU1ScaledMatmulOp : AtlasTile_Op<"mxu1_scaled_matmul", [Pure]> {
  let summary = "One MXU1 K32 contraction read out through its operand scales and optional BF16 bias";
  let arguments = (ins AtlasTileTensor<F8E4M3FN>:$activation,
                       StaticShapeTensorOf<[UI8]>:$activation_scale,
                       AtlasTileTensor<F8E4M3FN>:$weight,
                       StaticShapeTensorOf<[I32]>:$weight_exponent,
                       Optional<StaticShapeTensorOf<[BF16]>>:$bias);
  let results = (outs AtlasTileTensor<BF16>:$result);
}

def AtlasTile_VPUReluOp : AtlasTile_Op<"vpu_relu", [Pure]> {
  let summary = "One VRELU of a BF16 tile";
  let arguments = (ins AtlasTileTensor<BF16>:$source);
  let results = (outs AtlasTileTensor<BF16>:$result);
}
#endif
