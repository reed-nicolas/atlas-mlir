#include "AtlasTile/AtlasTile.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/OpImplementation.h"

using namespace mlir;
using namespace mlir::atlas_tile;
#include "AtlasTile/AtlasTileOpsDialect.cpp.inc"

void AtlasTileDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "AtlasTile/AtlasTileOps.cpp.inc"
      >();
}

#define GET_OP_CLASSES
#include "AtlasTile/AtlasTileOps.cpp.inc"

LogicalResult ReductionOp::verify() {
  auto input = cast<RankedTensorType>(getInput().getType());
  auto result = cast<RankedTensorType>(getResult().getType());
  bool rms = getMapping() == "rms_norm";
  bool scores = getMapping() == "softmax_rne";
  if (!rms && !scores && getMapping() != "softmax")
    return emitOpError("unknown row mapping");
  StringRef expected = rms ? "91fc9d25d6ef13c147fd5c628db1a25a047fc0385b345813e0ac6cab530ac003"
                          : scores ? "33c7c2666ed18e944e5e5c08b1835a8ab862f14dfef252225a6f2c134ccba9ff"
                                   : "5d3465108971f2151f4acbc4b3d561f1ff15580a5210565daab4d1648287fe6c";
  if (getContract() != expected || input.getElementType().isF32() != scores)
    return emitOpError("row contract or entry precision differs from the mapping");
  if (input.getEncoding() || result.getEncoding() || input.getShape() != result.getShape() ||
      !input.getRank() || llvm::any_of(input.getShape(), [](int64_t n) { return n <= 0; }) ||
      input.getShape().back() > (rms ? 2048 : 1024))
    return emitOpError("expected matching static row shapes within the mapping width");
  return success();
}
