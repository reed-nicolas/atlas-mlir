// Translate the generic Merlin handoff into a registered, verifier-checked
// functional operation. All operands (including the optional prior result)
// preserve their SSA identity.
#include "AtlasTile/AtlasTile.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;
using namespace mlir::atlas_tile;

namespace {
// Identity of the arithmetic, bound ISA and memories implemented by this
// compiler for each mapping. Merlin separately verifies each input's design and contract pins.
struct Implemented {
  llvm::StringLiteral mapping, contract, op;
};
constexpr Implemented implemented[] = {
    {"mxu0_matmul", "20434bd058bbdcb53821a8aa232591ed23167749cada162cc85a0ef423dfcdeb",
     MXU0MatmulOp::getOperationName()},
    {"mxu1_matmul", "410585c4ace4b8b7c457d7e03355a46a38d9a2b69390e4c7932a318c79fe6cd2",
     MXU1MatmulOp::getOperationName()},
};

struct MerlinInputToTile : PassWrapper<MerlinInputToTile, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MerlinInputToTile)
  StringRef getArgument() const final { return "convert-merlin-input-to-atlas-tile"; }
  void runOnOperation() override {
    auto module = getOperation();
    if (!llvm::hasSingleElement(module.getBody()->getOperations()) ||
        !isa<func::FuncOp>(module.getBody()->front())) {
      module.emitError("a device image requires one tile entry function");
      return signalPassFailure();
    }
    auto func = cast<func::FuncOp>(module.getBody()->front());
    if (!llvm::hasSingleElement(func.getBody()) ||
        !isa<func::ReturnOp>(func.front().getTerminator())) {
      func.emitError("expected a straight-line tile entry function");
      return signalPassFailure();
    }
    bool foundTile = false;
    for (auto &op : llvm::make_early_inc_range(func.front().without_terminator())) {
      auto unit = op.getAttrOfType<StringAttr>("unit");
      auto mapping = op.getAttrOfType<StringAttr>("mapping");
      auto contract = op.getAttrOfType<StringAttr>("contract_sha256");
      const auto *selected = llvm::find_if(implemented, [&](const Implemented &row) {
        return mapping && contract && row.mapping == mapping.getValue() && row.contract == contract.getValue();
      });
      if (selected == std::end(implemented)) {
        op.emitError("unimplemented Atlas arithmetic or hardware binding contract");
        return signalPassFailure();
      }
      if (op.getName().getStringRef() != "merlin_iface.tile" || !unit ||
          unit.getValue() != "atlas" ||
          (op.getNumOperands() != 2 && op.getNumOperands() != 3) ||
          op.getNumResults() != 1 || op.getNumRegions() || op.getNumSuccessors()) {
        op.emitError("expected a placed Atlas MXU dispatch with two FP8 operands and optional BF16 partial");
        return signalPassFailure();
      }
      OpBuilder builder(&op);
      OperationState state(op.getLoc(), selected->op);
      state.addOperands(op.getOperands());
      state.addTypes(op.getResultTypes());
      auto *tile = builder.create(state);
      op.replaceAllUsesWith(tile);
      op.erase();
      foundTile = true;
    }
    if (!foundTile || func.getNumResults() == 0) {
      func.emitError("expected at least one tile contraction and a device result");
      signalPassFailure();
    }
  }
};
}
void mlir::atlas_tile::registerMerlinInputToTilePass() {
  PassRegistration<MerlinInputToTile>();
}
