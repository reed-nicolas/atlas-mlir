// Translate the generic Merlin handoff into a registered, verifier-checked
// functional operation. All operands (including the optional prior result)
// preserve their SSA identity.
#include "AtlasTile/AtlasTile.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;
using namespace mlir::atlas_tile;

namespace {
// Identity of the arithmetic, bound ISA and memories implemented by this
// compiler. Merlin separately verifies each input's design and contract pins.
constexpr llvm::StringLiteral implementedContract =
    "e572d908b17cc860f05a59a2605b65026ef017baac6ec88d13bb86d3bba5b051";
constexpr llvm::StringLiteral quantizeContract =
    "faa46051b36bce51ccb94e5625779fde4fb22eae6031e5660965b76b890eba26";
constexpr llvm::StringLiteral reluContract =
    "357a3490c80d1753033fdc2ef315ba903169690003f2f258931ed311b80a0dbb";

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
    // A connected dispatch runs its members in order as one image; its body becomes the entry's.
    auto program = module->getAttrOfType<StringAttr>("merlin_iface.program");
    auto canonical = [&](Operation &op) {
      return program && program.getValue() == func.getSymName() && llvm::equal(op.getOperands(), func.getArguments()) &&
             llvm::equal(func.front().getTerminator()->getOperands(), op.getResults());
    };
    bool connected = false;
    for (auto &op : llvm::make_early_inc_range(func.front().without_terminator())) {
      auto mappings = op.getAttrOfType<ArrayAttr>("mappings");
      if (op.getName().getStringRef() != "merlin_iface.dispatch" || !mappings)
        continue;
      Block &body = op.getRegion(0).front();
      SmallVector<Attribute> distinct;
      bool bound = false;
      for (auto &member : llvm::drop_end(body)) {
        if (auto mapping = member.getAttr("mapping"); mapping && !llvm::is_contained(distinct, mapping))
          distinct.push_back(mapping);
        auto contract = member.getAttrOfType<StringAttr>("contract_sha256");
        bound |= !contract || contract.getValue() != implementedContract;
      }
      if (op.getNumRegions() != 1 || !llvm::hasSingleElement(op.getRegion(0)) ||
          ArrayRef<Attribute>(distinct) != mappings.getValue() ||
          body.back().getName().getStringRef() != "merlin_iface.yield" || (bound && !canonical(op))) {
        op.emitError("a connected dispatch is its canonical entry's one operation and lists its members' distinct "
                     "mappings in program order");
        return signalPassFailure();
      }
      connected |= bound;
      for (auto [argument, operand] : llvm::zip_equal(body.getArguments(), op.getOperands()))
        argument.replaceAllUsesWith(operand);
      op.replaceAllUsesWith(body.back().getOperands());
      body.back().erase();
      func.front().getOperations().splice(op.getIterator(), body.getOperations());
      op.erase();
    }
    bool foundTile = false;
    for (auto &op : llvm::make_early_inc_range(func.front().without_terminator())) {
      auto unit = op.getAttrOfType<StringAttr>("unit");
      auto mapping = op.getAttrOfType<StringAttr>("mapping");
      auto contract = op.getAttrOfType<StringAttr>("contract_sha256");
      if (!contract || (contract.getValue() != implementedContract && contract.getValue() != quantizeContract &&
                        contract.getValue() != reluContract)) {
        op.emitError("unimplemented Atlas arithmetic or hardware binding contract");
        return signalPassFailure();
      }
      auto name = op.getName().getStringRef();
      auto configuration = op.getAttrOfType<DictionaryAttr>("configuration");
      auto code = configuration ? configuration.getAs<IntegerAttr>("scale_code") : IntegerAttr();
      StringRef target;
      if (name == "merlin_iface.tile" && mapping && mapping.getValue() == "mxu1_matmul" &&
          contract.getValue() == implementedContract &&
          (op.getNumOperands() == 2 || op.getNumOperands() == 3) && op.getNumResults() == 1)
        target = MXU1MatmulOp::getOperationName();
      else if (name == "merlin_iface.tile" && mapping && mapping.getValue() == "vpu_quantize_static" &&
               contract.getValue() == quantizeContract && code && code.getInt() >= 0 && code.getInt() < 255 &&
               op.getNumOperands() == 1 && op.getNumResults() == 2)
        target = VPUQuantizeStaticOp::getOperationName();
      else if (name == "merlin_iface.scaled_tile" && mapping && mapping.getValue() == "mxu1_matmul" &&
               contract.getValue() == implementedContract &&
               (op.getNumOperands() == 4 || op.getNumOperands() == 5) && op.getNumResults() == 1)
        target = MXU1ScaledMatmulOp::getOperationName();
      else if (name == "merlin_iface.tile" && mapping && mapping.getValue() == "vpu_relu" &&
               contract.getValue() == reluContract && op.getNumOperands() == 1 && op.getNumResults() == 1)
        target = VPUReluOp::getOperationName();
      if (target.empty() || !unit || unit.getValue() != "atlas" || op.getNumRegions() || op.getNumSuccessors()) {
        op.emitError("expected a placed Atlas dispatch of an implemented mapping and contract");
        return signalPassFailure();
      }
      if (target != MXU1MatmulOp::getOperationName() && !connected) {
        if (!canonical(op)) {
          op.emitError("a bound Atlas contract requires its canonical entry: the stamped symbol and its arguments "
                       "and results in declared order");
          return signalPassFailure();
        }
      }
      OpBuilder builder(&op);
      OperationState state(op.getLoc(), target);
      state.addOperands(op.getOperands());
      state.addTypes(op.getResultTypes());
      if (target == VPUQuantizeStaticOp::getOperationName())
        state.addAttribute("scale_code", builder.getI64IntegerAttr(code.getInt()));
      auto *tile = builder.create(state);
      if (failed(mlir::verify(tile))) {
        op.emitError("Atlas tile operands do not match the declared mapping");
        return signalPassFailure();
      }
      for (auto result : op.getResults())
        if (result.use_empty()) {
          op.emitError("every tile result must be returned or consumed");
          return signalPassFailure();
        }
      op.replaceAllUsesWith(tile);
      op.erase();
      foundTile = true;
    }
    if (!foundTile || func.getNumResults() == 0) {
      func.emitError("expected at least one tile contraction and a device result");
      return signalPassFailure();
    }
    for (auto value : func.front().getTerminator()->getOperands())
      if (!value.getDefiningOp()) {
        func.emitError("every device result must be a tile result");
        return signalPassFailure();
      }
  }
};
}
void mlir::atlas_tile::registerMerlinInputToTilePass() {
  PassRegistration<MerlinInputToTile>();
}
