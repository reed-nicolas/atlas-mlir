// Bind a functional tile graph to the Atlas DRAM ABI and versioned MXU state.
// The existing allocator, scheduler and ISA lowerer consume this virtual IR.
#include "Atlas/AtlasBoundaryABI.h"
#include "Atlas/AtlasOps.h"
#include "Atlas/AtlasVirtualAllocation.h"
#include "AtlasTile/AtlasTile.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"

using namespace mlir;
using namespace mlir::atlas;
using namespace mlir::atlas_tile;

namespace {
// The linker moves a port by multiples of 4,096 bytes, which one LUI can state. A loop that keeps its results this far
// apart leaves each one where any later image of the launch can read it.
constexpr uint64_t kResultStep = 4096;

bool isTile(Type type, bool bf16) {
  auto t = dyn_cast<RankedTensorType>(type);
  return t && t.getShape() == ArrayRef<int64_t>({kAtlasTileSide, kAtlasTileSide}) && !t.getEncoding() &&
         (bf16 ? t.getElementType().isBF16() : isa<Float8E4M3FNType>(t.getElementType()));
}

bool isRow(Type type) {
  auto t = dyn_cast<RankedTensorType>(type);
  return t && t.getShape() == ArrayRef<int64_t>({kAtlasTileSide}) &&
         t.getElementType().isBF16() && !t.getEncoding();
}

// Whether the program gives this port dense rows, which only packs can read. PACK converts a tile register by register,
// so from dense rows it writes the rows of an MXU operand, and from column halves its codes need a relayout.
bool holdsDenseRows(Value port) {
  return isa<BlockArgument>(port) && !port.use_empty() && llvm::all_of(port.getUsers(), [](Operation *user) {
    return isa<PackFP8Op>(user) && user->hasAttr("dense_rows");
  });
}

llvm::json::Object abiSlot(unsigned index, uint64_t address, Type type, bool dense = false) {
  if (isRow(type))
    return llvm::json::Object{{"index", index}, {"address", address},
            {"bytes", kAtlasBF16RowBytes}, {"dtype", "bf16"}, {"layout", "bf16_row"}};
  bool bf16 = isTile(type, true);
  return llvm::json::Object{{"index", index}, {"address", address},
          {"bytes", bf16 ? kAtlasBF16TileBytes : kAtlasRegisterBytes},
          {"dtype", bf16 ? "bf16" : "fp8_e4m3fn"},
          {"layout", bf16 && !dense ? "bf16_column_halves" : "row_major"}};
}

LogicalResult selectedReuse(ModuleOp module, ArrayRef<Operation *> tiles,
                            llvm::DenseMap<unsigned, unsigned> &weightProducer,
                            llvm::DenseMap<unsigned, unsigned> &partialProducer) {
  auto attr = module->getAttr("atlas.tile_reuse");
  if (!attr)
    attr = module->getAttr("merlin_iface.tile_reuse");
  if (!attr)
    return success();
  auto requests = dyn_cast<ArrayAttr>(attr);
  if (!requests)
    return module.emitError("tile reuse must be an array");
  for (Attribute request : requests) {
    auto row = dyn_cast<DictionaryAttr>(request);
    if (!row)
      return module.emitError("malformed tile reuse request");
    auto kind = row.getAs<StringAttr>("kind");
    auto producer = row.getAs<IntegerAttr>("producer");
    auto consumer = row.getAs<IntegerAttr>("consumer");
    auto mapping = row.getAs<StringAttr>("mapping");
    auto target = row.getAs<StringAttr>("unit");
    if (!kind || !mapping || !target || target.getValue() != "atlas" || !producer || !consumer ||
        !producer.getValue().isIntN(63) || !consumer.getValue().isIntN(63))
      return module.emitError("invalid Atlas residency request");
    auto from = producer.getValue().getZExtValue();
    auto to = consumer.getValue().getZExtValue();
    if (from >= to || to >= tiles.size() || from + 1 != to)
      return module.emitError("Atlas residency requires adjacent tiles");
    auto *first = tiles[from];
    auto *next = tiles[to];
    if (kind.getValue() == "retain_weight" && mapping.getValue() == "mxu0_matmul") {
      if (!isa<MXU0MatmulOp>(first) || !isa<MXU0MatmulOp>(next) ||
          first->getOperand(1) != next->getOperand(1) || !weightProducer.try_emplace(to, from).second)
        return module.emitError("MXU0 residency requires adjacent products with the same weight");
    } else if (kind.getValue() == "retain_rounded_partial" && mapping.getValue() == "mxu1_matmul") {
      if (!isa<MXU1MatmulOp>(first) || !isa<MXU1MatmulOp>(next) || next->getNumOperands() != 3 ||
          next->getOperand(2) != first->getResult(0) || !first->getResult(0).hasOneUse() ||
          !partialProducer.try_emplace(to, from).second)
        return module.emitError("MXU1 residency requires a single-use BF16 partial");
    } else {
      return module.emitError("unsupported Atlas residency kind or mapping");
    }
  }
  return success();
}

// One MXU1 chain: its operand tiles in ascending K, then its scales, biases and ReLU.
struct Chain {
  SmallVector<Value> activations, weights;
  SmallVector<Operation *> tail;
  unsigned row = 0, column = 0;
};

// The DRAM port behind a product operand: the tile itself, or the BF16 tile that an in-image pack reads.
Value portOf(Value tile) {
  auto pack = tile.getDefiningOp<PackFP8Op>();
  return pack ? pack.getInput() : tile;
}

// What a bias adds to its chain: a row or a tile from a port. The chain may be either operand of the sum.
Value addendOf(BiasOp bias) { return isa<BlockArgument>(bias.getBias()) ? bias.getBias() : bias.getInput(); }

// The splat that a product with a literal factor multiplies by, which is how a placed scale arrives.
SplatOp factorOf(Operation *tile) {
  auto binary = dyn_cast<BinaryOp>(tile);
  if (!binary || binary.getKind() != "mul")
    return {};
  auto lhs = binary.getLhs().getDefiningOp<SplatOp>(), rhs = binary.getRhs().getDefiningOp<SplatOp>();
  return lhs && rhs ? SplatOp() : lhs ? lhs : rhs;
}

// Recover a product rectangle: every chain multiplies one row of activation tiles with one column of weight
// tiles, all chains have the same K and the same kind of epilogue, and each row meets each column once.
// `ends` maps each returned value to its chain.
bool productRectangle(ArrayRef<Operation *> tiles, func::ReturnOp ret, SmallVectorImpl<Chain> &chains,
                      llvm::DenseMap<Value, unsigned> &ends, unsigned &rows, unsigned &columns) {
  for (Operation *tile : tiles) {
    if (auto pack = dyn_cast<PackFP8Op>(tile)) {
      if (!isa<BlockArgument>(pack.getInput()) || !pack.getInput().hasOneUse())
        return false;
      continue;
    }
    if (isa<SplatOp>(tile)) {
      // A literal belongs to the tails that multiply by it.
      if (!llvm::all_of(tile->getUsers(), [&](Operation *user) { return factorOf(user) == tile; }))
        return false;
      continue;
    }
    unsigned index = chains.size();
    SplatOp factor = factorOf(tile);
    if (isa<MXU1MatmulOp>(tile) && tile->getNumOperands() == 2) {
      chains.emplace_back();
    } else if (!isa<MXU1MatmulOp, ScaleOp, BiasOp, ReluOp>(tile) && !factor) {
      return false;
    } else {
      // A further product, or a tail operation, continues the chain whose end it alone reads.
      auto bias = dyn_cast<BiasOp>(tile);
      Value previous = tile->getOperand(isa<MXU1MatmulOp>(tile) ? 2
                                        : bias ? addendOf(bias) == bias.getInput()
                                               : factor && tile->getOperand(0) == factor.getResult());
      auto end = ends.find(previous);
      if (end == ends.end() || !previous.hasOneUse())
        return false;
      index = end->second;
      ends.erase(end);
    }
    Chain &chain = chains[index];
    if (isa<MXU1MatmulOp>(tile)) {
      Value activation = tile->getOperand(0), weight = tile->getOperand(1);
      if (!chain.tail.empty() || !isa<BlockArgument>(portOf(activation)) || !isa<BlockArgument>(weight))
        return false;
      chain.activations.push_back(activation);
      chain.weights.push_back(weight);
    } else {
      auto bias = dyn_cast<BiasOp>(tile);
      if (bias && !isa<BlockArgument>(addendOf(bias)))
        return false;
      chain.tail.push_back(tile);
    }
    ends[tile->getResult(0)] = index;
  }
  // Rows and columns are named by their first tile. No tile may serve two places.
  llvm::DenseMap<Value, unsigned> rowOf, columnOf;
  llvm::DenseSet<Value> placed;
  llvm::DenseSet<std::pair<unsigned, unsigned>> met;
  SmallVector<ArrayRef<Value>> rowTiles, columnTiles;
  for (Chain &chain : chains) {
    auto place = [&](ArrayRef<Value> operands, llvm::DenseMap<Value, unsigned> &known,
                     SmallVectorImpl<ArrayRef<Value>> &lines, unsigned &line) {
      auto [it, added] = known.try_emplace(operands.front(), lines.size());
      line = it->second;
      if (!added)
        return operands == lines[line];
      lines.push_back(operands);
      return llvm::all_of(operands, [&](Value tile) { return placed.insert(tile).second; });
    };
    if (chain.activations.size() != chains.front().activations.size() ||
        !place(chain.activations, rowOf, rowTiles, chain.row) ||
        !place(chain.weights, columnOf, columnTiles, chain.column) ||
        !met.insert({chain.row, chain.column}).second ||
        !llvm::equal(chain.tail, chains.front().tail,
                     [](Operation *a, Operation *b) { return a->getName() == b->getName(); }))
      return false;
  }
  rows = rowTiles.size();
  columns = columnTiles.size();
  llvm::DenseSet<Value> returned;
  return !chains.empty() && chains.size() == size_t(rows) * columns && ends.size() == chains.size() &&
         ret.getNumOperands() == chains.size() &&
         llvm::all_of(ret.getOperands(), [&](Value v) { return ends.count(v) && returned.insert(v).second; });
}

struct TileToVirtual : PassWrapper<TileToVirtual, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TileToVirtual)
  TileToVirtual() = default;
  TileToVirtual(const TileToVirtual &other) : PassWrapper(other) {}
  Option<std::string> abiReport{*this, "abi-report", llvm::cl::desc("Write the entry's DRAM ABI JSON")};
  Option<bool> shareInputs{*this, "share-inputs", llvm::cl::init(false),
                           llvm::cl::desc("Load each image input once, at its first use")};
  Option<uint64_t> windowBase{*this, "window-base", llvm::cl::init(AtlasBoundaryABI::kTileInputBase),
                              llvm::cl::desc("Start of the selected device window")};
  StringRef getArgument() const final { return "lower-atlas-tile-to-virtual"; }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<AtlasDialect, arith::ArithDialect, cf::ControlFlowDialect>();
  }
  void runOnOperation() override {
    ModuleOp module = getOperation();
    if (!llvm::hasSingleElement(module.getBody()->getOperations()) ||
        !isa<func::FuncOp>(module.getBody()->front())) {
      module.emitError("one functional tile entry required per program image");
      return signalPassFailure();
    }
    auto source = cast<func::FuncOp>(module.getBody()->front());
    if (!llvm::hasSingleElement(source.getBody()) ||
        !isa<func::ReturnOp>(source.front().getTerminator()) ||
        source.getNumResults() == 0) {
      source.emitError("expected a single tile block with returned results");
      return signalPassFailure();
    }
    SmallVector<Operation *> tiles, contractions;
    for (Operation &operation : source.front().without_terminator()) {
      if (!isa<MXU0MatmulOp, MXU1MatmulOp, ReluOp, PackFP8Op, ScaleOp, BiasOp,
               SplatOp, BinaryOp, UnaryOp, ReduceOp, TransposeOp>(operation)) {
        operation.emitError("unexpected operation in physical tile graph");
        return signalPassFailure();
      }
      tiles.push_back(&operation);
      if (isa<MXU0MatmulOp, MXU1MatmulOp>(operation))
        contractions.push_back(&operation);
    }
    llvm::DenseMap<unsigned, unsigned> weightProducer, partialProducer;
    if (failed(selectedReuse(module, contractions, weightProducer, partialProducer)))
      return signalPassFailure();
    llvm::DenseSet<unsigned> retainedPartials;
    for (const auto &entry : partialProducer)
      retainedPartials.insert(entry.second);
    auto ret = cast<func::ReturnOp>(source.front().getTerminator());
    // A product rectangle with more ports than the indexed windows hold is lowered as a loop where its layout
    // allows one. With one held line no tile is used again across lines, and straight code overlaps what the rounds
    // of a loop run one after another, so such a loop is only for ports that straight code cannot place in one frame.
    // A rectangle with a bias row past the indexed slots, or in those that the PACK scratch takes, is a loop too,
    // since a loop puts its bias rows first. Every other image is straight code.
    VirtualAllocationPlan plan;
    uint64_t slotWords = kAtlasBF16TileBytes / (kAtlasRegisterBytes / kAtlasRegisterWords);
    size_t inputSlots = plan.fixed().inputWindowWords / slotWords, rowSlots = inputSlots;
    if (llvm::any_of(tiles, [](Operation *op) { return isa<PackFP8Op>(op); }))
      rowSlots = (plan.fixed().packWord - plan.fixed().inputWord) / slotWords;
    bool beyond = source.getNumArguments() > inputSlots ||
                  source.getNumResults() > plan.fixed().outputWindowWords / slotWords;
    auto above = source.getArguments().drop_front(std::min<size_t>(rowSlots, source.getNumArguments()));
    bool rowAbove = llvm::any_of(above, [](Value v) { return isRow(v.getType()); });
    uint64_t last = windowBase + uint64_t(source.getNumArguments() + source.getNumResults()) * kAtlasBF16TileBytes +
                    kAtlasFrameGuardBytes - 1;
    bool placed = last / kAtlasFrameBytes == windowBase / kAtlasFrameBytes;
    if (beyond || rowAbove) {
      SmallVector<Chain> chains;
      llvm::DenseMap<Value, unsigned> ends;
      unsigned rows = 0, columns = 0;
      LoopLayout at;
      if (productRectangle(tiles, ret, chains, ends, rows, columns) &&
          (rowAbove || !placed || std::min(rows, columns) > 1) && layoutLoop(source, chains, rows, columns, at)) {
        if (failed(lowerLoop(module, source, chains, ends, at)))
          signalPassFailure();
        return;
      }
    }
    AtlasBoundaryABI abi;
    abi.inputBase = windowBase;
    abi.inputSlots = source.getNumArguments();
    abi.outputBase = abi.inputEnd();
    abi.outputSlots = source.getNumResults();
    if (abi.inputBase >= (uint64_t(1) << 32) ||
        abi.inputBase % kAtlasBF16TileBytes || failed(abi.verifySpans(source, false))) {
      source.emitError("tile entry requires an aligned, backed device window");
      return signalPassFailure();
    }
    llvm::json::Array inputs, outputs;
    for (auto [i, arg] : llvm::enumerate(source.getArguments())) {
      if (!isTile(arg.getType(), false) && !isTile(arg.getType(), true) && !isRow(arg.getType())) {
        source.emitError("invalid physical tile argument");
        return signalPassFailure();
      }
      inputs.push_back(abiSlot(i, abi.inputAddress(i), arg.getType(), holdsDenseRows(arg)));
    }
    for (auto [i, type] : llvm::enumerate(source.getResultTypes())) {
      if (!isTile(type, true) && !isTile(type, false)) {
        source.emitError("expected BF16 or FP8 result tiles");
        return signalPassFailure();
      }
      outputs.push_back(abiSlot(i, abi.outputAddress(i), type));
    }
    std::string name = source.getName().str();
    Location loc = source.getLoc();
    OpBuilder b(source);
    auto token = VirtualStateType::get(b.getContext());
    auto fp8 = VirtualFP8Type::get(b.getContext());
    auto bf16 = VirtualBF16Type::get(b.getContext());
    auto lowered = func::FuncOp::create(b, loc, name, b.getFunctionType({}, {token}));
    lowered->setAttr("atlas.input_dram_base", b.getI64IntegerAttr(abi.inputBase));
    lowered->setAttr("atlas.output_dram_base", b.getI64IntegerAttr(abi.outputBase));
    if (!module->hasAttr("atlas.explicit_partial_residency"))
      lowered->setAttr("atlas.retain_bf16_accumulators", b.getUnitAttr());
    if (llvm::any_of(tiles, [](Operation *op) { return isa<MXU0MatmulOp>(op); }))
      lowered->setAttr("atlas.explicit_weight_residency", b.getUnitAttr());
    b.setInsertionPointToStart(lowered.addEntryBlock());
    Value state = VirtualStartOp::create(b, loc, token).getNext();
    llvm::DenseMap<Value, Value> results;
    llvm::DenseMap<IntegerAttr, Value> factors;
    llvm::DenseMap<uint32_t, Value> packScales;
    SmallVector<Value> weights, partials;
    // Placed images bind one immutable input per port. Other callers can
    // leave repeated weight loads to the allocation-aware reuse pass.
    auto loadValue = [&](Value v) -> Value {
      if (auto arg = dyn_cast<BlockArgument>(v)) {
        unsigned i = arg.getArgNumber();
        if (isRow(v.getType())) {
          auto load = VirtualInputBF16RowOp::create(b, loc, token, bf16, state, i);
          state = load.getNext();
          return load.getValue();
        }
        if (isTile(v.getType(), true)) {
          auto load = VirtualInputBF16Op::create(b, loc, token, bf16, state, i);
          state = load.getNext();
          return load.getValue();
        }
        auto load = VirtualInputFP8Op::create(b, loc, token, fp8, state, i);
        state = load.getNext();
        return load.getValue();
      }
      return results.lookup(v);
    };
    auto valueOf = [&](Value v) -> Value {
      if (!shareInputs || !isa<BlockArgument>(v))
        return loadValue(v);
      auto [it, inserted] = results.try_emplace(v);
      if (inserted)
        it->second = loadValue(v);
      return it->second;
    };
    for (auto *tile : tiles) {
      loc = tile->getLoc();
      if (auto relu = dyn_cast<ReluOp>(tile)) {
        auto lowered = VirtualVPUUnaryOp::create(b, loc, bf16, valueOf(relu.getInput()),
                                                  b.getStringAttr("relu"));
        results[relu.getResult()] = lowered.getDst();
        continue;
      }
      if (auto pack = dyn_cast<PackFP8Op>(tile)) {
        Value input = valueOf(pack.getInput());
        if (holdsDenseRows(pack.getInput())) {
          // Equal scales share one register.
          Value &scale = packScales[pack.getScaleCode()];
          if (!scale)
            scale = arith::ConstantIntOp::create(b, loc, pack.getScaleCode(), 32);
          results[pack.getResult()] = VirtualRawPackFP8Op::create(b, loc, fp8, input, scale).getResult();
          continue;
        }
        results[pack.getResult()] = VirtualPackFP8Op::create(b, loc, fp8, input, pack.getScaleCodeAttr()).getResult();
        continue;
      }
      if (auto transpose = dyn_cast<TransposeOp>(tile)) {
        results[transpose.getResult()] = VirtualXLUTransposeOp::create(
            b, loc, fp8, valueOf(transpose.getInput())).getDst();
        continue;
      }
      if (auto splat = dyn_cast<SplatOp>(tile)) {
        // Equal literals share one load, as scale factors do.
        Value &factor = factors[splat.getBitsAttr()];
        if (!factor)
          factor = VirtualVPUSplatOp::create(b, loc, bf16, splat.getBitsAttr()).getDst();
        results[splat.getResult()] = factor;
        continue;
      }
      if (auto binary = dyn_cast<BinaryOp>(tile)) {
        Value lhs = valueOf(binary.getLhs());
        Value rhs = binary.getLhs() == binary.getRhs() ? lhs : valueOf(binary.getRhs());
        results[binary.getResult()] = VirtualVPUBinaryOp::create(b, loc, bf16, lhs, rhs, binary.getKind()).getDst();
        continue;
      }
      if (auto unary = dyn_cast<UnaryOp>(tile)) {
        results[unary.getResult()] = VirtualVPUUnaryOp::create(
            b, loc, bf16, valueOf(unary.getInput()), unary.getKind()).getDst();
        continue;
      }
      if (auto reduce = dyn_cast<ReduceOp>(tile)) {
        results[reduce.getResult()] = VirtualVPUReduceOp::create(
            b, loc, bf16, valueOf(reduce.getInput()), reduce.getKind()).getDst();
        continue;
      }
      if (auto scale = dyn_cast<ScaleOp>(tile)) {
        Value input = valueOf(scale.getInput());
        auto bits = scale.getImmediateBitsAttr();
        Value &factor = factors[bits];
        if (!factor)
          factor = VirtualVPUSplatOp::create(b, loc, bf16, bits).getDst();
        results[scale.getResult()] = VirtualVPUBinaryOp::create(b, loc, bf16, input, factor, "mul").getDst();
        continue;
      }
      if (auto bias = dyn_cast<BiasOp>(tile)) {
        Value input = valueOf(bias.getInput());
        Value addend = valueOf(bias.getBias());
        results[bias.getResult()] = VirtualVPUBinaryOp::create(b, loc, bf16, input, addend, "add").getDst();
        continue;
      }
      unsigned index = weights.size();
      unsigned unit = isa<MXU0MatmulOp>(tile) ? 0 : 1;
      auto wType = VirtualMXUWeightType::get(b.getContext(), unit);
      auto aType = VirtualMXUAccType::get(b.getContext(), unit);
      Value activation = valueOf(tile->getOperand(0));
      Value weight;
      if (auto previous = weightProducer.find(index); previous != weightProducer.end()) {
        weight = weights[previous->second];
      } else {
        Value sourceWeight = valueOf(tile->getOperand(1));
        auto load = VirtualMXULoadWeightOp::create(b, loc, token, wType, state, sourceWeight, unit);
        state = load.getNext();
        weight = load.getWeight();
      }
      weights.push_back(weight);
      Value acc;
      if (tile->getNumOperands() == 3) {
        if (auto retained = partialProducer.find(index); retained != partialProducer.end()) {
          acc = partials[retained->second];
        } else {
          auto previous = valueOf(tile->getOperand(2));
          auto seed = VirtualMXULoadAccBF16Op::create(b, loc, token, aType, state, previous, unit);
          state = seed.getNext();
          acc = seed.getAcc();
        }
        auto step = VirtualMXUAccumulateOp::create(b, loc, token, aType, state,
                                                   activation, weight, acc);
        state = step.getNext();
        acc = step.getNextAcc();
      } else {
        auto reset = VirtualMXUResetOp::create(b, loc, token, aType, state, activation, weight);
        state = reset.getNext();
        acc = reset.getAcc();
      }
      partials.push_back(acc);
      if (!retainedPartials.contains(index)) {
        auto read = VirtualMXUReadoutBF16Op::create(b, loc, token, bf16, state, acc);
        state = read.getNext();
        results[tile->getResult(0)] = read.getValue();
      }
    }
    for (auto [i, operand] : llvm::enumerate(ret.getOperands())) {
      auto value = valueOf(operand);
      if (isTile(operand.getType(), true)) {
        state = VirtualOutputBF16Op::create(b, loc, token, state, value, i).getNext();
      } else {
        auto address = arith::ConstantIntOp::create(b, loc, int64_t(abi.outputAddress(i)), 32);
        auto bytes = arith::ConstantIntOp::create(b, loc, kAtlasRegisterBytes, 32);
        state = VirtualDMAStoreFP8Op::create(b, loc, token, state, value, address, bytes).getNext();
      }
    }
    func::ReturnOp::create(b, loc, ValueRange(state));
    source.erase();
    if (failed(report(module, name, std::move(inputs), std::move(outputs))))
      signalPassFailure();
  }

  LogicalResult report(ModuleOp module, StringRef name, llvm::json::Array inputs, llvm::json::Array outputs,
                       std::optional<llvm::json::Object> loop = std::nullopt) {
    if (abiReport.empty())
      return success();
    std::error_code ec;
    llvm::raw_fd_ostream file(abiReport, ec, llvm::sys::fs::OF_Text);
    if (ec)
      return module.emitError("cannot create ABI report: ") << ec.message();
    llvm::json::Object record{{"schema", "atlas.oot.tile-abi.v1"}, {"entry", name},
                              {"inputs", std::move(inputs)}, {"outputs", std::move(outputs)}};
    if (loop)
      record["loop"] = std::move(*loop);
    file << llvm::formatv("{0:2}\n", llvm::json::Value(std::move(record)));
    return success();
  }

  // Where a product rectangle lies in the frame, and what each round of its loop reads.
  struct LoopLayout {
    unsigned steps = 0, held = 0, streamed = 0;
    bool holdRows = false, fixed = true;  // the epilogue is fixed when no immediate or bias changes along the stream
    SmallVector<Value> heldTiles, streamedTiles;
    SmallVector<const Chain *> grid;  // the chain of held line h and streamed line s, at h * streamed + s
    uint64_t heldBytes = 0, streamedBytes = 0, heldBase = 0, streamedBase = 0, biasBase = 0, outputBase = 0;
    llvm::DenseMap<Value, unsigned> rowSlot, tileSlot;  // a bias is a row in an indexed slot, or a whole tile
    SmallVector<uint64_t> address;                      // of each port, by argument
  };

  // The builder of a looped image, with the state token that its operations thread.
  struct LoopCode {
    OpBuilder b;
    Location loc;
    Type token, fp8, bf16;
    Value state, biasAt;
    Value constant(uint64_t value) { return arith::ConstantIntOp::create(b, loc, int64_t(value), 32); }
    Value offset(Value base, uint64_t bytes) {
      return bytes ? Value(arith::AddIOp::create(b, loc, base, constant(bytes))) : base;
    }
    // Load one operand tile from its port, through its pack when the pack is in the image.
    Value loadTile(Value tile, Value at) {
      if (auto pack = tile.getDefiningOp<PackFP8Op>()) {
        auto load =
            VirtualDMALoadBF16Op::create(b, pack.getLoc(), token, bf16, state, at, constant(kAtlasBF16TileBytes));
        state = load.getNext();
        if (holdsDenseRows(pack.getInput()))
          return VirtualRawPackFP8Op::create(b, pack.getLoc(), fp8, load.getValue(), constant(pack.getScaleCode()))
              .getResult();
        return VirtualPackFP8Op::create(b, pack.getLoc(), fp8, load.getValue(), pack.getScaleCodeAttr()).getResult();
      }
      auto load = VirtualDMALoadFP8Op::create(b, loc, token, fp8, state, at, constant(kAtlasRegisterBytes));
      state = load.getNext();
      return load.getValue();
    }
  };

  // Lay out a looped image, or return false: the smaller operand is held, and the ranges follow each other in the
  // frame as bias rows, held tiles, streamed tiles, bias tiles, and results. Each operand is all packed or all plain,
  // each port is one operand, and the bias rows fit the indexed input window.
  bool layoutLoop(func::FuncOp source, ArrayRef<Chain> chains, unsigned rows, unsigned columns,
                           LoopLayout &at) {
    at.steps = chains.front().activations.size();
    at.holdRows = rows <= columns;
    at.held = at.holdRows ? rows : columns;
    at.streamed = at.holdRows ? columns : rows;
    at.heldTiles.resize(at.held * at.steps);
    at.streamedTiles.resize(at.streamed * at.steps);
    at.grid.resize(at.held * at.streamed);
    for (const Chain &chain : chains) {
      unsigned h = at.holdRows ? chain.row : chain.column, s = at.holdRows ? chain.column : chain.row;
      at.grid[h * at.streamed + s] = &chain;
      for (unsigned k = 0; k < at.steps; ++k) {
        at.heldTiles[h * at.steps + k] = (at.holdRows ? chain.activations : chain.weights)[k];
        at.streamedTiles[s * at.steps + k] = (at.holdRows ? chain.weights : chain.activations)[k];
      }
    }
    // One stride for each range: a packed range reads BF16 tiles, a plain one FP8 tiles.
    auto stride = [&](ArrayRef<Value> tiles, uint64_t &bytes) {
      bytes = portOf(tiles.front()) == tiles.front() ? kAtlasRegisterBytes : kAtlasBF16TileBytes;
      return llvm::all_of(tiles, [&](Value tile) { return (portOf(tile) == tile) == (bytes == kAtlasRegisterBytes); });
    };
    if (!stride(at.heldTiles, at.heldBytes) || !stride(at.streamedTiles, at.streamedBytes))
      return false;
    auto sameTail = [](const Chain *a, const Chain *b) {
      return llvm::equal(a->tail, b->tail, [](Operation *x, Operation *y) {
        auto one = dyn_cast<BiasOp>(x), other = dyn_cast<BiasOp>(y);
        SplatOp factor = factorOf(x), with = factorOf(y);
        return x->getAttrDictionary() == y->getAttrDictionary() &&
               (!one || (addendOf(one) == addendOf(other) &&
                         (addendOf(one) == one.getInput()) == (addendOf(other) == other.getInput()))) &&
               (!factor || (factor.getBitsAttr() == with.getBitsAttr() &&
                            (x->getOperand(0) == factor.getResult()) == (y->getOperand(0) == with.getResult())));
      });
    };
    for (unsigned h = 0; h < at.held; ++h)
      for (unsigned s = 1; s < at.streamed; ++s)
        at.fixed &= sameTail(at.grid[h * at.streamed], at.grid[h * at.streamed + s]);
    at.address.assign(source.getNumArguments(), 0);
    for (const Chain &chain : chains)
      for (Operation *op : chain.tail)
        if (auto bias = dyn_cast<BiasOp>(op)) {
          if (!isRow(addendOf(bias).getType()))
            at.tileSlot.try_emplace(addendOf(bias), at.tileSlot.size());
          else if (at.rowSlot.try_emplace(addendOf(bias), at.rowSlot.size()).second)
            at.address[cast<BlockArgument>(addendOf(bias)).getArgNumber()] =
                windowBase + (at.rowSlot.size() - 1) * kAtlasBF16TileBytes;
        }
    at.heldBase = windowBase + at.rowSlot.size() * kAtlasBF16TileBytes;
    at.streamedBase = llvm::alignTo(at.heldBase + at.heldTiles.size() * at.heldBytes, at.streamedBytes);
    at.biasBase =
        llvm::alignTo(at.streamedBase + at.streamedTiles.size() * at.streamedBytes, kAtlasBF16TileBytes);
    at.outputBase = at.biasBase + at.tileSlot.size() * uint64_t(kAtlasBF16TileBytes);
    for (auto [tile, slot] : at.tileSlot)
      at.address[cast<BlockArgument>(tile).getArgNumber()] = at.biasBase + slot * uint64_t(kAtlasBF16TileBytes);
    for (auto [i, tile] : llvm::enumerate(at.heldTiles))
      at.address[cast<BlockArgument>(portOf(tile)).getArgNumber()] = at.heldBase + i * at.heldBytes;
    for (auto [i, tile] : llvm::enumerate(at.streamedTiles))
      at.address[cast<BlockArgument>(portOf(tile)).getArgNumber()] = at.streamedBase + i * at.streamedBytes;
    VirtualAllocationPlan plan;
    bool packed = at.heldBytes != kAtlasRegisterBytes || at.streamedBytes != kAtlasRegisterBytes;
    uint64_t rowWindow = (packed ? plan.fixed().packWord - plan.fixed().inputWord : plan.fixed().inputWindowWords) *
                         uint64_t(kAtlasRegisterBytes / kAtlasRegisterWords) / kAtlasBF16TileBytes;
    return !llvm::is_contained(at.address, 0) && at.rowSlot.size() <= rowWindow &&
           windowBase % kAtlasBF16TileBytes == 0 &&
           at.outputBase + chains.size() * kResultStep + kAtlasFrameGuardBytes <= (uint64_t(1) << 32);
  }

  // One round: each K step loads its streamed tile once and advances the partial of every held line.
  SmallVector<Value> emitRound(LoopCode &c, const LoopLayout &at, ArrayRef<Value> slots, Value streamedAt) {
    auto wType = VirtualMXUWeightType::get(c.b.getContext(), 1);
    auto aType = VirtualMXUAccType::get(c.b.getContext(), 1);
    SmallVector<Value> partials(at.held);
    for (unsigned k = 0; k < at.steps; ++k) {
      Value tile = c.loadTile(at.streamedTiles[k], c.offset(streamedAt, k * at.streamedBytes));
      for (unsigned h = 0; h < at.held; ++h) {
        auto restore = VirtualRestoreOp::create(c.b, c.loc, c.token, c.fp8, c.state, slots[h * at.steps + k]);
        c.state = restore.getNext();
        Value activation = at.holdRows ? restore.getValue() : tile, weight = at.holdRows ? tile : restore.getValue();
        auto load = VirtualMXULoadWeightOp::create(c.b, c.loc, c.token, wType, c.state, weight, 1);
        c.state = load.getNext();
        Value acc;
        if (k) {
          auto seed = VirtualMXULoadAccBF16Op::create(c.b, c.loc, c.token, aType, c.state, partials[h], 1);
          auto step = VirtualMXUAccumulateOp::create(c.b, c.loc, c.token, aType, seed.getNext(), activation,
                                                     load.getWeight(), seed.getAcc());
          c.state = step.getNext();
          acc = step.getNextAcc();
        } else {
          auto reset = VirtualMXUResetOp::create(c.b, c.loc, c.token, aType, c.state, activation, load.getWeight());
          c.state = reset.getNext();
          acc = reset.getAcc();
        }
        auto read = VirtualMXUReadoutBF16Op::create(c.b, c.loc, c.token, c.bf16, c.state, acc);
        c.state = read.getNext();
        partials[h] = read.getValue();
      }
    }
    return partials;
  }

  // A bias row comes from its indexed slot, and a bias tile from its port.
  Value loadBias(LoopCode &c, const LoopLayout &at, BiasOp bias) {
    if (isRow(addendOf(bias).getType())) {
      auto load = VirtualInputBF16RowOp::create(c.b, bias.getLoc(), c.token, c.bf16, c.state,
                                                at.rowSlot.lookup(addendOf(bias)));
      c.state = load.getNext();
      return load.getValue();
    }
    Value from = c.offset(c.biasAt, at.tileSlot.lookup(addendOf(bias)) * uint64_t(kAtlasBF16TileBytes));
    auto load = VirtualDMALoadBF16Op::create(c.b, bias.getLoc(), c.token, c.bf16, c.state, from,
                                             c.constant(kAtlasBF16TileBytes));
    c.state = load.getNext();
    return load.getValue();
  }

  // The epilogue of one chain. Equal immediates and biases are loaded once, in `factors` and `biases`.
  Value emitEpilogue(LoopCode &c, const LoopLayout &at, const Chain *chain, Value value,
                     llvm::DenseMap<Attribute, Value> &factors, llvm::DenseMap<Value, Value> &biases) {
    for (Operation *op : chain->tail) {
      if (auto scale = dyn_cast<ScaleOp>(op)) {
        Value &factor = factors[scale.getImmediateBitsAttr()];
        if (!factor)
          factor = VirtualVPUSplatOp::create(c.b, op->getLoc(), c.bf16, scale.getImmediateBitsAttr()).getDst();
        value = VirtualVPUBinaryOp::create(c.b, op->getLoc(), c.bf16, value, factor, "mul").getDst();
      } else if (SplatOp splat = factorOf(op)) {
        Value &factor = factors[splat.getBitsAttr()];
        if (!factor)
          factor = VirtualVPUSplatOp::create(c.b, splat->getLoc(), c.bf16, splat.getBitsAttr()).getDst();
        // The product keeps the order of its operands.
        bool first = op->getOperand(0) == splat.getResult();
        value = VirtualVPUBinaryOp::create(c.b, op->getLoc(), c.bf16, first ? factor : value, first ? value : factor, "mul")
                    .getDst();
      } else if (auto bias = dyn_cast<BiasOp>(op)) {
        Value &row = biases[addendOf(bias)];
        if (!row)
          row = loadBias(c, at, bias);
        // The sum keeps the order of its operands.
        bool first = addendOf(bias) == bias.getInput();
        value = VirtualVPUBinaryOp::create(c.b, op->getLoc(), c.bf16, first ? row : value, first ? value : row, "add")
                    .getDst();
      } else {
        value = VirtualVPUUnaryOp::create(c.b, op->getLoc(), c.bf16, value, c.b.getStringAttr("relu")).getDst();
      }
    }
    return value;
  }

  // Lower a product rectangle as one loop. The smaller operand is held in VMEM slots and the other one is
  // streamed, one tile at a time, along the loop. Each streamed tile meets every held line before the next one
  // loads, so each port is loaded once. Every chain keeps its own BF16 partial, read out and seeded again at
  // each K step in ascending order, as its placed tiles are. Ports take contiguous addresses: bias rows in
  // indexed slots, then the held tiles, the streamed tiles, the bias tiles, and the results, kResultStep apart.
  LogicalResult lowerLoop(ModuleOp module, func::FuncOp source, ArrayRef<Chain> chains,
                          const llvm::DenseMap<Value, unsigned> &ends, const LoopLayout &at) {
    auto ret = cast<func::ReturnOp>(source.front().getTerminator());
    uint64_t outputBytes = chains.size() * kResultStep;
    llvm::json::Array inputs, outputs;
    for (auto [i, arg] : llvm::enumerate(source.getArguments()))
      inputs.push_back(abiSlot(i, at.address[i], arg.getType(), holdsDenseRows(arg)));
    for (auto [i, operand] : llvm::enumerate(ret.getOperands())) {
      const Chain &chain = chains[ends.lookup(operand)];
      unsigned h = at.holdRows ? chain.row : chain.column, s = at.holdRows ? chain.column : chain.row;
      outputs.push_back(abiSlot(i, at.outputBase + (uint64_t(h) * at.streamed + s) * kResultStep,
                                operand.getType()));
    }

    std::string name = source.getName().str();
    Location loc = source.getLoc();
    OpBuilder builder(source);
    LoopCode c{builder, loc, VirtualStateType::get(builder.getContext()), VirtualFP8Type::get(builder.getContext()),
               VirtualBF16Type::get(builder.getContext()), Value(), Value()};
    OpBuilder &b = c.b;
    Type token = c.token, i32 = b.getI32Type();
    auto lowered = func::FuncOp::create(b, loc, name, b.getFunctionType({}, {token}));
    lowered->setAttr("atlas.input_dram_base", b.getI64IntegerAttr(windowBase));
    lowered->setAttr("atlas.output_dram_base", b.getI64IntegerAttr(at.outputBase));
    lowered->setAttr("atlas.output_dram_bytes", b.getI64IntegerAttr(outputBytes));
    lowered->setAttr(kAtlasProductLoop, b.getUnitAttr());
    auto block = [&](ArrayRef<Type> types) {
      Block *added = lowered.addBlock();
      for (Type type : types)
        added->addArgument(type, loc);
      return added;
    };
    Block *entry = lowered.addEntryBlock();
    Block *header = block({token, i32, i32, i32}), *body = block({token});
    SmallVector<Block *> cases;  // one epilogue block for each streamed line, and the test after each but the last
    for (unsigned s = 0; !at.fixed && s + 1 < at.streamed; ++s)
      cases.append({block({token}), block({token})});
    Block *next = block({token}), *done = block({token});

    // Entry: the held tiles go to their VMEM slots, and what every round reads is loaded once.
    b.setInsertionPointToStart(entry);
    c.state = VirtualStartOp::create(b, loc, token).getNext();
    SmallVector<Value> slots;
    for (unsigned i = 0; i < at.heldTiles.size(); ++i)
      slots.push_back(VirtualSlotOp::create(b, loc, VirtualSpillType::get(b.getContext()), "fp8",
                                            kAtlasRegisterWords, uint32_t(-1), "scratch").getSlot());
    // Each held tile has its own constant, so it can move as a port of its own. The other ranges have one base each.
    c.biasAt = at.tileSlot.empty() ? Value() : c.constant(at.biasBase);
    for (auto [i, tile] : llvm::enumerate(at.heldTiles)) {
      Value held = c.loadTile(tile, c.constant(at.heldBase + i * at.heldBytes));
      c.state = VirtualSaveOp::create(b, loc, token, c.state, slots[i], held).getNext();
    }
    llvm::DenseMap<Value, Value> fixedRows;
    if (at.fixed)
      for (unsigned h = 0; h < at.held; ++h)
        for (Operation *op : at.grid[h * at.streamed]->tail)
          if (auto bias = dyn_cast<BiasOp>(op); bias && !fixedRows.count(addendOf(bias)))
            fixedRows[addendOf(bias)] = loadBias(c, at, bias);
    cf::BranchOp::create(b, loc, header,
                         ValueRange{c.state, c.constant(0), c.constant(at.streamedBase), c.constant(at.outputBase)});

    Value round = header->getArgument(1), streamedAt = header->getArgument(2), resultAt = header->getArgument(3);
    b.setInsertionPointToStart(header);
    Value more = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ult, round, c.constant(at.streamed));
    cf::CondBranchOp::create(b, loc, more, body, ValueRange{header->getArgument(0)}, done,
                             ValueRange{header->getArgument(0)});

    b.setInsertionPointToStart(body);
    c.state = body->getArgument(0);
    SmallVector<Value> partials = emitRound(c, at, slots, streamedAt);
    // Finish and store every held line of one streamed line, then go on to the next round.
    auto store = [&](unsigned s) {
      llvm::DenseMap<Attribute, Value> factors;
      llvm::DenseMap<Value, Value> biases = fixedRows;
      for (unsigned h = 0; h < at.held; ++h) {
        Value value = emitEpilogue(c, at, at.grid[h * at.streamed + s], partials[h], factors, biases);
        Value to = c.offset(resultAt, uint64_t(h) * at.streamed * kResultStep);
        c.state = VirtualDMAStoreBF16Op::create(b, loc, token, c.state, value, to, c.constant(kAtlasBF16TileBytes))
                      .getNext();
      }
      cf::BranchOp::create(b, loc, next, ValueRange{c.state});
    };
    for (unsigned s = 0; !at.fixed && s + 1 < at.streamed; ++s) {
      Value is = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, round, c.constant(s));
      cf::CondBranchOp::create(b, loc, is, cases[2 * s], ValueRange{c.state}, cases[2 * s + 1], ValueRange{c.state});
      b.setInsertionPointToStart(cases[2 * s]);
      c.state = cases[2 * s]->getArgument(0);
      store(s);
      b.setInsertionPointToStart(cases[2 * s + 1]);
      c.state = cases[2 * s + 1]->getArgument(0);
    }
    store(at.fixed ? 0 : at.streamed - 1);

    b.setInsertionPointToStart(next);
    Value one = arith::AddIOp::create(b, loc, round, c.constant(1));
    cf::BranchOp::create(b, loc, header,
                         ValueRange{next->getArgument(0), one, c.offset(streamedAt, at.steps * at.streamedBytes),
                                    c.offset(resultAt, kResultStep)});
    b.setInsertionPointToStart(done);
    func::ReturnOp::create(b, loc, ValueRange(done->getArgument(0)));
    source.erase();
    // The loop walks these ranges from one base each, so a linker that moves the ports moves each range as one.
    llvm::json::Object loop{{"rounds", at.streamed}, {"held_lines", at.held}, {"steps", at.steps},
                            {"streamed_base", at.streamedBase},
                            {"streamed_bytes", at.streamedTiles.size() * at.streamedBytes},
                            {"bias_base", at.biasBase}, {"bias_bytes", at.outputBase - at.biasBase},
                            {"output_base", at.outputBase}, {"output_bytes", outputBytes}};
    return report(module, name, std::move(inputs), std::move(outputs), std::move(loop));
  }
};
}
void mlir::atlas_tile::registerTileToVirtualPass() {
  PassRegistration<TileToVirtual>();
}
