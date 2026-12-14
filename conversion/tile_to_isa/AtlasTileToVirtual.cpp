// Bind a functional tile graph to the Atlas DRAM ABI and versioned MXU state.
// The existing allocator, scheduler and ISA lowerer consume this virtual IR.
#include "Atlas/AtlasBoundaryABI.h"
#include "Atlas/AtlasOps.h"
#include "AtlasTile/AtlasTile.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/Pass/Pass.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"

using namespace mlir;
using namespace mlir::atlas;
using namespace mlir::atlas_tile;

namespace {
struct Matmul {
  Value activation, weight, partial, result;
  unsigned unit;
};

std::optional<Matmul> asMatmul(Operation *op) {
  if (auto tile = dyn_cast_or_null<MXU0MatmulOp>(op))
    return Matmul{tile.getActivation(), tile.getWeight(), tile.getPartial(), tile.getResult(), 0};
  if (auto tile = dyn_cast_or_null<MXU1MatmulOp>(op))
    return Matmul{tile.getActivation(), tile.getWeight(), tile.getPartial(), tile.getResult(), 1};
  return std::nullopt;
}

bool isTile(Type type, bool bf16) {
  auto t = dyn_cast<RankedTensorType>(type);
  return t && t.getShape() == ArrayRef<int64_t>({kAtlasTileSide, kAtlasTileSide}) && !t.getEncoding() &&
         (bf16 ? t.getElementType().isBF16() : isa<Float8E4M3FNType>(t.getElementType()));
}

llvm::json::Object abiSlot(unsigned index, uint64_t address, bool bf16) {
  return llvm::json::Object{{"index", index}, {"address", address},
          {"bytes", bf16 ? kAtlasBF16TileBytes : kAtlasRegisterBytes},
          {"dtype", bf16 ? "bf16" : "fp8_e4m3fn"},
          {"layout", bf16 ? "bf16_column_halves" : "row_major"}};
}

struct TileToVirtual : PassWrapper<TileToVirtual, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TileToVirtual)
  TileToVirtual() = default;
  TileToVirtual(const TileToVirtual &other) : PassWrapper(other) {}
  Option<std::string> abiReport{*this, "abi-report", llvm::cl::desc("Write the entry's DRAM ABI JSON")};
  Option<uint64_t> windowBase{*this, "window-base", llvm::cl::init(AtlasBoundaryABI::kTileInputBase),
                              llvm::cl::desc("Start of the selected device window")};
  Option<std::string> readout{*this, "authored-readout",
                              llvm::cl::desc("Packed contraction boundary and terminal arithmetic")};
  Option<unsigned> loadSides{*this, "load-sides", llvm::cl::init(0),
                             llvm::cl::desc("Resident side slots initialized by this image (bit mask)")};
  Option<unsigned> tileCount{*this, "tile-count", llvm::cl::init(1),
                             llvm::cl::desc("Consecutive packed tiles streamed by one counted loop")};
  Option<bool> streamSides{*this, "stream-sides", llvm::cl::init(false),
                           llvm::cl::desc("Each streamed tile loads its own operands and side vectors inside the loop")};
  Option<bool> sharedActivations{*this, "shared-activations", llvm::cl::init(false),
                                 llvm::cl::desc("Streamed tiles share one set of activation panels")};
  Option<unsigned> rowGroups{*this, "row-groups", llvm::cl::init(1),
                             llvm::cl::desc("Consecutive activation groups, each streamed over every tile by an "
                                            "outer counted loop")};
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
      source.emitError("expected a single tile block with returned BF16 results");
      return signalPassFailure();
    }
    auto ret = cast<func::ReturnOp>(source.front().getTerminator());
    const bool packed = !readout.empty();
    const bool scoreScale = readout == "qk_scale";
    if (loadSides >= (1u << kAtlasContractionSideSlots) || (!packed && loadSides) || !tileCount ||
        (!packed && tileCount != 1) || !rowGroups || (rowGroups > 1 && !sharedActivations) ||
        (streamSides && (!loadSides || readout == "partial")) || (sharedActivations && !streamSides) ||
        (packed &&
        ((scoreScale && source.getNumResults() != 1) ||
         !llvm::all_of(ret.getOperands(), [](Value v) { return asMatmul(v.getDefiningOp()).has_value(); }) ||
         (readout != "partial" && readout != "scale" && readout != "bias" && !scoreScale)))) {
      source.emitError("invalid authored contraction readout");
      return signalPassFailure();
    }
    const unsigned sideCount = readout == "bias" ? 2 : (readout == "scale" || scoreScale);
    AtlasBoundaryABI abi;
    abi.inputBase = windowBase;
    abi.inputSlots = source.getNumArguments();
    abi.outputSlots = source.getNumResults() * tileCount * rowGroups;
    SmallVector<uint64_t> addresses(source.getNumArguments());
    uint64_t cursor = abi.inputBase;
    llvm::json::Array inputs, outputs, sideLoads;
    SmallVector<uint64_t, kAtlasContractionSideSlots> sideAddresses(kAtlasContractionSideSlots);
    // Without streamed sides, one shared side-vector frame follows all tiles
    // and is loaded once. With them, shared activation panels come first, and
    // each slice's frame ends with that slice's vectors, reloaded per slice;
    // the ABI lists the last slice's as resident.
    llvm::SmallDenseSet<unsigned> shared;
    if (sharedActivations)
      for (auto &op : source.front().without_terminator())
        if (auto tile = asMatmul(&op))
          if (auto arg = dyn_cast<BlockArgument>(tile->activation))
            shared.insert(arg.getArgNumber());
    auto layoutSides = [&](bool first, bool last) {
      for (unsigned index = 0; index < kAtlasContractionSideSlots; ++index) {
        if (!(loadSides & (1u << index)))
          continue;
        if (first)
          sideAddresses[index] = cursor;
        if (last)
          sideLoads.push_back(llvm::json::Object{{"slot", index}, {"address", cursor}});
        inputs.push_back(llvm::json::Object{
            {"index", inputs.size()}, {"address", cursor}, {"bytes", kAtlasContractionSideBytes},
            {"dtype", "bf16"}, {"layout", "channels"}});
        cursor += kAtlasContractionSideBytes;
      }
    };
    for (auto arg : source.getArguments())
      if (!isTile(arg.getType(), false) && !isTile(arg.getType(), true)) {
        source.emitError("invalid physical tile argument");
        return signalPassFailure();
      }
    auto layoutArgs = [&](bool sharedArgs, bool first) {
      for (auto arg : source.getArguments()) {
        if (shared.contains(arg.getArgNumber()) != sharedArgs)
          continue;
        const bool wide = isTile(arg.getType(), true);
        if (first)
          addresses[arg.getArgNumber()] = cursor;
        inputs.push_back(abiSlot(inputs.size(), cursor, wide));
        cursor += packed && !wide ? kAtlasRegisterBytes : kAtlasBF16TileBytes;
      }
    };
    for (unsigned group = 0; group < rowGroups; ++group)
      layoutArgs(true, !group);
    const uint64_t groupStride = (cursor - abi.inputBase) / rowGroups;
    const uint64_t streamBase = cursor;
    for (unsigned tile = 0; tile < tileCount; ++tile) {
      layoutArgs(false, !tile);
      if (streamSides)
        layoutSides(!tile, tile + 1 == tileCount);
    }
    const uint64_t inputStride = (cursor - streamBase) / tileCount;
    if (!streamSides)
      layoutSides(true, true);
    abi.outputBase = cursor;
    if (abi.inputBase >= (uint64_t(1) << 32) ||
        abi.inputBase % kAtlasBF16TileBytes ||
        (packed ? !atlasDMAMemorySpan(abi.inputBase, abi.outputEnd() - abi.inputBase)
                : failed(abi.verifySpans(source, false)))) {
      source.emitError("tile entry requires an aligned, backed device window");
      return signalPassFailure();
    }
    for (auto type : source.getResultTypes())
      if (!isTile(type, true)) {
        source.emitError("expected BF16 result tiles");
        return signalPassFailure();
      }
    for (unsigned i = 0; i < abi.outputSlots; ++i)
      outputs.push_back(abiSlot(i, abi.outputAddress(i), true));
    std::string name = source.getName().str();
    Location loc = source.getLoc();
    OpBuilder b(source);
    auto token = VirtualStateType::get(b.getContext());
    auto fp8 = VirtualFP8Type::get(b.getContext());
    auto bf16 = VirtualBF16Type::get(b.getContext());
    auto lowered = func::FuncOp::create(b, loc, name, b.getFunctionType({}, {token}));
    lowered->setAttr("atlas.input_dram_base", b.getI64IntegerAttr(abi.inputBase));
    lowered->setAttr("atlas.output_dram_base", b.getI64IntegerAttr(abi.outputBase));
    if (packed) {
      // Independent output tiles of one image occupy consecutive BF16 frames,
      // repeated for each streamed tile.
      lowered->setAttr("atlas.output_dram_bytes",
                       b.getI64IntegerAttr(int64_t(tileCount) * rowGroups * source.getNumResults() *
                                           kAtlasBF16TileBytes));
      lowered->setAttr("atlas.contraction_side_frame", b.getUnitAttr());
    }
    lowered->setAttr("atlas.retain_bf16_accumulators", b.getUnitAttr());
    b.setInsertionPointToStart(lowered.addEntryBlock());
    Value state = VirtualStartOp::create(b, loc, token).getNext();
    auto slot = [&](StringRef kind, unsigned words, int32_t word, StringRef purpose, bool pinned) {
      return VirtualSlotOp::create(b, loc, VirtualSpillType::get(b.getContext()), kind,
                                  words, word, purpose, pinned).getSlot();
    };
    SmallVector<Value, kAtlasContractionSideSlots> sideSlots;
    for (unsigned index = 0; packed && index < kAtlasContractionSideSlots; ++index)
      sideSlots.push_back(slot("bf16", kAtlasBF16TileWords,
          kAtlasContractionSideWord + index * kAtlasBF16TileWords,
          loadSides & (1u << index) ? "contraction_side_init" : "contraction_side", true));
    llvm::DenseMap<Value, Value> results;
    auto constant = [&](uint64_t value) {
      return arith::ConstantIntOp::create(b, loc, int64_t(value), 32).getResult();
    };
    auto streamed = [&](Value pointer, uint64_t address, uint64_t base) -> Value {
      if (!pointer)
        return constant(address);
      if (address == base)
        return pointer;
      return arith::AddIOp::create(b, loc, pointer, constant(address - base));
    };
    Value channels, rows;
    if (loadSides) {
      channels = slot("fp8", kAtlasRegisterWords, -1, "scratch", false);
      rows = slot("bf16", kAtlasBF16TileWords, -1, "scratch", false);
    }
    auto expandSides = [&](Value pointer) {
      Value initialized = VirtualVPUSplatOp::create(b, loc, bf16, 0).getDst();
      constexpr unsigned rowBytes = kAtlasContractionSideBytes / 2;
      constexpr unsigned rowWords = rowBytes / 4;
      constexpr unsigned rowsPerIteration = 4;
      static_assert(kAtlasTileSide % rowsPerIteration == 0);
      for (auto [index, address] : llvm::enumerate(sideAddresses)) {
        if (!address)
          continue;
        auto load = VirtualDMALoadFP8Op::create(b, loc, token, fp8, state,
            streamed(pointer, address, streamBase), constant(kAtlasContractionSideBytes));
        state = VirtualSaveOp::create(b, loc, token, load.getNext(), channels, load.getValue()).getNext();
        state = VirtualSaveOp::create(b, loc, token, state, rows, initialized).getNext();
        for (unsigned half = 0; half < kAtlasBF16TileBytes / kAtlasRegisterBytes; ++half) {
          SmallVector<Value, rowWords> words;
          for (unsigned byte = 0; byte < rowBytes; byte += 4) {
            auto word = VirtualSlotLoadOp::create(b, loc, token, b.getI32Type(), state, channels,
                "lw", half * rowBytes + byte, Value());
            state = word.getNext();
            words.push_back(word.getValue());
          }
          auto appendBlock = [&]() {
            auto *block = new Block();
            lowered.getBody().push_back(block);
            block->addArgument(token, loc);
            return block;
          };
          Block *header = appendBlock(), *body = appendBlock(), *exit = appendBlock();
          Value row = header->addArgument(b.getI32Type(), loc);
          Value rowIndex = header->addArgument(b.getI32Type(), loc);
          auto zero = constant(0), one = constant(1);
          auto count = constant(kAtlasTileSide / rowsPerIteration);
          auto stride = constant(rowWords * rowsPerIteration);
          cf::BranchOp::create(b, loc, header, ValueRange{state, zero, zero});
          b.setInsertionPointToStart(header);
          auto more = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ult, row, count);
          cf::CondBranchOp::create(b, loc, more, body, ValueRange{header->getArgument(0)},
                                  exit, ValueRange{header->getArgument(0)});
          b.setInsertionPointToStart(body);
          state = body->getArgument(0);
          for (unsigned r = 0; r < rowsPerIteration; ++r)
            for (auto [i, word] : llvm::enumerate(words))
              state = VirtualSlotStoreOp::create(b, loc, token, state, rows, word, "sw",
                  half * kAtlasRegisterBytes + r * rowBytes + i * 4, rowIndex).getNext();
          Value next = arith::AddIOp::create(b, loc, row, one);
          Value nextIndex = arith::AddIOp::create(b, loc, rowIndex, stride);
          cf::BranchOp::create(b, loc, header, ValueRange{state, next, nextIndex});
          b.setInsertionPointToStart(exit);
          state = exit->getArgument(0);
        }
        auto read = VirtualRestoreOp::create(b, loc, token, bf16, state, rows);
        state = VirtualSaveOp::create(b, loc, token, read.getNext(), sideSlots[index], read.getValue()).getNext();
      }
    };
    if (loadSides && !streamSides)
      expandSides(Value());
    Value groupPointer, inputPointer, outputPointer;
    Block *groupExit = nullptr;
    if (rowGroups > 1) {
      auto *header = new Block(), *body = new Block();
      groupExit = new Block();
      for (auto *block : {header, body}) {
        lowered.getBody().push_back(block);
        block->addArgument(token, loc);
      }
      groupExit->addArgument(token, loc);
      Value index = header->addArgument(b.getI32Type(), loc);
      groupPointer = header->addArgument(b.getI32Type(), loc);
      outputPointer = header->addArgument(b.getI32Type(), loc);
      cf::BranchOp::create(b, loc, header,
                           ValueRange{state, constant(0), constant(abi.inputBase), constant(abi.outputBase)});
      b.setInsertionPointToStart(header);
      auto more = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ult, index, constant(rowGroups));
      cf::CondBranchOp::create(b, loc, more, body, ValueRange{header->getArgument(0)},
                              groupExit, ValueRange{header->getArgument(0)});
      b.setInsertionPointToStart(body);
      state = body->getArgument(0);
    }
    Value groupOutput = outputPointer;
    Block *tileExit = nullptr;
    if (tileCount > 1) {
      auto *header = new Block(), *body = new Block();
      tileExit = new Block();
      for (auto *block : {header, body}) {
        lowered.getBody().push_back(block);
        block->addArgument(token, loc);
      }
      tileExit->addArgument(token, loc);
      Value index = header->addArgument(b.getI32Type(), loc);
      inputPointer = header->addArgument(b.getI32Type(), loc);
      outputPointer = header->addArgument(b.getI32Type(), loc);
      cf::BranchOp::create(b, loc, header,
                           ValueRange{state, constant(0), constant(streamBase),
                                      groupOutput ? groupOutput : constant(abi.outputBase)});
      b.setInsertionPointToStart(header);
      auto more = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ult, index, constant(tileCount));
      cf::CondBranchOp::create(b, loc, more, body, ValueRange{header->getArgument(0)},
                              tileExit, ValueRange{header->getArgument(0)});
      b.setInsertionPointToStart(body);
      state = body->getArgument(0);
    }
    if (streamSides)
      expandSides(inputPointer);
    auto loadBF16 = [&](unsigned index) {
      auto load = VirtualDMALoadBF16Op::create(b, loc, token, bf16, state,
                                              streamed(inputPointer, addresses[index], streamBase),
                                              constant(kAtlasBF16TileBytes));
      state = load.getNext();
      return load.getValue();
    };
    // A packed FP8 operand shared by consecutive independent output tiles
    // (one weight panel) is transferred once and reused by each product.
    llvm::DenseMap<unsigned, Value> packedFP8;
    auto valueOf = [&](Value v) -> Value {
      if (auto arg = dyn_cast<BlockArgument>(v)) {
        unsigned i = arg.getArgNumber();
        if (packed) {
          if (isTile(v.getType(), true))
            return loadBF16(i);
          if (Value loaded = packedFP8.lookup(i))
            return loaded;
          auto load = VirtualDMALoadFP8Op::create(b, loc, token, fp8, state,
                                                shared.contains(i) ? streamed(groupPointer, addresses[i], abi.inputBase)
                                                                   : streamed(inputPointer, addresses[i], streamBase),
                                                constant(kAtlasRegisterBytes));
          state = load.getNext();
          packedFP8[i] = load.getValue();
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
    for (auto &operation : source.front().without_terminator()) {
      auto tile = asMatmul(&operation);
      if (!tile) {
        operation.emitError("unexpected operation in physical tile graph");
        return signalPassFailure();
      }
      loc = operation.getLoc();
      const unsigned unit = tile->unit;
      auto wType = VirtualMXUWeightType::get(b.getContext(), unit);
      auto aType = VirtualMXUAccType::get(b.getContext(), unit);
      Value activation = valueOf(tile->activation);
      Value weight = valueOf(tile->weight);
      auto load = VirtualMXULoadWeightOp::create(b, loc, token, wType, state, weight, unit);
      state = load.getNext();
      Value acc;
      if (auto partial = tile->partial) {
        auto previous = valueOf(partial);
        auto seed = VirtualMXULoadAccBF16Op::create(b, loc, token, aType, state, previous, unit);
        auto step = VirtualMXUAccumulateOp::create(b, loc, token, aType, seed.getNext(),
                                                   activation, load.getWeight(), seed.getAcc());
        state = step.getNext();
        acc = step.getNextAcc();
      } else {
        auto reset = VirtualMXUResetOp::create(b, loc, token, aType, state,
                                               activation, load.getWeight());
        state = reset.getNext();
        acc = reset.getAcc();
      }
      auto read = VirtualMXUReadoutBF16Op::create(b, loc, token, bf16, state, acc);
      state = read.getNext();
      results[tile->result] = read.getValue();
    }
    auto side = [&](unsigned index) -> Value {
      auto load = VirtualRestoreOp::create(b, loc, token, bf16, state, sideSlots[index]);
      state = load.getNext();
      return load.getValue();
    };
    for (auto [i, operand] : llvm::enumerate(ret.getOperands())) {
      auto value = valueOf(operand);
      if (sideCount) {
        auto scale = side(0);
        value = VirtualVPUBinaryOp::create(b, loc, bf16, value, scale, b.getStringAttr("mul")).getDst();
      }
      if (sideCount == 2) {
        auto bias = side(1);
        value = VirtualVPUBinaryOp::create(b, loc, bf16, value, bias, b.getStringAttr("add")).getDst();
      }
      if (scoreScale) {
        // Zero and finite words with exponent >= 4 scale exactly by 2^-3. Any
        // other word becomes infinite or NaN, which the readout check refuses.
        auto splat = [&](uint32_t bits) { return VirtualVPUSplatOp::create(b, loc, bf16, bits).getDst(); };
        auto vpu = [&](Value lhs, Value rhs, StringRef kind) {
          return VirtualVPUBinaryOp::create(b, loc, bf16, lhs, rhs, b.getStringAttr(kind)).getDst();
        };
        Value scaled = vpu(value, splat(0x3e00), "mul");
        Value huge = splat(0x7f00), bound = splat(0x4380);
        Value raised = vpu(value, huge, "mul");
        Value square = vpu(raised, raised, "mul");
        Value low = vpu(square, bound, "min");
        Value high = vpu(vpu(square, huge, "mul"), bound, "min");
        value = vpu(scaled, vpu(vpu(high, low, "sub"), huge, "mul"), "sub");
      }
      if (packed)
        state = VirtualDMAStoreBF16Op::create(b, loc, token, state, value,
                                              streamed(outputPointer, abi.outputAddress(i), abi.outputBase),
                                              constant(kAtlasBF16TileBytes)).getNext();
      else
        state = VirtualOutputBF16Op::create(b, loc, token, state, value, i).getNext();
    }
    if (tileExit) {
      Block *header = inputPointer.getParentBlock();
      Value index = header->getArgument(1);
      cf::BranchOp::create(b, loc, header, ValueRange{
          state, arith::AddIOp::create(b, loc, index, constant(1)),
          arith::AddIOp::create(b, loc, inputPointer, constant(inputStride)),
          arith::AddIOp::create(b, loc, outputPointer, constant(source.getNumResults() * kAtlasBF16TileBytes))});
      lowered.getBody().push_back(tileExit);
      b.setInsertionPointToStart(tileExit);
      state = tileExit->getArgument(0);
    }
    if (groupExit) {
      Block *header = groupPointer.getParentBlock();
      Value index = header->getArgument(1);
      cf::BranchOp::create(b, loc, header, ValueRange{
          state, arith::AddIOp::create(b, loc, index, constant(1)),
          arith::AddIOp::create(b, loc, groupPointer, constant(groupStride)),
          arith::AddIOp::create(b, loc, groupOutput,
                                constant(tileCount * source.getNumResults() * kAtlasBF16TileBytes))});
      lowered.getBody().push_back(groupExit);
      b.setInsertionPointToStart(groupExit);
      state = groupExit->getArgument(0);
    }
    func::ReturnOp::create(b, loc, ValueRange(state));
    source.erase();
    if (!abiReport.empty()) {
      std::error_code ec;
      llvm::raw_fd_ostream file(abiReport, ec, llvm::sys::fs::OF_Text);
      if (ec) {
        module.emitError("cannot create ABI report: ") << ec.message();
        return signalPassFailure();
      }
      llvm::json::Object record{{"schema", "atlas.oot.tile-abi.v1"}, {"entry", name},
                                {"inputs", std::move(inputs)}, {"outputs", std::move(outputs)}};
      if (packed)
        record["resident_vmem"] = llvm::json::Object{
            {"address", kAtlasVmemBusBase + 4 * kAtlasContractionSideWord},
            {"bytes", kAtlasContractionSideSlots * kAtlasBF16TileBytes},
            {"reads", sideCount}, {"loads", std::move(sideLoads)}};
      file << llvm::formatv("{0:2}\n", llvm::json::Value(std::move(record)));
    }
  }
};
}
void mlir::atlas_tile::registerTileToVirtualPass() {
  PassRegistration<TileToVirtual>();
}
