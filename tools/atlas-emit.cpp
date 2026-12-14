#include "Atlas/AtlasAddressAnalysis.h"
#include "Atlas/AtlasContractAttr.h"
#include "Atlas/AtlasBoundaryABI.h"
#include "Atlas/AtlasDMAContractVerification.h"
#include "Atlas/AtlasVerificationContext.h"
#include "Atlas/AtlasDialect.h"
#include "Atlas/AtlasEncoding.h"
#include "Atlas/AtlasGeneratedArtifact.h"
#include "Atlas/AtlasOps.h"
#include "Atlas/AtlasSelectedTarget.h"
#include "Atlas/AtlasStream.h"
#include "Atlas/AtlasVirtualAllocation.h"
#include "Atlas/AtlasTarget.h"
#include "Atlas/AtlasTargetConfig.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/SHA256.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;
using namespace mlir::atlas;

static void recordTimingAssumptions(ModuleOp module, llvm::json::Object &root) {
  if (Attribute contract = module->getAttr("atlas.dram_contract")) {
    std::string rendered;
    llvm::raw_string_ostream out(rendered);
    contract.print(out);
    root["input_dram_contract"] = out.str();
  }
  if (auto assumptions = module->getAttrOfType<ArrayAttr>("atlas.timing_assumptions")) {
    llvm::json::Array recorded;
    for (Attribute assumption : assumptions)
      if (auto name = dyn_cast<StringAttr>(assumption))
        recorded.push_back(name.getValue().str());
    root["timing_assumptions"] = std::move(recorded);
  }
}

using Spans = llvm::SmallVector<std::pair<uint64_t, uint64_t>>;

static llvm::json::Array spansJson(Spans spans) {
  llvm::sort(spans);
  llvm::json::Array out;
  for (auto [first, end] : spans)
    out.push_back(llvm::json::Array{static_cast<int64_t>(first), static_cast<int64_t>(end)});
  return out;
}

// Whether `block` leaves the stream through an ECALL or a fallthrough JAL.
static bool markedExit(const AtlasStream &s, size_t block) {
  if (s.endsInBranch(block)) {
    Operation *redirect = s.ops[s.redirectOf(block)];
    return isa<JumpOp>(redirect) && redirect->hasAttr(kAtlasFallthroughExit);
  }
  return s.succs[block].empty() && isa<TrapOp>(s.ops[s.blockEnd(block) - 1]);
}

// Pinned side words a fragment saves on every path to every exit, with no later
// write, and resident reads that a write in the fragment may precede.
static void pinnedFacts(const AtlasVerificationContext &ctx, DictionaryAttr cfg,
                        llvm::ArrayRef<AtlasVmemWrite> writes, Spans &resident,
                        Spans &initialized, Spans &unkept) {
  struct Slot { uint64_t first, end; bool save; };
  std::map<int32_t, Slot> slots;
  Spans pinned;
  if (auto operations = cfg ? cfg.getAs<ArrayAttr>("operations") : ArrayAttr())
    for (Attribute a : operations) {
      auto record = dyn_cast<DictionaryAttr>(a);
      auto purpose = record ? record.getAs<StringAttr>("slot_purpose") : StringAttr();
      auto id = purpose ? record.getAs<IntegerAttr>("id") : IntegerAttr();
      auto name = record ? record.getAs<StringAttr>("name") : StringAttr();
      auto word = record ? record.getAs<IntegerAttr>("slot_word") : IntegerAttr();
      auto count = record ? record.getAs<IntegerAttr>("slot_words") : IntegerAttr();
      if (!id || !name || !word || !count) continue;
      Slot slot{uint64_t(word.getInt()) * 4, uint64_t(word.getInt() + count.getInt()) * 4, false};
      if (purpose.getValue() == "contraction_side") {
        resident.push_back({slot.first, slot.end});
      } else if (name.getValue() == "atlas.virtual_save") {
        slot.save = true;
      } else {
        continue;
      }
      slots[int32_t(id.getInt())] = slot;
      pinned.push_back({slot.first, slot.end});
    }
  if (pinned.empty() || !ctx.stream) {
    unkept = resident;
    return;
  }
  llvm::sort(pinned);
  Spans merged;
  for (auto span : pinned)
    if (!merged.empty() && span.first <= merged.back().second)
      merged.back().second = std::max(merged.back().second, span.second);
    else
      merged.push_back(span);
  llvm::SmallVector<size_t> offset{0};
  for (auto [first, end] : merged) offset.push_back(offset.back() + (end - first) / 4);
  auto words = [&](uint64_t first, uint64_t end, auto apply) {
    for (size_t n = 0; n < merged.size(); ++n) {
      uint64_t low = std::max(first, merged[n].first), high = std::min(end, merged[n].second);
      if (low < high)
        apply(offset[n] + (low - merged[n].first) / 4, offset[n] + (high - merged[n].first + 3) / 4);
    }
  };
  const AtlasStream &s = *ctx.stream;
  std::vector<llvm::SmallVector<AtlasVmemWrite, 1>> at(s.ops.size());
  struct Facts { llvm::BitVector saved, kept; };
  Facts entry{llvm::BitVector(offset.back()), llvm::BitVector(offset.back(), true)};
  for (const AtlasVmemWrite &write : writes) {
    if (write.pc < s.ops.size())
      at[write.pc].push_back(write);
    else
      entry.kept.reset();
  }
  std::optional<llvm::BitVector> exits;
  auto transfer = [&](size_t block, Facts &facts) {
    for (size_t pc = s.starts[block]; pc < s.blockEnd(block); ++pc) {
      Operation *op = s.ops[pc];
      auto source = contractTag(op, kAtlasTagCFGSource);
      auto slot = source ? slots.find(*source) : slots.end();
      if (slot != slots.end() && !slot->second.save && isa<VLoadOp>(op)) {
        bool kept = true;
        words(slot->second.first, slot->second.end, [&](size_t low, size_t high) {
          kept &= facts.kept.find_first_unset_in(low, high) == -1;
        });
        if (!kept) unkept.push_back({slot->second.first, slot->second.end});
      }
      for (const AtlasVmemWrite &write : at[pc]) {
        bool saves = write.exact && isa<VStoreOp>(op) && slot != slots.end() && slot->second.save &&
                     write.first >= slot->second.first && write.end <= slot->second.end;
        words(write.first, write.end, [&](size_t low, size_t high) {
          facts.kept.reset(low, high);
          if (saves) facts.saved.set(low, high);
          else facts.saved.reset(low, high);
        });
      }
    }
    if (atlasBlockExits(s, block)) {
      if (exits) *exits &= facts.saved;
      else exits = facts.saved;
    }
    return success();
  };
  auto join = [](Facts &into, const Facts &incoming) {
    Facts before = into;
    into.saved &= incoming.saved;
    into.kept &= incoming.kept;
    return into.saved != before.saved || into.kept != before.kept;
  };
  if (failed(atlasForwardEntries(s, entry, transfer, join)))
    exits.reset();
  llvm::sort(unkept);
  unkept.erase(std::unique(unkept.begin(), unkept.end()), unkept.end());
  for (int bit = exits ? exits->find_first() : -1; bit >= 0; bit = exits->find_next(bit)) {
    size_t n = llvm::upper_bound(offset, size_t(bit)) - offset.begin() - 1;
    uint64_t byte = merged[n].first + (size_t(bit) - offset[n]) * 4;
    if (!initialized.empty() && initialized.back().second == byte) initialized.back().second = byte + 4;
    else initialized.push_back({byte, byte + 4});
  }
}

// What a fragment image declares to the region gate, from its own proofs.
static int fragmentReceipt(ModuleOp module, llvm::ArrayRef<uint32_t> image) {
  auto ctx = buildAtlasVerificationContext(module, /*generated=*/true);
  auto arguments = module->getAttrOfType<DenseI32ArrayAttr>("atlas.scalar_arg_regs");
  int64_t entryArguments = (arguments ? arguments.size() : 0) + module->hasAttr("atlas.control_dram_base");
  llvm::SmallVector<AtlasVmemWrite> writes;
  if (failed(ctx) || failed(verifyAtlasGeneratedDMAMemory(*ctx, &writes)))
    return 1;
  Spans written, vmem, loads, stores;
  for (const AtlasVmemWrite &write : writes) vmem.push_back({write.first, write.end});
  // Bytes no exit is proved to write, including when the replay runs out of
  // work, stay unwritten for the region gate.
  if (!entryArguments) {
    ScopedDiagnosticHandler quiet(module.getContext(), [](Diagnostic &) { return success(); });
    if (failed(verifyAtlasBoundedDMAAddresses(*ctx, &written)))
      written.clear();
  }
  // Reached exits that are neither an ECALL nor a fallthrough JAL.
  int64_t unmarked = 0;
  if (ctx->stream) {
    const AtlasStream &s = *ctx->stream;
    auto paths = atlasForwardEntries(s, 0, [](size_t, int &) { return success(); },
                                     [](int &, const int &) { return false; });
    for (size_t block = 0; succeeded(paths) && block < s.starts.size(); ++block)
      unmarked += paths->reached[block] && atlasBlockExits(s, block) && !markedExit(s, block);
  }
  auto add = [&](DictionaryAttr record, StringRef direction, StringRef first, StringRef bytes, StringRef span) {
    auto start = record.getAs<IntegerAttr>(first);
    auto size = record.getAs<IntegerAttr>(span) ? record.getAs<IntegerAttr>(span) : record.getAs<IntegerAttr>(bytes);
    if (!start || !size) return false;
    uint64_t at = uint32_t(start.getInt());
    (direction == "store" || direction == "dma_store" ? stores : loads).push_back({at, at + uint32_t(size.getInt())});
    return true;
  };
  for (auto [name, first, bytes, span] : {std::tuple{kAtlasDMAContract, "dram_byte", "size_bytes", "dram_span"},
                                          std::tuple{kAtlasTileContract, "dram_byte", "bytes", "dram_span_bytes"}})
    if (auto records = module->getAttrOfType<ArrayAttr>(name))
      for (Attribute a : records) {
        auto record = dyn_cast<DictionaryAttr>(a);
        auto direction = record ? record.getAs<StringAttr>(name == kAtlasDMAContract ? "direction" : "kind") : StringAttr();
        if (!direction || (name == kAtlasTileContract && direction.getValue() != "dma_load" &&
                           direction.getValue() != "dma_store"))
          continue;
        if (!add(record, direction.getValue(), first, bytes, span)) {
          module.emitOpError("DMA record lacks a DRAM footprint");
          return 1;
        }
      }
  Spans resident, initialized, unkept;
  pinnedFacts(*ctx, module->getAttrOfType<DictionaryAttr>(kAtlasCFGContract), writes, resident, initialized, unkept);
  auto first = llvm::find_if(module.getBody()->getOperations(), [](Operation &op) { return !isa<StartOp>(op); });
  auto config = first == module.getBody()->end() ? DMAConfigOp() : dyn_cast<DMAConfigOp>(*first);
  int64_t exits = 0, halts = 0, completions = 0;
  for (Operation &op : module.getBody()->getOperations()) {
    exits += op.hasAttr(kAtlasFallthroughExit);
    halts += isa<TrapOp>(op);
    if (auto csr = dyn_cast<CSROp>(op))
      completions += csr.getAddress() == 0xc10 &&
                     (csr.getKind() == "rrw" || csr.getKind() == "rrwi" || csr.getSource() != 0);
  }
  auto base = module->getAttrOfType<IntegerAttr>("atlas.output_dram_base");
  auto bytes = module->getAttrOfType<IntegerAttr>("atlas.output_dram_bytes");
  Spans output;
  if (base && bytes)
    output.push_back({uint64_t(base.getInt()), uint64_t(base.getInt() + bytes.getInt())});
  // Facts the timing proofs took from outside the image.
  llvm::json::Array premises;
  if (module->hasAttr("atlas.dram_contract"))
    premises.push_back("input-dram-contract");
  if (auto assumptions = module->getAttrOfType<ArrayAttr>("atlas.timing_assumptions"))
    for (Attribute assumption : assumptions)
      premises.push_back(isa<StringAttr>(assumption) ? cast<StringAttr>(assumption).getValue().str() : "unnamed");
  llvm::SHA256 digest;
  for (uint32_t word : image) {
    uint8_t little[4] = {uint8_t(word), uint8_t(word >> 8), uint8_t(word >> 16), uint8_t(word >> 24)};
    digest.update(little);
  }
  llvm::json::Object root{
      {"schema", "atlas.fragment_receipt.v2"},
      {"image_sha256", llvm::toHex(digest.final(), /*LowerCase=*/true)},
      {"word_count", static_cast<int64_t>(image.size())},
      {"fallthrough_exits", exits}, {"halts", halts}, {"completions", completions},
      {"unmarked_exits", ctx->stream ? unmarked : int64_t(1)},
      {"entry_arguments", entryArguments},
      {"entry_dma_base_zero", config && config.getBaseReg() == 0},
      {"premises", std::move(premises)},
      {"resident_vmem", spansJson(resident)}, {"initialized_vmem", spansJson(initialized)},
      {"resident_overwritten", spansJson(unkept)},
      {"output", spansJson(output)}, {"loads", spansJson(loads)}, {"stores", spansJson(stores)},
      {"written", spansJson(written)}, {"vmem_writes", spansJson(vmem)}};
  llvm::outs() << llvm::formatv("{0:2}\n", llvm::json::Value(std::move(root)));
  return 0;
}

int main(int argc, char **argv) {
  if (argc == 2 && llvm::StringRef(argv[1]) == "--tile-abi") {
    VirtualAllocationPlan plan;
    const auto &placement = plan.fixed();
    constexpr int wordBytes = kAtlasRegisterBytes / kAtlasRegisterWords;
    llvm::json::Object limits{
        {"tile_input_base", mlir::atlas::AtlasBoundaryABI::kTileInputBase},
        {"tile_side", kAtlasTileSide}, {"register_bytes", kAtlasRegisterBytes},
        {"register_count", kAtlasTensorRegisters}, {"slot_bytes", kAtlasBF16TileBytes},
        {"word_bytes", wordBytes}, {"vmem_bytes", kAtlasVmemBytes},
        {"imem_bytes", kAtlasIMEMCapacityBytes},
        {"input_window_bytes", placement.inputWindowWords * wordBytes},
        {"output_window_bytes", placement.outputWindowWords * wordBytes}};
    llvm::outs() << llvm::formatv("{0:2}\n", llvm::json::Value(std::move(limits)));
    return 0;
  }
  if (argc == 2 && (llvm::StringRef(argv[1]) == "--help" ||
                    llvm::StringRef(argv[1]) == "-h")) {
    llvm::outs() << "usage: atlas-emit --tile-abi | [--allow-untimed] [--map-json|--program-json|--fragment-receipt] <flat-mlir-module>\n";
    return 0;
  }
  bool mapJson = false, programJson = false, allowUntimed = false, receipt = false, invalid = false;
  const char *input = nullptr;
  for (int i = 1; i < argc; ++i) {
    StringRef arg(argv[i]);
    if (arg == "--map-json") mapJson = true;
    else if (arg == "--program-json") programJson = true;
    else if (arg == "--allow-untimed") allowUntimed = true;
    else if (arg == "--fragment-receipt") receipt = true;
    else if (arg.starts_with("--") || input) invalid = true;
    else input = argv[i];
  }
  if (invalid || !input || mapJson + programJson + receipt > 1) {
    llvm::errs() << "usage: atlas-emit --tile-abi | [--allow-untimed] [--map-json|--program-json|--fragment-receipt] <flat-mlir-module>\n";
    return 2;
  }
  DialectRegistry registry;
  registry.insert<AtlasDialect>();
  MLIRContext context(registry);
  auto module = parseSourceFile<ModuleOp>(input, &context);
  if (!module || failed(verify(*module))) return 1;

  llvm::SmallVector<uint32_t> words;
  if (failed(verifyAtlasTimingState(*module, !allowUntimed))) return 1;
  if (failed(verifyAtlasArtifact(*module, mapJson || programJson, words))) return 1;
  if (receipt)
    return fragmentReceipt(*module, words);
  // An untimed stream may still lack its delay slots.
  bool slots = atlasHasDelaySlots(*module);
  if (programJson) {
    // This is the physical-stream input boundary for an external functional
    // model. The encoded words remain authoritative; these typed fields and
    // control edges are derived from the same verified machine operations.
    llvm::json::Array instructions;
    size_t index = 0;
    Operation *previous = nullptr;
    for (Operation &op : module->getBody()->getOperations()) {
      if (isa<StartOp>(op)) continue;
      llvm::json::Object fields;
      for (NamedAttribute named : op.getAttrs()) {
        Attribute value = named.getValue();
        std::string key = named.getName().str();
        if (auto boolean = dyn_cast<BoolAttr>(value))
          fields[key] = boolean.getValue();
        else if (isa<UnitAttr>(value))
          fields[key] = true;
        else if (auto integer = dyn_cast<IntegerAttr>(value))
          fields[key] = integer.getValue().getSExtValue();
        else if (auto string = dyn_cast<StringAttr>(value))
          fields[key] = string.getValue().str();
        else {
          op.emitError("cannot export unsupported physical attribute '") << key << "'";
          return 1;
        }
      }
      llvm::json::Object control{{"kind", "sequential"}};
      if (auto branch = dyn_cast<BranchOp>(op)) {
        int64_t offset = branch.getOffsetBytesAttr().getValue().getSExtValue();
        control["kind"] = "conditional_direct";
        control["target_word_index"] = static_cast<int64_t>(index) + offset / 2;
        control["fallthrough_word_index"] = static_cast<int64_t>(index) + (slots ? 2 : 1);
        if (slots)
          control["delay_slot_word_index"] = static_cast<int64_t>(index) + 1;
      } else if (auto jump = dyn_cast<JumpOp>(op)) {
        if (slots)
          control["delay_slot_word_index"] = static_cast<int64_t>(index) + 1;
        if (jump.getKind() == "jal") {
          int64_t offset = jump.getOffsetAttr().getValue().getSExtValue();
          control["kind"] = "jump_direct";
          control["target_word_index"] = static_cast<int64_t>(index) + offset / 2;
        } else {
          control["kind"] = "jump_register";
          control["base_register"] = static_cast<int64_t>(jump.getBase());
          control["offset_words"] = jump.getOffsetAttr().getValue().getSExtValue();
        }
      } else if (isa<TrapOp>(op)) {
        control["kind"] = "trap";
      }
      std::string encoded;
      llvm::raw_string_ostream encodedStream(encoded);
      encodedStream << llvm::format_hex_no_prefix(words[index], 8);
      encodedStream.flush();
      llvm::json::Object entry{
          {"word_index", static_cast<int64_t>(index)},
          {"word_hex", encoded},
          {"word_u32", static_cast<int64_t>(words[index])},
          {"operation", op.getName().getStringRef().str()},
          {"fields", std::move(fields)},
          {"control", std::move(control)},
      };
      if (slots && previous && isa<BranchOp, JumpOp>(previous))
        entry["delay_slot_for_word_index"] = static_cast<int64_t>(index - 1);
      if (auto delay = dyn_cast<DelayOp>(op))
        entry["explicit_delay_cycles"] = static_cast<int64_t>(delay.getCycles());
      instructions.push_back(std::move(entry));
      previous = &op;
      ++index;
    }
    llvm::json::Object root{
        {"schema", "atlas.physical_program.v1"},
        {"selected_rtl_revision", kSelectedRTLRevision},
        {"pc_unit", "instruction_word"},
        {"word_endianness", "little"},
        {"entry_word_index", 0},
        {"word_count", static_cast<int64_t>(words.size())},
        {"timing_scope", "explicit_delay_only; other availability unqualified"},
        {"instructions", std::move(instructions)},
    };
    int64_t saves = 0, restores = 0;
    if (auto cfg = (*module)->getAttrOfType<DictionaryAttr>(kAtlasCFGContract)) {
      if (auto operations = cfg.getAs<ArrayAttr>("operations"))
        for (Attribute attr : operations) {
          auto record = dyn_cast<DictionaryAttr>(attr);
          auto name = record ? record.getAs<StringAttr>("name") : StringAttr();
          if (!name) continue;
          saves += name.getValue() == "atlas.virtual_save" || name.getValue().starts_with("atlas.virtual_spill_");
          restores += name.getValue() == "atlas.virtual_restore" || name.getValue().starts_with("atlas.virtual_reload_");
        }
    }
    root["spill_stores"] = saves;
    root["spill_reloads"] = restores;
    if (auto state = (*module)->getAttrOfType<StringAttr>(kAtlasTimingState))
      root["timing_state"] = state.getValue().str();
    if (auto provider = (*module)->getAttrOfType<StringAttr>(kAtlasTimingProvider))
      root["timing_provider"] = provider.getValue().str();
    recordTimingAssumptions(*module, root);
    llvm::outs() << llvm::formatv("{0:2}\n", llvm::json::Value(std::move(root)));
    return 0;
  }
  if (mapJson) {
    llvm::json::Array operations;
    size_t index = 0;
    Operation *previous = nullptr;
    for (Operation &op : module->getBody()->getOperations()) {
      if (isa<StartOp>(op)) continue;
      llvm::json::Object attributes;
      for (NamedAttribute named : op.getAttrs()) {
        std::string rendered;
        llvm::raw_string_ostream stream(rendered);
        named.getValue().print(stream);
        stream.flush();
        attributes[named.getName().str()] = rendered;
      }
      std::string encoded;
      llvm::raw_string_ostream encodedStream(encoded);
      encodedStream << llvm::format_hex_no_prefix(words[index], 8);
      encodedStream.flush();
      llvm::json::Object entry{
          {"word_index", static_cast<int64_t>(index)},
          {"byte_offset", static_cast<int64_t>(index * 4)},
          {"word_hex", encoded},
          {"operation", op.getName().getStringRef().str()},
          {"attributes", std::move(attributes)},
          {"effect_scope", "conservative_physical_state_read_write"},
          {"availability", "unknown"},
      };
      if (auto delay = dyn_cast<DelayOp>(op)) {
        entry["explicit_stall_cycles"] = static_cast<int64_t>(delay.getCycles());
      }
      if (slots && previous && isa<BranchOp, JumpOp>(previous)) {
        entry["delay_slot_for_word_index"] = static_cast<int64_t>(index - 1);
      }
      if (auto branch = dyn_cast<BranchOp>(op)) {
        int64_t offset = branch.getOffsetBytesAttr().getValue().getSExtValue();
        entry["direct_target_word_index"] = static_cast<int64_t>(index) + offset / 2;
      } else if (auto jump = dyn_cast<JumpOp>(op); jump && jump.getKind() == "jal") {
        int64_t offset = jump.getOffsetAttr().getValue().getSExtValue();
        entry["direct_target_word_index"] = static_cast<int64_t>(index) + offset / 2;
      }
      operations.push_back(std::move(entry));
      previous = &op;
      ++index;
    }
    llvm::json::Object root{{"schema", "atlas.machine_word_map.v1"},
                            {"word_count", static_cast<int64_t>(words.size())},
                            {"operations", std::move(operations)}};
    recordTimingAssumptions(*module, root);
    llvm::outs() << llvm::formatv("{0:2}\n", llvm::json::Value(std::move(root)));
    return 0;
  }
  for (uint32_t word : words)
    llvm::outs() << llvm::format_hex_no_prefix(word, 8) << '\n';
  return 0;
}
