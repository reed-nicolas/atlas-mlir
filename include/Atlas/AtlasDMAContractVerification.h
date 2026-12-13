#ifndef ATLAS_DMA_CONTRACT_VERIFICATION_H
#define ATLAS_DMA_CONTRACT_VERIFICATION_H

#include "Atlas/AtlasDMAAllocationVerification.h"
#include "mlir/IR/BuiltinOps.h"

namespace mlir::atlas {
struct AtlasVerificationContext;

// Builds explicit-transfer records, sorted by transfer id, from live source and
// independently validated placements.
FailureOr<ArrayAttr> buildAtlasDMAContract(
    func::FuncOp function, llvm::ArrayRef<VirtualDMAAssignment> assignments);

// Checks a generated artifact's captured tagged DMA operands against its
// contract, after the structural stage. See docs/dialect-reference.md.
LogicalResult verifyAtlasGeneratedDMAContract(const AtlasVerificationContext &ctx);

// A VMEM byte range [first, end) that the op at `pc` may write. A range that
// is not `exact` may cover more than the op writes, and `pc` is kNoPC when any
// op may write it.
struct AtlasVmemWrite {
  static constexpr size_t kNoPC = ~size_t(0);
  size_t pc;
  uint64_t first, end;
  bool exact;
};

// Checks pending DMA ranges against VMEM/DRAM accesses recomputed from the
// emitted stream (zero-upper DRAM ABI only). See docs/dialect-reference.md.
// `vmemWrites` receives every VMEM byte range the stream may write.
LogicalResult verifyAtlasGeneratedDMAMemory(
    const AtlasVerificationContext &ctx,
    llvm::SmallVectorImpl<AtlasVmemWrite> *vmemWrites = nullptr);

} // namespace mlir::atlas

#endif
