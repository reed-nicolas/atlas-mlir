#ifndef ATLAS_REGISTER_ALLOCATION_VERIFICATION_H
#define ATLAS_REGISTER_ALLOCATION_VERIFICATION_H

#include "Atlas/AtlasDMAAllocationVerification.h"

namespace mlir::atlas {

struct VirtualRegisterAssignment {
  Value value;
  unsigned reg;
};

// Lowering places each staging VLOAD before the load's first use, from any
// base in its bank. The policy is kept for callers and does not change the
// check.
enum class DMAAwaitBasePolicy {
  Preserved,
  Rematerialized
};

// Requires a verified, admitted virtual CFG and live source IR. Checks the
// supplied assignments independently of the allocator's interference graph.
// DMA assignments must cover every source transfer; helper writes must spare
// live scalars and uncaptured operands. With explicit DMA, the 1024-byte
// helper is checked by constant propagation over source lowering effects. The
// tile contracts check the address of each vector access.
LogicalResult verifyAtlasRegisterAllocation(
    func::FuncOp function,
    llvm::ArrayRef<VirtualRegisterAssignment> assignments,
    const FixedResourcePlacement &fixed,
    llvm::ArrayRef<int32_t> scalarArgumentRegs,
    llvm::ArrayRef<VirtualDMAAssignment> dmaAssignments = {},
    DMAAwaitBasePolicy awaitBasePolicy = DMAAwaitBasePolicy::Preserved);

} // namespace mlir::atlas

#endif
