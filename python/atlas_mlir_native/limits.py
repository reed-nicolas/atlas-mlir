"""Per-launch execution budget and the host poll budget derived from it."""
DEFAULT_FUNCTIONAL_INSTRUCTION_LIMIT = 4_000_000
# The budget saved publications were proved and batched under; replay keeps it.
FROZEN_FUNCTIONAL_INSTRUCTION_LIMIT = 1_000_000
# Penguin's run bound; measured launches range from 3.3 to 92.6 cycles per instruction.
MAX_CYCLES_PER_INSTRUCTION = 100
# Assumed: the BUSY poll path retires at least 19 instructions, including a fence and an uncached MMIO load.
MIN_CYCLES_PER_POLL = 10
# The fixed wait every host used before the derived budget; the derived budget never goes below it.
LEGACY_MAX_POLLS = 10_000_000


def functional_instruction_limit(limits=None):
    """Resolve a software execution budget, independently of physical IMEM.

    Merlin owns the optional invocation setting; the target supplies the
    default. A target API caller can further constrain an invocation. Every
    accepted image still requires an independently proved finite dynamic bound
    and the unchanged RTL instruction-memory capacity check.
    """
    from atlas_mlir_native.options import current_codegen_options
    selected = current_codegen_options().execution_instruction_limit
    if selected is None:
        selected = DEFAULT_FUNCTIONAL_INSTRUCTION_LIMIT
    value = getattr(limits, "functional_instruction_limit", selected)
    if type(value) is not int or value <= 0:
        raise ValueError("functional instruction limit must be a positive integer")
    return min(value, selected)


def host_poll_budget(instruction_bound):
    """Polls a host waits before TIMEOUT: never fewer than the legacy wait, and enough that a launch within the proved bound always finishes first."""
    if type(instruction_bound) is not int or instruction_bound <= 0:
        raise ValueError("host poll budget requires a positive proved instruction bound")
    return max(LEGACY_MAX_POLLS, -(-instruction_bound * MAX_CYCLES_PER_INSTRUCTION // MIN_CYCLES_PER_POLL))
