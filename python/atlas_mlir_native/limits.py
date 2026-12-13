"""Per-launch execution budget and the host poll budget derived from it."""
# The per-launch budget the Penguin exactness check runs.
DEFAULT_FUNCTIONAL_INSTRUCTION_LIMIT = 128_000_000
# The budget saved publications were proved and batched under; replay keeps it.
FROZEN_FUNCTIONAL_INSTRUCTION_LIMIT = 1_000_000
# A hang guard estimated from F2 TL100 measurements, not a completion proof: at most 1,078 Atlas cycles per
# retired instruction over a whole run (Dec 4) and 56.03 Atlas cycles per host poll (Dec 13), with a 4x margin.
CYCLES_PER_INSTRUCTION = 1_078
CYCLES_PER_POLL = 56
POLL_MARGIN = 4
# The RV64 LP64 host passes the poll budget as size_t.
HOST_SIZE_MAX = (1 << 64) - 1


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


def require_frozen_instruction_limit(path):
    """Refuse a path whose integration checks have not run above the frozen per-launch limit."""
    limit = functional_instruction_limit()
    if limit > FROZEN_FUNCTIONAL_INSTRUCTION_LIMIT:
        from merlin.compiler.semantic.target_binding import NativeCompilationError
        raise NativeCompilationError("unsupported_semantics", (
            f"{path} is qualified only up to {FROZEN_FUNCTIONAL_INSTRUCTION_LIMIT:,} instructions per launch, and the "
            f"effective limit is {limit:,}; set the execution instruction limit to "
            f"{FROZEN_FUNCTIONAL_INSTRUCTION_LIMIT:,} or use an authored deployment"))


def host_poll_budget(instruction_bound):
    """Polls a host waits before reporting TIMEOUT for a launch of at most instruction_bound instructions."""
    if type(instruction_bound) is not int or instruction_bound <= 0:
        raise ValueError("host poll budget requires a positive proved instruction bound")
    polls = -(-POLL_MARGIN * CYCLES_PER_INSTRUCTION * instruction_bound // CYCLES_PER_POLL)
    if polls > HOST_SIZE_MAX:
        raise ValueError("host poll budget exceeds the host size_t")
    return polls
