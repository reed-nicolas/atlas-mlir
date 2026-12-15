"""Per-launch execution budget and the host poll budget derived from it."""
DEFAULT_FUNCTIONAL_INSTRUCTION_LIMIT = 128_000_000
FROZEN_FUNCTIONAL_INSTRUCTION_LIMIT = 1_000_000

# F2 whole-run averages with a fourfold margin estimate a hang guard.
CYCLES_PER_INSTRUCTION = 1_078
CYCLES_PER_POLL = 56
POLL_MARGIN = 4
HOST_SIZE_MAX = (1 << 64) - 1


def functional_instruction_limit(limits=None):
    """Resolve a software execution budget, independently of physical IMEM.

    Merlin owns the optional invocation setting; the target supplies the
    default and ceiling. A target API caller can further constrain an invocation. Every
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
    return min(value, selected, DEFAULT_FUNCTIONAL_INSTRUCTION_LIMIT)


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
    """Estimate the F2 hang guard without shortening the existing host wait."""
    if type(instruction_bound) is not int or instruction_bound <= 0:
        raise ValueError("host poll budget requires a positive proved instruction bound")
    polls = -(-POLL_MARGIN * CYCLES_PER_INSTRUCTION * instruction_bound // CYCLES_PER_POLL)
    if polls > HOST_SIZE_MAX:
        raise ValueError("host poll budget exceeds the host size_t")
    return max(10_000_000, polls)
