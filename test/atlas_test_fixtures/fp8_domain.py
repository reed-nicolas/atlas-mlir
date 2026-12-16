def fp8_invalid_c(code, *, finite_top=False):
    """Preserve legacy cap240 admission unless selected source precision opts in."""
    if finite_top:
        return f"({code} != 0 && (({code} & 127u) < 8u || ({code} & 127u) > 126u))"
    return f"({code} != 0 && ((({code} >> 3) & 15u) == 0 || (({code} >> 3) & 15u) == 15u))"
