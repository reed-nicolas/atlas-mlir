// Read a slice of a reshaped tensor from the tensor before the reshape. The function holds only operations that move
// elements, and unknown ones in place of the others, so canonicalization can fold no arithmetic and no constant of it. It
// is here for the offsets of the new slices, which are constant operations until it folds them, and for pairs of
// transposes that undo each other.
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%module: !transform.any_op {transform.readonly}) {
    %function = transform.structured.match ops{["func.func"]} in %module : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %function {
      transform.apply_patterns.tensor.bubble_up_extract_slice
      transform.apply_patterns.canonicalization
    } : !transform.any_op
    transform.yield
  }
}
