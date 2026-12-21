"""Check that a shared allocation stays inside each consumer's host region."""
from merlin.compiler.frontend import ir

from atlas_mlir.image_graph import sink_allocations

TEXT = '''"builtin.module"() ({
  "func.func"() <{sym_name = "forward", function_type = (tensor<2xf32>) -> tensor<2xf32>}> ({
  ^bb0(%0: tensor<2xf32>):
    %1 = "tensor.empty"() {prov.original_sites = ["mul"]} : () -> tensor<2xf32>
    %2 = "func.call"(%0) <{callee = @device}> : (tensor<2xf32>) -> tensor<2xf32>
    %3 = "func.call"(%2, %1) <{callee = @host}> : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
    "func.return"(%3) : (tensor<2xf32>) -> ()
  }) : () -> ()
  "func.func"() <{sym_name = "device", function_type = (tensor<2xf32>) -> tensor<2xf32>, sym_visibility = "private"}> ({
  }) {merlin.placement = {}} : () -> ()
  "func.func"() <{sym_name = "host", function_type = (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>, sym_visibility = "private"}> ({
  }) : () -> ()
}) : () -> ()
'''


def _entry(text):
    return [(ir.op_name(op), getattr(op, "callee", None) and op.callee.string_value())
            for op in ir.entry_function(ir.parse(text)).body.block.ops]


def test_empty_moves_next_to_its_first_user():
    moved = sink_allocations(TEXT)
    assert _entry(moved) == [("func.call", "device"), ("tensor.empty", None), ("func.call", "host"), ("func.return", None)]
    assert sink_allocations(moved) is moved


SHARED = '''"builtin.module"() ({
  "func.func"() <{sym_name = "forward", function_type = (tensor<2xf32>) -> tensor<2xf32>}> ({
  ^bb0(%0: tensor<2xf32>):
    %1 = "tensor.empty"() {prov.original_sites = ["mul"]} : () -> tensor<2xf32>
    %2 = "func.call"(%0, %1) <{callee = @host}> : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
    %3 = "func.call"(%2) <{callee = @NEXT}> : (tensor<2xf32>) -> tensor<2xf32>
    %4 = "func.call"(%3, %1) <{callee = @host}> : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
    "func.return"(%4) : (tensor<2xf32>) -> ()
  }) : () -> ()
  "func.func"() <{sym_name = "device", function_type = (tensor<2xf32>) -> tensor<2xf32>, sym_visibility = "private"}> ({
  }) {merlin.placement = {}} : () -> ()
  "func.func"() <{sym_name = "host", function_type = (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>, sym_visibility = "private"}> ({
  }) : () -> ()
  "func.func"() <{sym_name = "other", function_type = (tensor<2xf32>) -> tensor<2xf32>, sym_visibility = "private"}> ({
  }) : () -> ()
}) : () -> ()
'''


def test_each_separated_host_consumer_gets_its_own_allocation():
    split = SHARED.replace("@NEXT", "@device")
    assert _entry(sink_allocations(split)) == [
        ("tensor.empty", None), ("func.call", "host"), ("func.call", "device"), ("tensor.empty", None),
        ("func.call", "host"), ("func.return", None)]
    contiguous = SHARED.replace("@NEXT", "@other")  # one host span keeps its single allocation
    assert sink_allocations(contiguous) is contiguous
