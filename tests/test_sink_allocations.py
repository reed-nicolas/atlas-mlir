"""Check that a shared allocation joins its consumer's host region instead of forming its own."""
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
  }) : () -> ()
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
