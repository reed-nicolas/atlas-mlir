"""Check that a shared allocation stays inside each consumer's host region."""
from merlin.compiler.frontend import ir

from atlas_mlir.image_graph import host_sites, localize_splats, rewrite, sink_allocations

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
    moved = rewrite(TEXT, sink_allocations)
    assert _entry(moved) == [("func.call", "device"), ("tensor.empty", None), ("func.call", "host"), ("func.return", None)]
    assert rewrite(moved, sink_allocations) is moved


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
    assert _entry(rewrite(split, sink_allocations)) == [
        ("tensor.empty", None), ("func.call", "host"), ("func.call", "device"), ("tensor.empty", None),
        ("func.call", "host"), ("func.return", None)]
    contiguous = SHARED.replace("@NEXT", "@other")  # one host span keeps its single allocation
    assert rewrite(contiguous, sink_allocations) is contiguous


def test_placed_use_keeps_original_and_separates_host_uses():
    text = SHARED.replace("@NEXT", "@device").replace(
        '%3 = "func.call"(%2)', '%3 = "func.call"(%1)').replace(
        '    %3 =', '    %cut = "func.call"(%2) <{callee = @device}> : (tensor<2xf32>) -> tensor<2xf32>\n    %3 =')
    block = ir.entry_function(ir.parse(rewrite(text, sink_allocations))).body.block
    original, first, cut, device, copy, last, _ = block.ops
    assert device.operands[0] is first.operands[1] is original.results[0]
    assert last.operands[1] is copy.results[0]


def test_each_separated_host_consumer_gets_its_own_fill():
    fill = """    %c = "arith.constant"() <{value = 0.0 : f32}> : () -> f32
    %1 = "tensor.splat"(%c) {prov.original_sites = ["pad", "pad_1"]} : (f32) -> tensor<2xf32>"""
    text = SHARED.replace("@NEXT", "@device").replace(
        '    %1 = "tensor.empty"() {prov.original_sites = ["mul"]} : () -> tensor<2xf32>', fill)
    assert _entry(rewrite(text, sink_allocations, localize_splats)) == [
        ("arith.constant", None), ("tensor.splat", None), ("func.call", "host"), ("func.call", "device"),
        ("arith.constant", None), ("tensor.splat", None), ("func.call", "host"), ("func.return", None)]


def test_a_shared_constant_names_no_site_of_another_region():
    region = '''"builtin.module"() ({
  "func.func"() <{sym_name = "forward", function_type = (tensor<1xf32>) -> (tensor<2xf32>, tensor<2xf32>)}> ({
  ^bb0(%0: tensor<1xf32>):
    %c = "arith.constant"() <{value = 0.0 : f32}> {prov.original_sites = ["pad", "pad_1"]} : () -> f32
    %1 = "tensor.splat"(%c) {prov.original_sites = ["pad", "pad_1"]} : (f32) -> tensor<2xf32>
    %2 = "tensor.insert_slice"(%0, %1) <{static_offsets = array<i64: 0>, static_sizes = array<i64: 1>, static_strides = array<i64: 1>, operandSegmentSizes = array<i32: 1, 1, 0, 0, 0>}> {prov.original_sites = ["pad"]} : (tensor<1xf32>, tensor<2xf32>) -> tensor<2xf32>
    %3 = "tensor.empty"() {prov.original_sites = ["mul"]} : () -> tensor<2xf32>
    %d = "arith.constant"() <{value = 1.0 : f32}> {prov.original_sites = ["full"]} : () -> f32
    %4 = "tensor.splat"(%d) {prov.original_sites = ["full"]} : (f32) -> tensor<2xf32>
    "func.return"(%2, %4) : (tensor<2xf32>, tensor<2xf32>) -> ()
  }) : () -> ()
}) : () -> ()
'''
    # The pad names itself, a constant of one site is that site's work, and pad_1 belongs elsewhere.
    assert host_sites(region) == ["full", "pad"]


def test_both_rewrites_on_one_parse_equal_two_separate_passes():
    text = SHARED.replace("@NEXT", "@device").replace(
        '    %1 = "tensor.empty"', '    %pad = "arith.constant"() <{value = 0.0 : f32}> : () -> f32\n    %1 = "tensor.empty"').replace(
        '    %4 = "func.call"(%3, %1)', '    %fill = "tensor.splat"(%pad) : (f32) -> tensor<2xf32>\n'
        '    %5 = "func.call"(%3, %fill) <{callee = @host}> : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>\n'
        '    %4 = "func.call"(%5, %1)')
    first = rewrite(text, sink_allocations)
    second = rewrite(first, localize_splats)
    assert len({text, first, second, rewrite(text, localize_splats)}) == 4  # each pass changes this program
    assert rewrite(text, sink_allocations, localize_splats) == second
