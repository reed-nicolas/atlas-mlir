from dataclasses import replace

import pytest

from atlas_mlir_native.options import CodegenOptions, options_from_args
from test_native_recipe_options import RECIPE_VARIANTS

# Fields without a command-line switch: only the optimized-pipeline follow-up selects them.
UNSWITCHED = {"adjacent_patterns", "exponent_page_cache", "exact_binary_lane_groups", "exact_binary_vector_preflight",
              "exact_cast_vector_preflight", "static_quantizer_sizing", "exact_binary_routes", "capture_postspill",
              "kernel_library", "device_kv_quantizer"}
CLI_VARIANTS = [(name, value) for name, value in RECIPE_VARIANTS if name not in UNSWITCHED]


def invocation(command, application):
    flags = [
        command, "--engine", "merlin_native", "--support", "synthetic", "--snapshot", "snapshot",
        "--mode", "diagnostic", "--out", "output",
    ]
    flags += ["--compile-inputs", "inputs", "--application"] if application else ["--request", "request"]
    if command == "native-compile":
        flags += ["--target-source", "target", "--abi", "auto"]
    else:
        flags += ["--artifact", "artifact"]
    return flags


@pytest.fixture(scope="module")
def parser():
    from merlin.development.targetgen.cli import build_parser

    from atlas_mlir_native.binding import AtlasNativeBinding
    return build_parser(binding=AtlasNativeBinding())


@pytest.mark.parametrize("command", ["native-compile", "native-verify"])
@pytest.mark.parametrize("application", [False, True], ids=["region", "application"])
def test_cli_recipe_defaults(parser, command, application):
    assert options_from_args(parser.parse_args(invocation(command, application))) == CodegenOptions()


@pytest.mark.parametrize("command", ["native-compile", "native-verify"])
@pytest.mark.parametrize("application", [False, True], ids=["region", "application"])
@pytest.mark.parametrize(("name", "value"), CLI_VARIANTS)
def test_each_cli_recipe_choice_roundtrips(parser, command, application, name, value):
    flags = ["--" + name.replace("_", "-")]
    if type(value) is not bool:
        flags.append(value)
    selected = options_from_args(parser.parse_args([*invocation(command, application), *flags]))
    assert selected == replace(CodegenOptions(), **{name: value})
    assert selected.identity_record()[name] == value


@pytest.mark.parametrize("name", [
    "native_pipeline", "staging_storage", "looped_operand_reuse", "quantized_operand_reuse",
])
def test_cli_rejects_invalid_recipe_enums(parser, name):
    with pytest.raises(SystemExit) as failure:
        parser.parse_args([*invocation("native-compile", False), "--" + name.replace("_", "-"), "unknown"])
    assert failure.value.code == 2


@pytest.mark.parametrize("name", sorted(UNSWITCHED))
def test_cli_has_no_switch_for_optimized_pipeline_fields(parser, name):
    with pytest.raises(SystemExit) as failure:
        parser.parse_args([*invocation("native-compile", True), "--" + name.replace("_", "-")])
    assert failure.value.code == 2
