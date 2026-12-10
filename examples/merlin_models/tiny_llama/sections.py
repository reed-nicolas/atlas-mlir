"""Capture and run the first TinyLlama attention block at a fixed prefill shape."""

import argparse
from collections import Counter
import ctypes
from hashlib import sha256
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from atlas_mlir.torchao import activate
from atlas_mlir_native.mixed import digest

CHECKPOINT = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
REVISION = "fe8a4ea1ffedaf415f4da2f062534de366a451e6"
CONFIG_SHA256 = "486bedda3a6988332e60d9638a09ca4b260d34ebcf1b19e22cf3b140b63d8fe9"
SITE = "model.layers.0.self_attn"
TOKENS = 4


class Attention(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.model = torch.nn.Module()
        self.model.model.layers = torch.nn.ModuleDict({"0": torch.nn.Module()})
        self.model.model.layers["0"].self_attn = model.model.layers[0].self_attn
        self.policy_site_scope = (SITE,)

    def forward(self, hidden, cos, sin, mask):
        attention = self.model.model.layers["0"].self_attn
        return attention(hidden, position_embeddings=(cos, sin), attention_mask=mask)[0]


@torch.no_grad()
def capture(config, exported, out):
    from exporter import fx_export, load_quantized
    from scripts.tile_flow.verify_bundle import run as verify_bundle

    if config.name != REVISION or digest(config / "config.json") != CONFIG_SHA256:
        raise ValueError(f"select the TinyLlama snapshot at {REVISION}")
    manifest = json.loads((exported / "manifest.json").read_text())
    identity = manifest["model"]["checkpoint"]
    if identity["id"] != CHECKPOINT and Path(identity["id"]).name != REVISION:
        raise ValueError("export does not identify the TinyLlama checkpoint")
    if expected := identity.get("config_json_sha256"):
        if digest(config / "config.json") != expected:
            raise ValueError("checkpoint config differs from the export manifest")

    source = out / "source"
    (source / "export").mkdir(parents=True)
    for name in ("manifest.json", "policy.json", "model.safetensors"):
        shutil.copyfile(exported / name, source / "export" / name)
    policy = json.loads((source / "export/policy.json").read_text())
    model, _, _ = load_quantized.load_quantized(str(config), source / "export", mode="ref_conv")
    section = Attention(model).eval()
    cos, sin = fx_export.causal_rope_tables(model, TOKENS)
    mask = fx_export.causal_prefill_mask(TOKENS, TOKENS)
    cases = []
    generator = torch.Generator().manual_seed(41)
    prompts = torch.randint(model.config.vocab_size, (2, TOKENS), generator=generator)
    prompts[1, 0] = prompts[0, 0]
    for tokens in prompts.split(1):
        hidden = model.model.layers[0].input_layernorm(model.model.embed_tokens(tokens))
        cases.append((hidden, cos.clone(), sin.clone(), mask.clone()))
    provenance = {"export_manifest_sha256": digest(source / "export/manifest.json"),
                  "checkpoint_revision": REVISION, "checkpoint_config_sha256": CONFIG_SHA256,
                  "boundary": SITE, "prompts": prompts.tolist()}
    report = fx_export.capture_fx(section, cases, source / "fx", policy=policy, provenance=provenance,
                                  native_fp8="uint8")
    if report["status"] != "passed":
        raise ValueError("attention FX verification failed")
    if not verify_bundle(source / "export", source / "fx", source / "verify_bundle.json")["ok"]:
        raise ValueError("attention bundle verification failed")
    return source


class AttentionReference(torch.fx.Interpreter):
    """Replay the exported slice with the MXU1 oracle and chip BF16 add."""

    def __init__(self, module, chip_add_sites):
        from chip.chip_ops import ChipVPU

        super().__init__(module)
        self.chip_add_sites = chip_add_sites
        self.vpu = ChipVPU()

    def run_node(self, node):
        if node.name in self.chip_add_sites:
            args, _ = self.fetch_args_kwargs_from_env(node)
            return self.vpu.add(*args)
        return super().run_node(node)

    def call_function(self, target, args, kwargs):
        op = str(target)
        if op not in ("atlas.qlinear.default", "atlas.qk_matmul.default", "atlas.pv_matmul.default"):
            result = super().call_function(target, args, kwargs)
            if op in ("aten.softmax.int", "aten._softmax.default"):
                self.probabilities = result
            return result
        from atlas_mlir_native.reference_eval.device import bf16_values, matmul_codes

        lhs, sx, rhs, sw, *options = args
        accumulator = matmul_codes(lhs.numpy(), rhs.numpy().swapaxes(-1, -2), unit="mxu1")
        scale = sx.numpy() + (sw.numpy().swapaxes(-1, -2) if sw.ndim >= 2 else sw.numpy())
        if (scale < -126).any() or (scale > 127).any():
            raise ValueError("readout exponent is outside the tile contract")
        result = torch.from_numpy(np.ldexp(bf16_values(accumulator), scale))
        if op == "atlas.qlinear.default":
            if options != [None, "bfloat16", "atlas_e4m3"]:
                raise ValueError("expected bias-free BF16 projection")
            return result.bfloat16()
        if options not in ([], [0]):
            raise ValueError("expected unshifted FP32 attention contraction")
        return result


def compile_slice(source, out, spec):
    from atlas_mlir.toolchain import bin_dir, data_root
    from atlas_mlir_native.authored_application import publish_application
    from atlas_mlir_native.authored_capture import capture_authored
    from atlas_mlir_native.export_loader import load_export
    from atlas_mlir_native.mixed import MixedProgram, _describe
    from atlas_mlir_native.mixed_authored import AuthoredSource
    from merlin.compiler.frontend import open_bundle
    from merlin.compiler.frontend.prepare import prepare_program
    from merlin.contracts import load_design
    from merlin.verification.numerical import load_arguments

    export = load_export(source)
    bundle = capture_authored(export, out / "capture")
    binding = json.loads((bundle.parent / "source.json").read_text())
    if (binding["bundle_sha256"] != digest(bundle / "bundle.json")
            or binding["adapter"]["policy_sha256"] != export.metadata["policy_sha256"]):
        raise ValueError("prepared source differs from the authenticated capture")
    dialects = AuthoredSource.dialects
    program = open_bundle(bundle, dialects=dialects).program("forward")
    prepared = prepare_program(program, "as_authored", elements=frozenset({"bf16"}), dialects=dialects,
                               storage_type=lambda arg: {"ui8": "i8"}.get(arg.tensor.dtype, arg.tensor.dtype))
    path = out / "prepared.mlir"
    path.write_text(prepared.prepared_text)
    adapter = AuthoredSource(path, arguments=program.arguments, values=load_arguments(program),
                             receipt=binding["adapter"])
    design = load_design(spec)
    manifest = {**_describe(adapter), "source_sha256": binding["bundle_sha256"],
                "mlir_sha256": digest(path), "design_sha256": design.sha256}
    path = out / "mixed.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    mixed = MixedProgram(adapter, manifest, digest(path))
    device = Counter(row["op"] for row in adapter.commands if row["target"] == "device")
    if device != {"atlas.qlinear": 4, "atlas.qk_matmul": 1, "atlas.pv_matmul": 1, "aten.add.Tensor": 2}:
        raise ValueError(f"unexpected attention device sites: {device}")
    root = data_root()
    application = out / "application"
    publish_application(mixed, design, application, clock=500_000_000,
                        binaries=bin_dir(root), runtime=root / "runtime")
    deployment = json.loads((application / "deployment.json").read_text())
    slots = {key: str(value.type) for key, value in adapter.slots.items()}
    commands = {row["key"]: row for row in adapter.commands}
    regions = []
    for i, (region, call) in enumerate(zip(mixed.manifest["regions"], deployment["calls"], strict=True)):
        ops = [adapter.nodes[key] for key in region["operations"]]
        regions.append(dict(index=i, target=region["target"],
                            inputs={key: slots[key] for key in region["inputs"]},
                            outputs={key: slots[key] for key in region["outputs"]},
                            operations=[dict(operator=commands[key]["op"], id=key,
                                             source_operator=getattr(op.attributes.get("prov.aten"), "data", None),
                                             sites=[site.data for site in op.attributes.get("prov.original_sites", ())])
                                        for key, op in zip(region["operations"], ops, strict=True)],
                            launches=call.get("launches_per_invocation", 0)))
    report = dict(input_types={key: slots[key] for key in adapter.inputs},
                  parameters=adapter.bindings, returns={key: slots[key] for key in adapter.returns},
                  regions=regions, images=deployment["provider"]["images"],
                  source_sha256=export.inventory["fx/model.pt2"]["sha256"],
                  mixed_sha256=mixed.program_sha256)
    (out / "regions.json").write_text(json.dumps(report, indent=2) + "\n")
    return export, deployment


@torch.no_grad()
def validate(export, deployment, out):
    from atlas_mlir.exactness import check_model
    from atlas_mlir.export_intake import load_saved_program
    from atlas_mlir.toolchain import data_root
    from safetensors.torch import load_file

    program, _ = load_saved_program(export)
    fixtures = load_file(export.fixtures_path)
    cases = [tuple(fixtures[record.name] for record in case.inputs) for case in export.fixtures]
    regions = json.loads((out / "regions.json").read_text())["regions"]
    chip_add_sites = {site for region, call in zip(regions, deployment["calls"], strict=True)
                      if call["placement"] == "accelerator" for op in region["operations"]
                      if op["operator"] == "aten.add.Tensor" for site in op["sites"]}
    oracle = AttentionReference(program.module(), chip_add_sites)
    goldens = []
    for case in cases:
        oracle.probabilities = None
        goldens.append(oracle.run(*case).contiguous().view(torch.uint16).numpy())
        probabilities = oracle.probabilities
        if probabilities is None or probabilities.dtype != torch.float32:
            raise ValueError("expected captured FP32 softmax")
        masked = case[-1] < 0
        if torch.any(probabilities.masked_select(masked) != 0) or not torch.all(probabilities.sum(-1) > 0):
            raise ValueError("independent evaluation did not respect the causal mask")
    if len(goldens) != 2 or not all(np.any(gold) for gold in goldens) or np.array_equal(*goldens):
        raise ValueError("independent references must be nonzero and distinguish both inputs")
    np.savez(out / "expected.npz", **{f"case_{i}": gold for i, gold in enumerate(goldens)})

    application = out / "application"
    check_model.bind_sources(data_root(), ("model_runtime", "penguin_model", "penguin_runtime"))
    identity = check_model.model_checkout_identity()
    images, plans = [], {}
    for row in deployment["provider"]["images"]:
        path = application / row["path"]
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != row["sha256"]:
            raise ValueError("published Atlas image changed")
        images.append(raw)
        plans[row["sha256"]] = json.loads(path.with_name("execution_plan.json").read_text())

    library, build = check_model.build_library(out, out)
    host, _ = check_model.memory_windows(deployment)
    window = check_model.FixedWindow(host["address"], host["bytes"])
    params = deployment["parameters"]
    payload = bytearray(deployment["window_required_bytes"])
    raw = (application / params["path"]).read_bytes()
    if sha256(raw).hexdigest() != params["sha256"] or len(raw) != params["bytes"]:
        raise ValueError("published parameter bytes changed")
    start = params["address"] - host["address"]
    payload[start:start + len(raw)] = raw
    receipts = []
    try:
        library = ctypes.CDLL(str(library))
        for i, (case, gold) in enumerate(zip(cases, goldens, strict=True)):
            for row, value in zip(deployment["inputs"], case, strict=True):
                raw = value.contiguous().view(torch.uint8).numpy().tobytes()
                if len(raw) != row["bytes"]:
                    raise ValueError("fixture input differs from the published ABI")
                start = row["address"] - host["address"]
                payload[start:start + len(raw)] = raw
            label = f"case-{i}"
            result = check_model.run_case(label, bytes(payload), library, deployment, images, plans,
                                          {0: gold.tobytes()}, out / label, atlas_root=data_root())
            if result["result"] != "EXACT":
                raise ValueError(f"attention differs from its independent reference on {label}")
            receipts.append(result)

        # Flip the sign bit of the largest-magnitude BF16 hidden value in the last prompt.
        hidden = deployment["inputs"][0]
        offset = 2 * int(cases[-1][0].abs().argmax()) + 1
        start = hidden["address"] - host["address"]
        original = payload[start + offset]
        payload[start + offset] ^= 0x80
        mutation = check_model.run_case("mutation", bytes(payload), library, deployment, images, plans,
                                        {0: goldens[-1].tobytes()}, out / "mutation", atlas_root=data_root())
        if mutation["result"] != "MISMATCH":
            raise ValueError("one-byte hidden input mutation did not change the attention output")
        mutation["input_change"] = dict(case=receipts[-1]["case"], input=hidden["id"], byte_offset=offset,
                                        before=original, after=payload[start + offset])
    finally:
        window.close()
    check_model.write_json(out / "exact.json", dict(result="EXACT", penguin=identity, host=build,
                                                    cases=receipts, mutation=mutation))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "export", "out", "spec"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    activate()
    torch.set_num_threads(1)
    print("Capturing layer 0 attention", flush=True)
    source = capture(args.config, args.export, args.out)
    print("Compiling Merlin regions", flush=True)
    export, deployment = compile_slice(source, args.out, args.spec)
    print("Comparing the compiled graph with the independent MXU1 reference", flush=True)
    validate(export, deployment, args.out)
    print("EXACT")


if __name__ == "__main__":
    main()
