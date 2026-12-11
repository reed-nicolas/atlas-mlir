"""Verify newly executed kit positives and output-changing one-byte controls."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

from atlas_mlir.deploy_authored import deployment_design
from atlas_mlir.exactness.penguin_model import penguin_identity
from check_delay_floors import check_image
from check_dma_ring import check_binary

root = Path.cwd()
receipts = root / "receipts/round13"
tag = sys.argv[1] if len(sys.argv) > 1 else "qualified"
assert re.fullmatch(r"[a-z0-9_-]+", tag) and not re.search(r"hammer|vlsi|tstech16c|tstech16i", tag, re.I)
with (root / "../integrate/receipts/kit-reference-comparison.tsv").open() as stream:
    reviewed = {row["kit"]: row for row in csv.DictReader(stream, delimiter="\t")}
assert len(reviewed) == 29
with (root / "../integrate/receipts/kits.tsv").open() as stream:
    baseline = {row["kit"]: row for row in csv.DictReader(stream, delimiter="\t")}
assert baseline.keys() == reviewed.keys()
design = deployment_design(None)
identity = penguin_identity()
images, records, pending = set(), {}, []


def cases(out):
    stock = out / "check.json"
    if stock.is_file():
        return json.loads(stock.read_text()), out / "exact/positive", out / "exact/negative", "stock"
    exact = out / "exact"
    negative = out / "compact-negative"
    if not (negative / "receipt.json").is_file():
        return None
    companion = json.loads((negative / "receipt.json").read_text())
    assert companion["build"] == json.loads((exact / "host-build.json").read_text())
    if (exact / "positive/result.json").is_file() and (exact / "negative-byte-flip.json").is_file():
        positive = exact / "positive"
        before = json.loads((positive / "result.json").read_text())
        assert companion["byte_flip"] == json.loads((exact / "negative-byte-flip.json").read_text())
        method = "stock positive and concurrent compact mutation"
    else:
        compact = out / "compact-positive"
        if not (compact / "receipt.json").is_file():
            return None
        other = json.loads((compact / "receipt.json").read_text())
        assert {k: v for k, v in other.items() if k != "case"} == {
            k: v for k, v in companion.items() if k != "case"}
        positive = compact / "positive"
        before = other["case"]
        method = "concurrent compact executions"
    after = companion.pop("case")
    assert [row["expected_sha256"] for row in before["outputs"]] == [
        row["expected_sha256"] for row in after["outputs"]]
    result = dict(companion, status="PASS", positive=before, negative=after, same_application_library=True,
                  same_instruction_images=True, independent_expected_unchanged=True)
    return result, positive, negative / "negative", method


for name, row in sorted(reviewed.items()):
    assert re.fullmatch(r"[a-z0-9_-]+", name) and not re.search(r"hammer|vlsi|tstech16c|tstech16i", name, re.I)
    out = root / f"tmp/round13/{tag}-kits-run" / name / "out"
    pair = cases(out)
    if pair is None:
        pending.append(name)
        continue
    check, positive_root, negative_root, method = pair
    manifest_raw = (out / "bundle/manifest.json").read_bytes()
    assert sha256(manifest_raw).hexdigest() == check["bundle_manifest_sha256"]
    deployment = json.loads(manifest_raw)["deployment"]
    library = out / "exact/application.so"
    assert sha256(library.read_bytes()).hexdigest() == check["build"]["library_sha256"]
    assert check["model_checkout"] == identity and check["status"] == "PASS"
    assert check["same_application_library"] and check["same_instruction_images"]
    assert check["independent_expected_unchanged"] and check["byte_flip"]["changed_byte_count"] == 1
    before, after = check["positive"], check["negative"]
    assert before["result"] == "EXACT" and after["result"] == "MISMATCH"
    assert all(len(run["outputs"]) == 1 for run in (before, after))
    assert before["outputs"][0]["sha256"] == row["positive_sha256"], name
    assert after["outputs"][0]["sha256"] == row["mutated_sha256"], name
    assert before["outputs"][0]["sha256"] != after["outputs"][0]["sha256"], name
    assert before["launch_count"] == after["launch_count"] == int(baseline[name]["launches"]), name
    assert check["byte_flip"]["input_byte_offset"] == int(baseline[name]["mutated_input_byte"]), name
    for run, case_root in ((before, positive_root), (after, negative_root)):
        assert run["run_status"] == run["bind_status"] == 0
        assert run["immutable_buffers_unchanged"] and run["dma"]["bounds_checked_per_transfer"]
        runtime = case_root / run["runtime_path"]
        assert run["case"] in ("positive", "negative") and run["runtime_path"] == "execution/runtime.json"
        assert sha256(runtime.read_bytes()).hexdigest() == run["runtime_sha256"]
        for output in run["outputs"]:
            assert re.fullmatch(r"output_[0-9]+\.bin", output["path"])
            assert sha256((case_root / output["path"]).read_bytes()).hexdigest() == output["sha256"]
    plans = []
    for published, executed in zip(deployment["provider"]["images"], check["instruction_images"], strict=True):
        member = published["path"]
        assert re.fullmatch(r"tiles/[0-9]+/program\.bin", member) and member == executed["path"]
        binary = out / "bundle/application" / member
        payload = binary.read_bytes()
        key = sha256(payload).hexdigest()
        assert key == published["sha256"] == executed["sha256"]
        assert len(payload) == published["bytes"] == executed["bytes"]
        if key not in images:
            assert not check_image(design, payload) and check_binary(payload)["status"] == "PASS"
        images.add(key)
        plans.append(sha256(binary.with_name("execution_plan.json").read_bytes()).hexdigest())
    records[name] = dict(check=check, plan_sha256=plans, execution=method)

if pending:
    sys.exit(f"Verified {len(records)} kits. Pending: {', '.join(pending)}")
(receipts / "kit-executions.json").write_text(json.dumps(records, indent=2) + "\n")
with (receipts / "kits.tsv").open("w") as stream:
    writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
    writer.writerow(("kit", "positive", "one_byte_control", "launches", "dma_load_bytes", "dma_store_bytes",
                     "positive_sha256", "mutated_sha256", "execution"))
    for kit, record in records.items():
        check = record["check"]
        before, after = check["positive"], check["negative"]
        writer.writerow((kit, before["result"], after["result"], before["launch_count"],
                         before["dma"]["bytes"]["load"], before["dma"]["bytes"]["store"],
                         before["outputs"][0]["sha256"], after["outputs"][0]["sha256"], record["execution"]))
print(f"Verified {len(records)} fresh kit pairs and {len(images)} distinct images.")
