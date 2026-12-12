"""Rebuild the runtime graph composition of a deployed atlas.mixed.program.v1 with Merlin's runtime and write it as JSON and Markdown.

Usage: compose.py PROGRAM_JSON OUT_DIR. Requires merlin.runtime.graph on PYTHONPATH.
"""
import json
import sys
from collections import Counter
from pathlib import Path

from merlin.runtime.graph import assemble_regions, link_regions


def main(program_path, out):
    program = json.loads(Path(program_path).read_text())
    commands = program["instructions"]
    returns = program["returns"]
    inputs = list(program["inputs"]) + list(program["bindings"])
    regions = assemble_regions(commands, returns, inputs=inputs)
    same = regions == program["regions"]
    by_key = {c["key"]: c for c in commands}
    calls = []

    def bind(region):
        index = len(calls)
        ops = [by_key[k]["op"] for k in region["operations"]]
        calls.append({"call": index, "target": region["target"], "operations": region["operations"],
                      "op_kinds": dict(Counter(ops)), "inputs": region["inputs"], "outputs": region["outputs"]})
        return lambda values, runtime: [None] * len(region["outputs"])

    graph = link_regions(regions, returns, bind, inputs=inputs)
    for call, step in zip(calls, graph.steps, strict=True):
        call["releases"] = list(step.release)
    names = {**{k: f"weight/bias {v}" for k, v in program["bindings"].items()}, **{i: "graph input" for i in program["inputs"]}}
    record = {"schema": "op-example2.runtime_composition.v1", "program": str(program_path),
              "program_mlir_sha256": program["mlir_sha256"], "recipe_mapping": program["recipe"]["mapping"],
              "assemble_regions_matches_program": same, "region_counts": graph.region_counts,
              "graph_inputs": inputs, "bindings": program["bindings"], "returns": returns, "calls": calls}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "composition.json").write_text(json.dumps(record, indent=1) + "\n")
    lines = ["# Runtime graph composition", "",
             f"Rebuilt with Merlin `merlin.runtime.graph.assemble_regions` and `link_regions` from `{program_path}`.", "",
             f"assemble_regions output equals the deployed program's regions: {same}.", "",
             f"Region counts: {graph.region_counts}. Returns: {returns}.", "",
             "| Call | Target | Operations | Reads | Writes | Released after call |",
             "| --- | --- | --- | --- | --- | --- |"]
    for c in calls:
        kinds = ", ".join(f"{k} x{v}" for k, v in c["op_kinds"].items())
        reads = ", ".join(f"{s} ({names[s]})" if s in names else s for s in c["inputs"])
        lines.append(f"| {c['call']} | {c['target']} | {kinds} | {reads} | {', '.join(c['outputs'])} | {', '.join(c['releases']) or 'none'} |")
    (out / "COMPOSITION.md").write_text("\n".join(lines) + "\n")
    print(f"compose: {len(calls)} calls {graph.region_counts} match={same}")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
