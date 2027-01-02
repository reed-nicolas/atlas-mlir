#!/usr/bin/env python3
"""Estimate the time of a placed deployment with Merlin, one launch cost and one transfer each way for each launch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from merlin.contracts import load_design
from merlin.oot.repository.hooks import lower


def launch_plan(deployment, platform):
    """Return the plan that gives the deployed placement again, with the dispatches of each launch and measured rates."""
    plan = json.loads((deployment / "lowered/selected-plan.json").read_text())
    groups = json.loads((deployment / "kit/application/image-graph.json").read_text())["groups"]
    dispatches = {group["symbol"]: group["lowered"] for group in groups}
    launches = json.loads((deployment / "kit/qualification/check.json").read_text())["placed"]["launches"]
    automatic = plan["placement"]["automatic"]
    key, = automatic["selections"]
    automatic.update(platform=platform, launches={
        key: [[i for symbol in launch["images"] for i in dispatches[symbol]] for launch in launches]})
    return plan


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("deployment", type=Path, help="a folder that atlascc deploy wrote, for its first input")
    parser.add_argument("platform", type=Path, help="JSON with the rates of the host, of Atlas, and of their link")
    parser.add_argument("--out", type=Path, required=True, help="a new folder")
    args = parser.parse_args(argv)
    lowered = args.deployment / "lowered/forward"
    design, = json.loads((lowered / "context.json").read_text())["designs"].values()
    args.out.mkdir(parents=True)
    lower(Path(__file__).resolve().parents[1], args.deployment / "capture/bundle", [load_design(design)], args.out,
          check_level="none", elements=frozenset({"bf16", "f8E4M3FN"}),
          plan=launch_plan(args.deployment, json.loads(args.platform.read_text())))
    if (args.out / "forward/interface.mlir").read_bytes() != (lowered / "interface.mlir").read_bytes():
        sys.exit("error: this Merlin lowers the model to another program than the deployment has")
    cost = json.loads((args.out / "forward/dispatch-search.json").read_text())["cost_search"]
    if cost["unpriced"]:
        sys.exit(f"error: no estimate, {', '.join(cost['unpriced'])}")
    events = cost["selected"]["events"]
    count = sum(event["kind"] == "launch" for event in events)
    loaded, stored = (sum(event["bytes"] for event in events if event["kind"] == kind) for kind in ("input", "output"))
    print(f"{count} launches, {loaded} bytes in, {stored} bytes out, {cost['selected']['estimated_ns'] / 1e6:.3f} ms")


if __name__ == "__main__":
    main()
