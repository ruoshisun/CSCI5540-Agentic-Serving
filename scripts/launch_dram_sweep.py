#!/usr/bin/env python3
"""Preview by default; --run explicitly launches the prepared sweep tomorrow."""

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import subprocess
import sys

from dram_sweep import ROOT, load_plan, require_prerequisite


def launch(plan_path, output, run=False, policy_timeout=None):
    plan = load_plan(plan_path)
    if policy_timeout is not None and (not math.isfinite(policy_timeout) or policy_timeout <= 0):
        raise ValueError("--policy-timeout must be finite and positive")
    if not run:
        return {"launched": False, "plan": str(plan_path),
                "prerequisite": plan["prerequisite"], "workload": plan["workload_summary"],
                "cells": plan["cells"], "policy_timeout": policy_timeout or plan["policy_timeout"]}
    # Check before creating output or forking, so running prerequisites cause no side effects.
    require_prerequisite(plan)
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    command = [sys.executable, "-u", str(Path(__file__).with_name("dram_sweep.py")),
               "--plan", str(plan_path.resolve()), "--output", str(output)]
    if policy_timeout is not None:
        command += ["--policy-timeout", str(policy_timeout)]
    with (output / "supervisor.log").open("w") as stream:
        process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                                   stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    result = {"launched": True, "pid": process.pid, "output": str(output), "command": command}
    (output / "launcher.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=ROOT / "configs/dram_sweep_10s.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (
        "dram-sweep-gpu0-" + datetime.now().strftime("%Y%m%d-%H%M%S")))
    parser.add_argument("--run", action="store_true", help="Start only after prerequisite has succeeded")
    parser.add_argument("--policy-timeout", type=float)
    args = parser.parse_args()
    print(json.dumps(launch(args.plan, args.output, args.run, args.policy_timeout), indent=2))


if __name__ == "__main__":
    main()
