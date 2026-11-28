#!/usr/bin/env python3
"""Detach the experiment supervisor from this terminal and print its PID."""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args, remaining = parser.parse_known_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    command = [sys.executable, "-u", str(Path(__file__).with_name("overnight_experiments.py")),
               "--output", str(output), *remaining]
    with (output / "supervisor.log").open("w") as stream:
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream,
                                   stderr=subprocess.STDOUT, start_new_session=True)
    result = {"pid": process.pid, "output": str(output), "command": command}
    (output / "launcher.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
