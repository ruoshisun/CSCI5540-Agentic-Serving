#!/usr/bin/env python3
"""Replay the prepared workload against an instrumented vLLM scheduler."""

import argparse
import asyncio
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agentic_serving.replay import replay
from replay_common import load_replay_csv, sha256_file
from validate_replay_workload import validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--model", default="agentic-model")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--max-model-len", type=int, default=131072)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--wait-scale", type=float, default=1.0)
    parser.add_argument("--timeout", type=float, default=7200)
    parser.add_argument("--isolated", action="store_true",
                        help="One session at a time; skip session arrivals")
    args = parser.parse_args()
    if not math.isfinite(args.wait_scale) or args.wait_scale < 0:
        parser.error("--wait-scale must be finite and nonnegative")
    report = validate(args.trace, args.max_model_len, args.manifest)
    if not report["valid"]:
        parser.error(str(report["errors"]))
    sessions = load_replay_csv(args.trace, "workload")
    asyncio.run(replay(args, sessions, sha256_file(args.trace)))


if __name__ == "__main__":
    main()
