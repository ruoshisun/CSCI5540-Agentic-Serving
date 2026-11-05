from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

from analyze_replay_results import analyze  # noqa: E402
from validate_replay_workload import validate  # noqa: E402


HEADER = [
    "session_id",
    "round_idx",
    "input_len",
    "output_len",
    "prefix_len",
    "tool_wait_after_ms",
]


def write_trace(path: Path, rows: list[list[object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(HEADER)
        writer.writerows(rows)


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


class ReplayPipelineTests(unittest.TestCase):
    def test_prepare_is_deterministic_and_filters_whole_sessions(self) -> None:
        with tempfile.TemporaryDirectory() as raw_tmp:
            tmp = Path(raw_tmp)
            claude = tmp / "claude.csv"
            codex = tmp / "codex.csv"
            write_trace(
                claude,
                [
                    ["a", 0, 10, 4, 0, 2],
                    ["a", 1, 5, 3, 14, 0],
                    ["too-large", 0, 90, 20, 0, 0],
                ],
            )
            write_trace(codex, [["b", 0, 20, 5, 0, 0], ["c", 0, 8, 2, 0, 0]])

            outputs: list[bytes] = []
            manifests: list[dict[str, object]] = []
            for suffix in ("one", "two"):
                output = tmp / f"workload-{suffix}.csv"
                manifest = tmp / f"manifest-{suffix}.json"
                subprocess.run(
                    [
                        sys.executable,
                        str(SCRIPTS / "prepare_replay_workload.py"),
                        "--input",
                        f"claude={claude}",
                        "--input",
                        f"codex={codex}",
                        "--output",
                        str(output),
                        "--manifest",
                        str(manifest),
                        "--max-model-len",
                        "100",
                        "--num-sessions",
                        "3",
                        "--seed",
                        "7",
                        "--arrival-pattern",
                        "constant",
                        "--arrival-rate",
                        "2",
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                outputs.append(output.read_bytes())
                manifests.append(json.loads(manifest.read_text(encoding="utf-8")))

            self.assertEqual(outputs[0], outputs[1])
            self.assertEqual(manifests[0]["output"]["sha256"], manifests[1]["output"]["sha256"])
            self.assertEqual(manifests[0]["candidate_summary"]["feasible_sessions"], 3)
            self.assertEqual(manifests[0]["candidate_summary"]["excluded_context_overflow_sessions"], 1)
            self.assertEqual(manifests[0]["output"]["sessions"], 3)
            self.assertEqual(
                [item["arrival_time_ms"] for item in manifests[0]["sessions"]],
                [0.0, 500.0, 1000.0],
            )
            report = validate(tmp / "workload-one.csv", 100, tmp / "manifest-one.json")
            self.assertTrue(report["valid"], report["errors"])

    def test_validator_catches_strict_total_length_and_final_wait(self) -> None:
        with tempfile.TemporaryDirectory() as raw_tmp:
            trace = Path(raw_tmp) / "bad.csv"
            write_trace(trace, [["a", 0, 90, 11, 0, 5]])
            report = validate(trace, 100, None)
            self.assertFalse(report["valid"])
            self.assertEqual(report["overflow_rounds"], 1)
            self.assertTrue(any("final round" in item for item in report["errors"]))

    def test_analyzer_computes_request_session_and_fairness_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as raw_tmp:
            tmp = Path(raw_tmp)
            manifest = tmp / "manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "parameters": {"max_model_len": 100},
                        "sessions": [
                            {"session_id": "s0", "depth": 2},
                            {"session_id": "s1", "depth": 1},
                        ],
                    }
                ),
                encoding="utf-8",
            )

            def record(
                session: str,
                round_idx: int,
                arrival_ms: float,
                submit: float,
                post: float,
                complete: float,
                output: int,
            ) -> dict[str, object]:
                return {
                    "session_id": session,
                    "round_idx": round_idx,
                    "request_id": f"{session}-{round_idx}",
                    "status": "SUCCESS",
                    "arrival_time_ms": arrival_ms,
                    "prefix_len": 10 * round_idx,
                    "input_len": 10,
                    "prompt_len": 10 * round_idx + 10,
                    "output_len_target": output,
                    "output_len_actual": output,
                    "submit_timestamp": submit,
                    "post_timestamp": post,
                    "complete_timestamp": complete,
                    "first_token_ms": 20.0,
                    "total_duration_ms": (complete - submit) * 1000,
                    "tool_wait_after_ms": 0,
                }

            concurrent = tmp / "concurrent.jsonl"
            write_jsonl(
                concurrent,
                [
                    record("s0", 0, 0, 100.0, 100.01, 100.11, 5),
                    record("s0", 1, 0, 100.11, 100.12, 100.30, 5),
                    record("s1", 0, 100, 100.15, 100.16, 100.50, 5),
                ],
            )
            isolated = tmp / "isolated.jsonl"
            write_jsonl(
                isolated,
                [
                    record("s0", 0, 0, 200.0, 200.01, 200.05, 5),
                    record("s0", 1, 0, 200.05, 200.06, 200.15, 5),
                    record("s1", 0, 0, 300.0, 300.01, 300.20, 5),
                ],
            )
            summary, sessions, requests = analyze(concurrent, manifest, isolated, None)
            by_id = {row["session_id"]: row for row in sessions}

            self.assertEqual(summary["sessions"]["completed"], 2)
            self.assertAlmostEqual(by_id["s0"]["jct_from_release_ms"], 300.0, places=5)
            self.assertAlmostEqual(by_id["s1"]["jct_from_release_ms"], 400.0, places=5)
            self.assertAlmostEqual(by_id["s0"]["normalized_slowdown"], 2.0, places=5)
            self.assertAlmostEqual(by_id["s1"]["normalized_slowdown"], 2.0, places=5)
            self.assertAlmostEqual(summary["sessions"]["jain_fairness_inverse_slowdown"], 1.0)
            self.assertAlmostEqual(requests[0]["tpot_ms"], 20.0, places=5)
            self.assertAlmostEqual(summary["throughput"]["requests_per_second"], 6.0)


if __name__ == "__main__":
    unittest.main()
