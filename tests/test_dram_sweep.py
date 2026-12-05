"""CPU-only checks for cohort integrity, launch guards, and capacity comparisons."""

import csv
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from dram_sweep import collect_results, load_plan, require_prerequisite
from launch_dram_sweep import launch
from prepare_dram_sweep import prepare
from validate_replay_workload import validate


class DRAMSweepTests(unittest.TestCase):
    def prepare(self, directory, suffix="one"):
        recorded = json.loads((ROOT / "configs/dram_sweep_10s.json").read_text())
        prior = directory / "fixture"
        prior.mkdir(exist_ok=True)
        (prior / "run-config.json").write_text(json.dumps(recorded["settings"]))
        (prior / "scheduler.json").write_text(json.dumps(recorded["fixed_scheduler_config"]))
        return prepare(ROOT / "workloads/tracelab_128k_32s_seed0.csv",
                       ROOT / "workloads/tracelab_128k_32s_seed0.manifest.json",
                       directory / suffix, directory / (suffix + ".plan.json"),
                       prior)

    def test_committed_plan_previews_without_server_files(self):
        result = launch(ROOT / "configs/dram_sweep_10s.json", ROOT / "unused")
        self.assertFalse(result["launched"])
        self.assertEqual(len(result["cells"]), 9)

    def test_cohort_is_deterministic_complete_and_identical_across_nine_cells(self):
        with tempfile.TemporaryDirectory() as raw:
            directory = Path(raw)
            a, b = self.prepare(directory), self.prepare(directory, "two")
            self.assertEqual(Path(a["trace"]).read_bytes(), Path(b["trace"]).read_bytes())
            self.assertEqual(a["cells"], b["cells"])
            self.assertEqual(a["workload_summary"]["sessions"], 10)
            self.assertEqual(a["workload_summary"]["rounds"], 119)
            self.assertEqual(a["workload_summary"]["source_counts"], {"claude": 5, "codex": 5})
            self.assertEqual(len(a["workload_summary"]["context_counts"]), 4)
            self.assertTrue(validate(Path(a["trace"]), 131072, Path(a["manifest"]))["valid"])
            with (ROOT / "workloads/tracelab_128k_32s_seed0.csv").open() as stream:
                original = list(csv.DictReader(stream))
            with Path(a["trace"]).open() as stream:
                subset = list(csv.DictReader(stream))
            ids = {r["session_id"] for r in subset}
            selected_original = [r for r in original if r["session_id"] in ids]
            strip = lambda rows: sorted(tuple((k, v) for k, v in sorted(r.items()) if k != "arrival_time") for r in rows)
            self.assertEqual(strip(selected_original), strip(subset))
            self.assertEqual({(c["cpu_kv_gib"], c["policy"]) for c in a["cells"]},
                             {(n, p) for n in (8, 32, 128) for p in ("fcfs", "mlfq", "plas")})

    def test_changed_workload_is_rejected(self):
        with tempfile.TemporaryDirectory() as raw:
            directory = Path(raw)
            plan = self.prepare(directory)
            with Path(plan["trace"]).open("a") as stream:
                stream.write("\n")
            with self.assertRaisesRegex(ValueError, "workload/manifest"):
                load_plan(directory / "one.plan.json")

    def test_preview_does_not_check_completion_or_spawn_processes(self):
        with tempfile.TemporaryDirectory() as raw:
            directory = Path(raw)
            self.prepare(directory)
            with patch("launch_dram_sweep.subprocess.Popen") as popen, \
                    patch("launch_dram_sweep.require_prerequisite") as guard:
                result = launch(directory / "one.plan.json", directory / "unused")
            self.assertFalse(result["launched"])
            self.assertFalse((directory / "unused").exists())
            popen.assert_not_called()
            guard.assert_not_called()

    def test_running_prerequisite_blocks_before_output_creation_and_process_spawn(self):
        with tempfile.TemporaryDirectory() as raw:
            directory = Path(raw)
            plan = self.prepare(directory)
            prior = directory / "running"
            prior.mkdir()
            (prior / "status.json").write_text(json.dumps({"state": "running"}))
            plan["prerequisite"] = str(prior)
            with patch("launch_dram_sweep.load_plan", return_value=plan), \
                    patch("launch_dram_sweep.subprocess.Popen") as popen:
                with self.assertRaisesRegex(ValueError, "not successfully finished"):
                    launch(directory / "one.plan.json", directory / "unused", run=True)
            self.assertFalse((directory / "unused").exists())
            popen.assert_not_called()

    def test_complete_prerequisite_requires_validated_unchanged_sources(self):
        with tempfile.TemporaryDirectory() as raw:
            directory = Path(raw)
            plan = self.prepare(directory)
            prior = directory / "prior"
            prior.mkdir()
            plan["prerequisite"] = str(prior)
            for name, value in {
                "status.json": {"state": "complete", "failures": [], "completed": ["fcfs", "mlfq", "plas"]},
                "offload-validation.json": {"state": "passed"},
                "source-hashes.json": plan["source_hashes"],
                "scheduler.json": plan["fixed_scheduler_config"],
                "run-config.json": plan["settings"],
            }.items():
                (prior / name).write_text(json.dumps(value))
            for name in plan["source_hashes"]:
                target = prior / "code" / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT / name, target)
            for policy in ("fcfs", "mlfq", "plas"):
                (prior / policy).mkdir()
                (prior / policy / "metrics.json").write_text(json.dumps({
                    "requests": {"successful": 659, "failed": 0}, "sessions": {"completed": 32}}))
            self.assertEqual(require_prerequisite(plan)["state"], "complete")
            (prior / "code/agentic_serving/scheduler.py").write_text("changed")
            with self.assertRaisesRegex(ValueError, "validated prerequisite"):
                require_prerequisite(plan)

    def test_comparison_pairs_each_policy_with_same_capacity_fcfs(self):
        with tempfile.TemporaryDirectory() as raw:
            directory = Path(raw)
            cells = []
            for capacity, policy, wall in [(8, "fcfs", 100), (8, "plas", 120),
                                            (32, "fcfs", 50), (32, "plas", 40)]:
                cell = {"name": f"{capacity}-{policy}", "cpu_kv_gib": capacity, "policy": policy}
                cells.append(cell)
                stage = directory / cell["name"]
                stage.mkdir()
                metrics = {"sessions": {"completed": 10, "jct_from_release_ms": {"mean": wall, "p50": wall, "p95": wall}},
                           "requests": {"successful": 119, "ttft_ms": {"p50": 1}},
                           "run_duration_seconds": wall, "throughput": {"output_tokens_per_second": 100}}
                telemetry = {"totals": {}, "mean_nonempty_batch_size": 2,
                             "instrumentation_fraction_of_execution_windows": .001,
                             "dram": {"chunk_bytes": 2097152}}
                (stage / "metrics.json").write_text(json.dumps(metrics))
                (stage / "telemetry-summary.json").write_text(json.dumps(telemetry))
            rows = collect_results(directory, {"cells": cells})
            ratios = {r["cpu_kv_gib"]: r["wall_seconds_relative_to_fcfs"] for r in rows if r["policy"] == "plas"}
            self.assertEqual(ratios, {8: 1.2, 32: .8})


if __name__ == "__main__":
    unittest.main()
