"""Verify night-run workload selection and measured calibration without a GPU."""

import csv
import json
import shutil
import sys
import tempfile
import unittest
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from overnight_experiments import (
    Supervisor, atomic_json, calibrate_config, cleanup_offload_files,
    prepare_blocking_regression, prepare_regressions, prepare_smoke, reuse_unicode_validation,
    write_validation_workload,
)
from analyze_replay_results import analyze
from validate_replay_workload import validate


class OvernightTests(unittest.TestCase):
    def resume_fixture(self, root):
        source, target = root / "source", root / "target"
        runner = Supervisor(SimpleNamespace(
            output=target, model=Path("/model"), gpu_kv_gib=48, cpu_kv_gib=64,
            max_seqs=4, batch_tokens=4096, chunk_tokens=2048,
            enforce_eager=True, wait_scale=1,
        ))
        self.addCleanup(shutil.rmtree, runner.runtime_tmp, ignore_errors=True)
        runner.snapshot()
        shutil.copytree(runner.code, source / "code")
        shutil.copy2(target / "source-hashes.json", source / "source-hashes.json")
        shutil.copy2(target / "run-config.json", source / "run-config.json")
        trace, manifest = write_validation_workload(
            source / "code/workloads", "tracelab_128k_32s_seed0",
            [{"session_id": "s", "round_idx": 0, "arrival_time": 0,
              "prefix_len": 0, "input_len": 1, "output_len": 1, "tool_wait_after_ms": 0}],
        )
        atomic_json(source / "status.json", {"state": "stopped", "completed": ["profile", "fcfs"]})
        atomic_json(source / "isolated.profile.json", {
            "workload_sha256": json.loads(manifest.read_text())["output"]["sha256"],
            "rounds": [{"session_id": "s", "round_idx": 0, "segments": [
                {"prompt_start": 0, "prompt_end": 1, "elapsed_ms": 1},
                {"prompt_start": 1, "prompt_end": 1, "elapsed_ms": 1},
            ]}],
        })
        shutil.copy2(ROOT / "configs/scheduler.json", source / "scheduler.json")
        row = {"session_id": "s", "round_idx": 0, "status": "SUCCESS", "prompt_len": 1,
               "input_len": 1, "output_len_target": 1, "output_len_actual": 1,
               "submit_timestamp": 1, "complete_timestamp": 1.002,
               "first_token_ms": 1, "total_duration_ms": 2}
        for stage in ("profile", "fcfs"):
            directory = source / stage
            directory.mkdir()
            (directory / "replay.jsonl").write_text(json.dumps(row) + "\n")
            summary, _, _ = analyze(directory / "replay.jsonl", manifest, None, None)
            atomic_json(directory / "metrics.json", summary)
        return runner, source, manifest

    def test_resume_uses_independent_copies_without_changing_or_rerunning_baselines(self):
        with tempfile.TemporaryDirectory() as raw:
            runner, source, manifest = self.resume_fixture(Path(raw))
            original = (source / "fcfs/replay.jsonl").read_bytes()
            runner.run_stage = Mock(side_effect=AssertionError("Baseline must not be rerun"))
            runner.reuse_completed(source, manifest)
            self.assertEqual(runner.state["reused"], ["profile", "fcfs"])
            self.assertEqual(runner.profile_path.read_bytes(), (source / "isolated.profile.json").read_bytes())
            (runner.output / "fcfs/replay.jsonl").write_text("edited copy")
            self.assertEqual((source / "fcfs/replay.jsonl").read_bytes(), original)
            runner.run_stage.assert_not_called()

    def test_resume_rejects_different_engine_memory_or_batch_settings(self):
        with tempfile.TemporaryDirectory() as raw:
            runner, source, manifest = self.resume_fixture(Path(raw))
            runner.args.batch_tokens = 2048
            with self.assertRaisesRegex(ValueError, "engine settings differ"):
                runner.reuse_completed(source, manifest)
            self.assertFalse((runner.output / "profile").exists())

    def test_resume_preserves_completed_mlfq_with_its_historical_configuration(self):
        with tempfile.TemporaryDirectory() as raw:
            runner, source, manifest = self.resume_fixture(Path(raw))
            shutil.copytree(source / "fcfs", source / "mlfq")
            atomic_json(source / "mlfq/events.config.json", {"starvation_ms": 55000})
            atomic_json(source / "status.json", {
                "state": "failed", "completed": ["profile", "fcfs", "mlfq"]})
            runner.args.reuse_policies = ["fcfs", "mlfq"]
            runner.reuse_completed(source, manifest)
            self.assertEqual(runner.state["reused"], ["profile", "fcfs", "mlfq"])
            self.assertEqual((runner.output / "mlfq/events.config.json").read_bytes(),
                             (source / "mlfq/events.config.json").read_bytes())

    def test_unicode_validation_cannot_be_reused_after_parser_code_changes(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            atomic_json(root / "source-hashes.json", {"agentic_serving/replay.py": "old"})
            with self.assertRaisesRegex(ValueError, "client/engine code changed"):
                reuse_unicode_validation(root, {"agentic_serving/replay.py": "new"},
                                         {}, root / "trace", root / "manifest", root / "copy")

    def test_regressions_preserve_original_failing_round_and_create_valid_pressure_trace(self):
        trace = ROOT / "workloads/tracelab_128k_32s_seed0.csv"
        with tempfile.TemporaryDirectory() as raw:
            unicode_work, pressure_work = prepare_regressions(trace, Path(raw))
            for csv_path, manifest in (unicode_work, pressure_work):
                self.assertTrue(validate(csv_path, 131072, manifest)["valid"])
            with unicode_work[0].open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 21)
            self.assertEqual((rows[-1]["session_id"], rows[-1]["round_idx"]),
                             ("s00017", "20"))
            self.assertEqual(sum(int(r["output_len"]) for r in rows), 25213)
            self.assertEqual(json.loads(pressure_work[1].read_text())["output"]["rounds"], 60)

    def runner_stub(self):
        runner = Supervisor.__new__(Supervisor)
        runner.args = SimpleNamespace(validation_only=False, smoke_only=False,
                                      validation_receipt=None)
        runner.output = Path("/unused")
        runner.state = {"completed": []}
        runner.snapshot = Mock()
        runner.preflight = Mock()
        runner.workload = Mock(return_value=(Path("trace"), Path("manifest")))
        runner.run_stage = Mock()
        return runner

    def test_blocking_regression_preserves_mixed_contexts_and_caps_real_generation(self):
        trace = ROOT / "workloads/tracelab_128k_32s_seed0.csv"
        with tempfile.TemporaryDirectory() as raw:
            target, manifest = prepare_blocking_regression(trace, Path(raw))
            report = validate(target, 131072, manifest)
            self.assertTrue(report["valid"])
            self.assertEqual(report["sessions"], 32)
            with target.open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertGreater(max(int(r["prefix_len"]) + int(r["input_len"])
                                   for r in rows), 120000)
            self.assertTrue(all(int(r["output_len"]) <= 64 for r in rows))

    def test_full_workload_cannot_start_without_a_passed_validation_receipt(self):
        runner = self.runner_stub()
        with self.assertRaisesRegex(ValueError, "validation-only"):
            runner.run()
        runner.run_stage.assert_not_called()

    def test_full_run_configuration_serializes_the_validation_receipt_path(self):
        with tempfile.TemporaryDirectory() as raw:
            runner = Supervisor(SimpleNamespace(
                output=Path(raw), model=Path("/model"),
                validation_receipt=Path("/validation.json"), wait_scale=1,
            ))
            try:
                runner.snapshot()
                saved = json.loads((Path(raw) / "run-config.json").read_text())
                self.assertEqual(saved["validation_receipt"], "/validation.json")
            finally:
                runner.runtime_tmp.rmdir()

    def test_failed_full_profile_stops_before_any_comparison_algorithm(self):
        runner = self.runner_stub()
        runner.require_validation = Mock()
        runner.run_stage.side_effect = [None, RuntimeError("profile failed")]
        with patch("overnight_experiments.prepare_smoke", return_value=(None, None)):
            with self.assertRaisesRegex(RuntimeError, "profile failed"):
                runner.run()
        self.assertEqual([c.args[0] for c in runner.run_stage.call_args_list],
                         ["smoke", "profile"])

    def test_policy_timeout_does_not_suppress_independent_remaining_policies(self):
        runner = self.runner_stub()
        runner.args.policies = ["plas", "request_srpt", "session_srpt"]
        runner.state["completed"] = ["profile", "fcfs", "mlfq"]
        runner.state["failures"] = []
        runner.profile_path = Path("profile.json")
        runner.require_validation = Mock()
        runner.failure = Mock(side_effect=lambda *args: runner.state["failures"].append(args))
        runner.note = Mock()
        runner.write_comparison = Mock()
        runner.save = Mock()
        runner.run_stage.side_effect = [TimeoutError("Replay timeout for plas"), None, None]
        runner.run()
        self.assertEqual([c.args[0] for c in runner.run_stage.call_args_list],
                         ["plas", "request_srpt", "session_srpt"])
        self.assertEqual(runner.save.call_args.kwargs["state"], "complete_with_failures")

    def test_smoke_uses_the_smallest_complete_real_session_and_valid_manifest(self):
        base = ROOT / "workloads/tracelab_128k_32s_seed0"
        with tempfile.TemporaryDirectory() as raw:
            trace, manifest = prepare_smoke(base.with_suffix(".csv"),
                                            base.with_suffix(".manifest.json"), Path(raw))
            with trace.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["session_id"], "s00006")
            self.assertEqual(int(rows[0]["output_len"]), 2)
            self.assertEqual(float(rows[0]["arrival_time"]), 0)
            self.assertTrue(validate(trace, 131072, manifest)["valid"])

    def test_calibration_uses_measured_service_and_not_target_output_size(self):
        profile = {"rounds": [{"segments": [
            {"prompt_start": 0, "prompt_end": 100, "elapsed_ms": 10},
            {"prompt_start": 100, "prompt_end": 100, "elapsed_ms": 20},
            {"prompt_start": 100, "prompt_end": 100, "elapsed_ms": 30},
        ]}]}
        config = calibrate_config(profile)
        self.assertAlmostEqual(config["prefill_ms_per_token"], .1)
        self.assertAlmostEqual(config["base_quantum_ms"], 25)
        self.assertEqual(config["num_levels"], 16)

    def test_calibration_rejects_incomplete_profiling(self):
        with self.assertRaises(ValueError):
            calibrate_config({"rounds": []})

    def test_aging_is_longer_than_measured_long_prefill_to_avoid_constant_boosts(self):
        profile = {"rounds": [{"segments": [
            {"prompt_start": 0, "prompt_end": 2000, "elapsed_ms": 10000},
            {"prompt_start": 2000, "prompt_end": 2000, "elapsed_ms": 20},
        ]}]}
        config = calibrate_config(profile)
        self.assertEqual(config["starvation_ms"], 20000)
        self.assertEqual(config["base_quantum_ms"], 20)

    def test_status_replacement_leaves_a_complete_json_document(self):
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "status.json"
            atomic_json(path, {"state": "starting"})
            atomic_json(path, {"state": "running", "completed": ["smoke"]})
            self.assertEqual(json.loads(path.read_text())["completed"], ["smoke"])
            self.assertFalse(path.with_name("status.json.tmp").exists())

    def test_cleanup_only_unlinks_owned_offload_files_from_this_server_log(self):
        with tempfile.TemporaryDirectory() as raw:
            log = Path(raw) / "server.log"
            owned = "/dev/shm/vllm_offload_aabb-1234.mmap"
            log.write_text(f"Created mmap file {owned} (68.72 GB)\n"
                           "Created mmap file /tmp/unrelated.mmap (1 GB)\n")
            original_stat = Path.stat

            def stat(path, **kwargs):
                return (SimpleNamespace(st_uid=123) if str(path) == owned
                        else original_stat(path, **kwargs))

            with patch("overnight_experiments.os.geteuid", return_value=123), \
                    patch.object(Path, "stat", stat), \
                    patch.object(Path, "is_symlink", return_value=False), \
                    patch.object(Path, "unlink") as unlink:
                self.assertEqual(cleanup_offload_files(log), [owned])
                unlink.assert_called_once()


if __name__ == "__main__":
    unittest.main()
