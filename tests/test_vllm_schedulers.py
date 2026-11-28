"""Real vLLM scheduler/KV tests on CPU, with synthetic model-runner outputs.

No weights, GPU execution, or HTTP mock server are used. These tests verify
batch membership and KV lifecycle; they do not establish model performance.
"""

import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch


HAS_VLLM = importlib.util.find_spec("vllm") is not None


@unittest.skipUnless(HAS_VLLM, "Requires the local vLLM 0.28.0 environment")
class VLLMSchedulerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from vllm.config import ModelConfig

        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        model = cls.root / "model"
        model.mkdir()
        (model / "config.json").write_text(json.dumps({
            "architectures": ["LlamaForCausalLM"], "model_type": "llama",
            "hidden_size": 64, "intermediate_size": 128,
            "num_attention_heads": 4, "num_key_value_heads": 2,
            "num_hidden_layers": 2, "max_position_embeddings": 256,
            "vocab_size": 128, "torch_dtype": "float32",
        }))
        cls.model_config = ModelConfig(model=str(model), dtype="float32",
                                       skip_tokenizer_init=True, max_model_len=256)
        cls.dtype = torch.float32

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def make_scheduler(self, name="plas", max_seqs=1, budget=32,
                       num_blocks=100, prefix=True, profile=None):
        from vllm.config import (
            CacheConfig, DeviceConfig, ParallelConfig, SchedulerConfig, VllmConfig,
        )
        from vllm.v1.core.kv_cache_utils import init_none_hash
        from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
        from vllm.v1.kv_cache_interface import (
            FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec,
        )
        from vllm.v1.structured_output import StructuredOutputManager
        from agentic_serving.scheduler import (
            FCFSScheduler, MLFQScheduler, PLASScheduler,
            RequestSRPTScheduler, SessionSRPTScheduler, engine_signature,
        )
        from vllm.utils.hashing import sha256

        init_none_hash(sha256)
        config = VllmConfig(
            model_config=self.model_config, device_config=DeviceConfig(device="cpu"),
            scheduler_config=SchedulerConfig(
                max_num_seqs=max_seqs, max_num_batched_tokens=budget,
                max_model_len=256, is_encoder_decoder=False,
                async_scheduling=False,
                policy="fcfs" if name == "fcfs" else "priority",
            ),
            cache_config=CacheConfig(block_size=16, enable_prefix_caching=prefix),
            parallel_config=ParallelConfig(),
        )
        config.cache_config.num_gpu_blocks = num_blocks
        register_all_kvcache_specs(config)
        kv = KVCacheConfig(
            num_blocks=num_blocks, kv_cache_tensors=[],
            kv_cache_groups=[KVCacheGroupSpec(["layer"], FullAttentionSpec(
                block_size=16, num_kv_heads=1, head_size=1, dtype=self.dtype
            ))],
        )
        cfg_path = self.root / f"{self._testMethodName}-{name}.json"
        events = self.root / f"{self._testMethodName}-{name}.jsonl"
        cfg = {"base_quantum_ms": 10, "num_levels": 5,
               "starvation_ms": 1000, "prefill_ms_per_token": 1,
               "event_log": str(events)}
        if profile:
            profile["engine_signature"] = engine_signature(config, 16)
            pp = cfg_path.with_suffix(".profile.json")
            pp.write_text(json.dumps(profile))
            cfg["profile_path"] = str(pp)
        cfg_path.write_text(json.dumps(cfg))
        klass = {"fcfs": FCFSScheduler, "mlfq": MLFQScheduler,
                 "plas": PLASScheduler, "request_srpt": RequestSRPTScheduler,
                 "session_srpt": SessionSRPTScheduler}[name]
        with patch.dict(os.environ, {"AGENTIC_SCHED_CONFIG": str(cfg_path)}):
            scheduler = klass(vllm_config=config, kv_cache_config=kv,
                              structured_output_manager=StructuredOutputManager(config),
                              block_size=16)
        scheduler._clock = lambda: self.now
        self.now = 0.0
        self.addCleanup(scheduler.shutdown)
        return scheduler, events

    def request(self, rid, sid=None, idx=0, prompt=10, output=3, arrival=0):
        from vllm.sampling_params import SamplingParams
        from vllm.utils.hashing import sha256
        from vllm.v1.core.kv_cache_utils import get_request_block_hasher
        from vllm.v1.request import Request
        from agentic_serving.replay import metadata

        params = SamplingParams(max_tokens=output, ignore_eos=True,
                                extra_args=metadata("run", "digest", sid or rid,
                                                    idx, False))
        params.update_from_generation_config({}, 127)
        return Request(rid, [11] * prompt, params, None, arrival_time=arrival,
                       block_hasher=get_request_block_hasher(16, sha256))

    def settle(self, scheduler, output, elapsed_ms=1):
        from vllm.v1.outputs import ModelRunnerOutput

        rids = list(output.num_scheduled_tokens)
        sampled = [[42] if scheduler.requests[rid].num_computed_tokens >=
                   scheduler.requests[rid].num_prompt_tokens else [] for rid in rids]
        self.now += elapsed_ms / 1000
        return scheduler.update_from_output(output, ModelRunnerOutput(
            req_ids=rids, req_id_to_index={r: i for i, r in enumerate(rids)},
            sampled_token_ids=sampled,
        ))

    def test_plas_preempts_running_call_and_resumes_with_exact_output_history(self):
        scheduler, _ = self.make_scheduler()
        a = self.request("a", output=3)
        scheduler.add_request(a)
        self.settle(scheduler, scheduler.schedule(), elapsed_ms=11)
        self.assertEqual(list(a.output_token_ids), [42])
        b = self.request("b", output=1, arrival=0.02)
        scheduler.add_request(b)
        step = scheduler.schedule()
        self.assertEqual(set(step.num_scheduled_tokens), {"b"})
        self.assertIn("a", step.preempted_req_ids)
        self.assertEqual(a.num_preemptions, 1)
        self.settle(scheduler, step)
        resumed = scheduler.schedule()
        self.assertEqual(set(resumed.num_scheduled_tokens), {"a"})
        self.assertIn("a", resumed.scheduled_cached_reqs.resumed_req_ids)
        self.settle(scheduler, resumed)
        self.settle(scheduler, scheduler.schedule())
        self.assertEqual(list(a.output_token_ids), [42, 42, 42])
        self.assertNotIn("a", scheduler.policy_state.calls)
        self.assertAlmostEqual(scheduler.policy_state.session_service["a"], 13)

    def test_fcfs_keeps_original_running_request_when_new_call_arrives(self):
        scheduler, _ = self.make_scheduler("fcfs")
        a = self.request("a")
        scheduler.add_request(a)
        self.settle(scheduler, scheduler.schedule(), elapsed_ms=11)
        scheduler.add_request(self.request("b", output=1))
        step = scheduler.schedule()
        self.assertEqual(set(step.num_scheduled_tokens), {"a"})
        self.assertEqual(a.num_preemptions, 0)
        self.settle(scheduler, step)

    def test_aggregate_recovers_and_counts_generated_history_after_real_preemption(self):
        with patch.dict(os.environ, {"AGENTIC_TELEMETRY": "aggregate"}):
            scheduler, events = self.make_scheduler(prefix=False)
        a = self.request("a", output=8)
        scheduler.add_request(a)
        self.settle(scheduler, scheduler.schedule(), elapsed_ms=11)
        self.settle(scheduler, scheduler.schedule())
        scheduler.add_request(self.request("b", output=1))
        self.settle(scheduler, scheduler.schedule())
        self.assertEqual(a.num_preemptions, 1)
        self.settle(scheduler, scheduler.schedule())
        self.assertEqual(scheduler.telemetry.totals["recomputed_prompt_tokens"], 10)
        self.assertEqual(scheduler.telemetry.totals["recomputed_history_tokens"], 1)
        self.assertNotIn('"event": "step"', events.read_text())

    def loaded_kv_holder(self, num_blocks):
        from vllm.v1.request import RequestStatus

        scheduler, _ = self.make_scheduler("mlfq", max_seqs=1, budget=8,
                                            num_blocks=num_blocks, prefix=False)
        loaded = self.request("loaded", prompt=80, output=2)
        scheduler.add_request(loaded)
        scheduler.waiting.remove_request(loaded)
        scheduler.kv_cache_manager.allocate_slots(loaded, 72)
        loaded.num_computed_tokens = 72
        loaded.status = RequestStatus.WAITING_FOR_REMOTE_KVS
        loaded.priority = 99
        scheduler.skipped_waiting.add_request(loaded)
        scheduler.finished_recving_kv_req_ids.add("loaded")
        scheduler._inflight_prefills.add(loaded)
        fresh = self.request("fresh", prompt=64)
        scheduler.add_request(fresh)
        scheduler.policy_state.calls["fresh"].level = 0
        connector = Mock()
        connector.supports_divergent_local_hybrid_hits = False
        connector.get_num_new_matched_tokens.return_value = (0, False)
        connector.build_connector_meta.return_value = None
        connector.take_events.return_value = []
        return scheduler, connector

    def test_completed_kv_load_runs_when_higher_priority_fresh_admission_cannot_fit(self):
        """A queued KV holder must drain even if a fresh queue head cannot fit."""
        scheduler, connector = self.loaded_kv_holder(8)
        with patch.object(scheduler, "connector", connector):
            first = scheduler.schedule()
            self.assertFalse(first.num_scheduled_tokens)
            self.settle(scheduler, first)
            step = scheduler.schedule()
        self.assertEqual(step.num_scheduled_tokens, {"loaded": 8})
        self.assertNotIn("loaded", scheduler.finished_recving_kv_req_ids)
        self.settle(scheduler, step)

    def test_kv_drain_preserves_priority_when_fresh_admission_fits(self):
        scheduler, connector = self.loaded_kv_holder(16)
        with patch.object(scheduler, "connector", connector):
            step = scheduler.schedule()
        self.assertEqual(step.num_scheduled_tokens, {"fresh": 8})
        self.assertIn("loaded", scheduler.finished_recving_kv_req_ids)
        self.settle(scheduler, step)

    def test_pending_work_without_model_progress_fails_with_queue_diagnostics(self):
        scheduler, events = self.make_scheduler("mlfq", num_blocks=2, prefix=False)
        scheduler.add_request(self.request("too-large", prompt=80))
        self.settle(scheduler, scheduler.schedule())
        self.now = 181
        with self.assertRaisesRegex(RuntimeError, "No model work"):
            scheduler.schedule()
        snapshots = [json.loads(s) for s in events.read_text().splitlines()
                     if json.loads(s)["event"] == "idle"]
        self.assertEqual(snapshots[-1]["queues"]["waiting"][0]["request_id"], "too-large")

    def test_policy_victim_cannot_resume_in_its_preemption_step_when_lookup_blocks(self):
        scheduler, _ = self.make_scheduler()
        a = self.request("a")
        scheduler.add_request(a)
        self.settle(scheduler, scheduler.schedule(), elapsed_ms=11)
        scheduler.add_request(self.request("b", output=1))
        connector = Mock()
        connector.supports_divergent_local_hybrid_hits = False
        connector.get_num_new_matched_tokens.side_effect = (
            lambda request, local: (None, False) if request.request_id == "b"
            else (0, False)
        )
        connector.build_connector_meta.return_value = None
        with patch.object(scheduler, "connector", connector):
            step = scheduler.schedule()
        self.assertIn("a", step.preempted_req_ids)
        self.assertNotIn("a", step.num_scheduled_tokens)
        self.assertIn(a, list(scheduler.waiting))
        self.settle(scheduler, step)
        # Once the lookup unblocks, the waiting request runs, then a resumes.
        self.settle(scheduler, scheduler.schedule())
        resumed = scheduler.schedule()
        self.assertIn("a", resumed.num_scheduled_tokens)
        self.settle(scheduler, resumed)

    def test_recompute_must_advance_before_another_policy_eviction(self):
        scheduler, _ = self.make_scheduler(budget=8, prefix=False)
        a = self.request("a", prompt=20)
        scheduler.add_request(a)
        self.settle(scheduler, scheduler.schedule(), elapsed_ms=11)
        scheduler.add_request(self.request("b", prompt=1, output=1))
        self.settle(scheduler, scheduler.schedule())
        self.settle(scheduler, scheduler.schedule(), elapsed_ms=11)
        self.assertEqual(a.num_computed_tokens, 8)
        scheduler.add_request(self.request("c", prompt=1, output=1))
        recovering = scheduler.schedule()
        self.assertIn("a", recovering.num_scheduled_tokens)
        self.assertNotIn("a", recovering.preempted_req_ids)
        self.settle(scheduler, recovering, elapsed_ms=11)
        advanced = scheduler.schedule()
        self.assertIn("a", advanced.preempted_req_ids)
        self.assertIn("c", advanced.num_scheduled_tokens)
        self.settle(scheduler, advanced)

    def test_long_prefills_finish_under_contention_even_without_prefix_reuse(self):
        for name in ("mlfq", "plas"):
            with self.subTest(policy=name):
                scheduler, _ = self.make_scheduler(
                    name, max_seqs=4, budget=32, num_blocks=32, prefix=False
                )
                for i in range(20):
                    scheduler.add_request(self.request(
                        str(i), prompt=80, output=3, arrival=i * .02
                    ))
                for _ in range(400):
                    self.settle(scheduler, scheduler.schedule(), elapsed_ms=50)
                    if not scheduler.policy_state.calls:
                        break
                self.assertFalse(scheduler.policy_state.calls,
                                 "Policy preemption must not livelock KV recomputation")

    def test_plas_history_survives_tool_wait_without_charging_wait_time(self):
        scheduler, _ = self.make_scheduler()
        scheduler.add_request(self.request("a0", sid="a", output=1))
        self.settle(scheduler, scheduler.schedule(), elapsed_ms=35)
        self.now += 1200
        scheduler.add_request(self.request("a1", sid="a", idx=1))
        scheduler.add_request(self.request("b", arrival=1200))
        step = scheduler.schedule()
        self.assertEqual(set(step.num_scheduled_tokens), {"b"})
        self.assertEqual(scheduler.policy_state.session_service["a"], 35)
        self.settle(scheduler, step)

    def test_plas_fixed_wait_threshold_cannot_evict_for_already_served_session(self):
        scheduler, _ = self.make_scheduler()
        scheduler.add_request(self.request("a0", sid="a", output=1))
        self.settle(scheduler, scheduler.schedule(), elapsed_ms=10000)
        a = self.request("a1", sid="a", idx=1, arrival=self.now)
        scheduler.add_request(a)
        b = self.request("b", output=3, arrival=self.now)
        scheduler.add_request(b)
        self.settle(scheduler, scheduler.schedule(), elapsed_ms=100)
        self.now += 1.1  # Past the 1s development threshold, not ratio-starved.
        step = scheduler.schedule()
        self.assertEqual(set(step.num_scheduled_tokens), {"b"})
        self.assertEqual(b.num_preemptions, 0)
        self.assertGreater(scheduler.policy_state.calls["a1"].level, 0)
        self.settle(scheduler, step)

    def test_chunked_prefill_charges_service_without_emitting_early_tokens(self):
        scheduler, _ = self.make_scheduler("mlfq", budget=8)
        req = self.request("a", prompt=20, output=1)
        scheduler.add_request(req)
        for expected in (8, 16, 20):
            step = scheduler.schedule()
            self.settle(scheduler, step)
            self.assertEqual(req.num_computed_tokens, expected)
            self.assertEqual(req.num_output_tokens, int(expected == 20))
        self.assertEqual(scheduler.policy_state.session_service["a"], 3)

    def test_abort_after_execution_still_charges_the_step_once(self):
        from vllm.v1.request import RequestStatus

        scheduler, _ = self.make_scheduler()
        scheduler.add_request(self.request("a"))
        step = scheduler.schedule()
        # Match EngineCore._process_aborts_queue before update_from_output.
        scheduler.finish_requests("a", RequestStatus.FINISHED_ABORTED)
        from vllm.v1.outputs import ModelRunnerOutput
        self.now += 0.007
        scheduler.update_from_output(step, ModelRunnerOutput(
            req_ids=["a"], req_id_to_index={"a": 0}, sampled_token_ids=[[42]]
        ))
        self.assertEqual(scheduler.policy_state.session_service["a"], 7)
        self.assertNotIn("a", scheduler.policy_state.active_sessions)

    def test_batched_calls_each_receive_active_time_not_batch_fraction(self):
        scheduler, _ = self.make_scheduler(max_seqs=2)
        scheduler.add_request(self.request("a", output=1))
        scheduler.add_request(self.request("b", output=1))
        step = scheduler.schedule()
        self.assertEqual(len(step.num_scheduled_tokens), 2)
        self.settle(scheduler, step, elapsed_ms=5)
        self.assertEqual(scheduler.policy_state.session_service, {"a": 5, "b": 5})

    def test_higher_priority_arrival_does_not_evict_when_entire_batch_fits(self):
        scheduler, _ = self.make_scheduler(max_seqs=2)
        a = self.request("a")
        scheduler.add_request(a)
        self.settle(scheduler, scheduler.schedule(), elapsed_ms=11)
        scheduler.add_request(self.request("b", output=1))
        step = scheduler.schedule()
        self.assertEqual(set(step.num_scheduled_tokens), {"a", "b"})
        self.assertEqual(a.num_preemptions, 0)
        self.settle(scheduler, step)

    def test_token_pressure_admits_high_priority_prefill_before_lower_running_call(self):
        scheduler, _ = self.make_scheduler(max_seqs=2, budget=8)
        a = self.request("a", prompt=20)
        scheduler.add_request(a)
        self.settle(scheduler, scheduler.schedule(), elapsed_ms=11)
        scheduler.add_request(self.request("b", prompt=10, output=1))
        step = scheduler.schedule()
        self.assertEqual(step.num_scheduled_tokens, {"b": 8})
        self.assertIn("a", step.preempted_req_ids)
        self.settle(scheduler, step)

    def test_real_srpt_schedulers_make_distinct_request_and_session_decisions(self):
        from test_scheduling_policies import profile_data

        for name, winner in (("request_srpt", "a"), ("session_srpt", "b")):
            scheduler, _ = self.make_scheduler(name, profile=profile_data())
            scheduler.add_request(self.request("a"))
            scheduler.add_request(self.request("b"))
            step = scheduler.schedule()
            self.assertEqual(set(step.num_scheduled_tokens), {winner})
            self.settle(scheduler, step)

    def test_request_srpt_preempts_for_new_shorter_call(self):
        from test_scheduling_policies import profile_data

        scheduler, _ = self.make_scheduler("request_srpt", profile=profile_data())
        b = self.request("b")
        scheduler.add_request(b)
        self.settle(scheduler, scheduler.schedule())
        scheduler.add_request(self.request("a", arrival=0.1))
        step = scheduler.schedule()
        self.assertEqual(set(step.num_scheduled_tokens), {"a"})
        self.assertIn("b", step.preempted_req_ids)
        self.settle(scheduler, step)

    def test_v2_runner_resumption_reissues_full_request_data(self):
        scheduler, _ = self.make_scheduler()
        scheduler.use_v2_model_runner = True
        scheduler.add_request(self.request("a"))
        self.settle(scheduler, scheduler.schedule(), elapsed_ms=11)
        scheduler.add_request(self.request("b", output=1))
        step = scheduler.schedule()
        self.assertIn("a", step.preempted_req_ids)
        self.settle(scheduler, step)
        resumed = scheduler.schedule()
        self.assertEqual([r.req_id for r in resumed.scheduled_new_reqs], ["a"])
        self.assertEqual(resumed.scheduled_new_reqs[0].prefill_token_ids[-1], 42)
        self.settle(scheduler, resumed)

    def test_metadata_survives_real_openai_sampling_parameter_conversion(self):
        from vllm.entrypoints.openai.completion.protocol import CompletionRequest
        from agentic_serving.replay import completion_payload, metadata

        meta = metadata("run", "digest", "s", 0, False)
        body = completion_payload("model", [11, 12], 3, meta, 0)
        request = CompletionRequest(**body)
        params = request.to_sampling_params(max_tokens=3)
        self.assertEqual(params.extra_args, meta)

    def test_profile_builder_consumes_actual_fcfs_events(self):
        from agentic_serving.profiles import build_profiles

        scheduler, events = self.make_scheduler("fcfs")
        req = self.request("a", output=3)
        req.sampling_params.extra_args["as_isolated"] = 1
        scheduler.add_request(req)
        for _ in range(3):
            self.settle(scheduler, scheduler.schedule(), elapsed_ms=2)
        manifest = self.root / "manifest.json"
        manifest.write_text(json.dumps({"output": {"sha256": "digest"},
                                       "sessions": [{"session_id": "a", "depth": 1}]}))
        profile = build_profiles(events, manifest, "run")
        self.assertEqual(len(profile["rounds"]), 1)
        self.assertEqual(len(profile["rounds"][0]["segments"]), 3)
        self.assertEqual(sum(s["elapsed_ms"] for s in
                             profile["rounds"][0]["segments"]), 6)


if __name__ == "__main__":
    unittest.main()
