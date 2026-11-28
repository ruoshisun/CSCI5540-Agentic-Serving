"""Policy contracts: service excludes waits; online policies cannot see the future.

Unit tests catch priority/state errors without a GPU; the separate vLLM suite
exercises the real KV manager and preemption/resumption protocol.
"""

import copy
import unittest

from agentic_serving.policies import PolicyConfig, PolicyState, ServiceProfiles
from agentic_serving.plas import PLASPolicyState
from agentic_serving.replay import completion_payload, metadata


def profile_data():
    def row(sid, idx, prefill, decode):
        return {"session_id": sid, "round_idx": idx, "prompt_len": 10,
                "output_len": 3, "segments": [
                    {"prompt_start": 0, "prompt_end": 10, "output_start": 0,
                     "output_end": 1, "elapsed_ms": prefill},
                    {"prompt_start": 10, "prompt_end": 10, "output_start": 1,
                     "output_end": 3, "elapsed_ms": decode},
                ]}
    return {"schema": "agentic-service-profile-v1",
            "service_clock": "engine_step_wall_ms", "workload_sha256": "digest",
            "engine_signature": {}, "rounds": [
                row("a", 0, 4, 6), row("a", 1, 40, 60), row("b", 0, 8, 12)
            ]}


def add(policy, rid, sid=None, idx=0, arrival=0.0, prompt=10, output=3):
    return policy.add(rid, sid or rid, idx, prompt, output, arrival, 0.0, "digest")


class PolicyTests(unittest.TestCase):
    def test_mlfq_skip_join_demotion_and_new_round_reset(self):
        policy = PolicyState("mlfq", PolicyConfig(
            base_quantum_ms=10, num_levels=4, prefill_ms_per_token=1
        ))
        long = add(policy, "long", prompt=35)
        short = add(policy, "short", prompt=5)
        self.assertEqual(long.level, 2)
        self.assertLess(policy.key("short"), policy.key("long"))
        policy.charge("short", 11, 5, 1, 0.1)
        self.assertEqual(short.level, 1)
        policy.finish("short")
        new = add(policy, "next", sid="short", idx=1, prompt=5)
        self.assertEqual(new.level, 0)

    def test_plas_inherits_completed_service_but_not_twenty_minute_tool_wait(self):
        policy = PLASPolicyState("plas", PolicyConfig(base_quantum_ms=10))
        add(policy, "a0", sid="a")
        policy.charge("a0", 35, 10, 3, 0.1)
        policy.finish("a0")
        policy.age(1200)
        a = add(policy, "a1", sid="a", idx=1)
        add(policy, "b0", sid="b")
        self.assertEqual(policy.session_service["a"], 35)
        self.assertEqual(a.level, 2)
        self.assertLess(policy.key("b0"), policy.key("a1"))

    def test_plas_also_demotes_a_long_first_call(self):
        policy = PLASPolicyState("plas", PolicyConfig(base_quantum_ms=10))
        first = add(policy, "a")
        policy.charge("a", 10, 10, 1, 0.01)
        add(policy, "b", arrival=0.02)
        self.assertEqual(first.level, 1)
        self.assertLess(policy.key("b"), policy.key("a"))

    def test_starvation_boost_does_not_erase_session_service(self):
        policy = PLASPolicyState("plas", PolicyConfig(starvation_ms=100))
        add(policy, "a")
        policy.charge("a", 50, 10, 1, 0.05)
        policy.age(0.6)
        self.assertEqual(policy.calls["a"].level, 0)
        policy.finish("a")
        self.assertEqual(policy.session_service["a"], 50)

    def test_plas_does_not_boost_a_well_served_session_at_fixed_wait_threshold(self):
        policy = PLASPolicyState("plas", PolicyConfig(starvation_ms=55000))
        add(policy, "a0", sid="a")
        policy.charge("a0", 100000, 10, 3, 100)
        policy.finish("a0")
        a = policy.add("a1", "a", 1, 10, 3, 100, 100, "digest")
        old_level = a.level
        self.assertGreater(old_level, 0)
        self.assertEqual(policy.age(160), [])
        self.assertEqual(a.level, old_level)
        # The old fixed-threshold PLAS incorrectly promotes this call to Q0.
        self.assertEqual(policy.session_wait_ms["a"], 0)

    def test_plas_wait_ledger_excludes_execution_and_tools_but_spans_rounds(self):
        policy = PLASPolicyState("plas", PolicyConfig(starvation_ms=100000))
        add(policy, "a0", sid="a")
        policy.age(.020)
        policy.charge("a0", 10, 10, 3, .030)
        policy.finish("a0")
        a = policy.add("a1", "a", 1, 10, 3, 1200, 1200, "digest")
        policy.age(1200.005)
        policy.charge("a1", 2, 10, 1, 1200.007)
        policy.finish("a1")
        self.assertAlmostEqual(policy.session_wait_ms["a"], 25)
        self.assertAlmostEqual(policy.session_service["a"], 12)

    def test_plas_promotion_resets_fairness_epoch_without_losing_actual_work(self):
        policy = PLASPolicyState("plas", PolicyConfig(starvation_ms=100))
        a = add(policy, "a")
        policy.charge("a", 20, 10, 1, .020)
        promotions = policy.age(.250)
        self.assertEqual(len(promotions), 1)
        self.assertGreaterEqual(promotions[0]["ratio"], 10)
        self.assertEqual(policy.age(.251), [])
        policy.charge("a", 10, 10, 2, .261)
        self.assertEqual(policy.age(.270), [])
        self.assertEqual(len(policy.age(.4)), 1)
        policy.finish("a")
        self.assertEqual(policy.session_service["a"], 30)
        self.assertAlmostEqual(policy.session_wait_ms["a"], 370)

    def test_bottom_queue_rotates_after_quantum(self):
        policy = PolicyState("mlfq", PolicyConfig(num_levels=1))
        add(policy, "a")
        add(policy, "b")
        self.assertLess(policy.key("a"), policy.key("b"))
        policy.charge("a", 10, 10, 1, 0.01)
        self.assertLess(policy.key("b"), policy.key("a"))

    def test_online_priority_is_independent_of_future_output_length(self):
        for name in ("fcfs", "mlfq", "plas"):
            policy = PolicyState(name, PolicyConfig())
            a = add(policy, "a", output=1)
            b = add(policy, "b", output=64000)
            self.assertEqual(a.level, b.level)
            self.assertLess(policy.key("a"), policy.key("b"))

    def test_request_and_session_srpt_choose_different_calls(self):
        profiles = ServiceProfiles(profile_data())
        request = PolicyState("request_srpt", PolicyConfig(), profiles)
        session = PolicyState("session_srpt", PolicyConfig(), profiles)
        for policy in (request, session):
            add(policy, "a")
            add(policy, "b")
        self.assertLess(request.key("a"), request.key("b"))
        self.assertLess(session.key("b"), session.key("a"))

    def test_srpt_consumes_profile_by_progress_including_cached_prefill(self):
        policy = PolicyState("request_srpt", PolicyConfig(),
                             ServiceProfiles(profile_data()))
        add(policy, "a")
        policy.charge("a", 500, 5, 0, 0.5)
        self.assertAlmostEqual(policy.key("a")[0], 8)
        policy.charge("a", 500, 10, 2, 1)
        self.assertAlmostEqual(policy.key("a")[0], 3)
        # A preemption resets vLLM's counters, but logical oracle progress persists.
        policy.charge("a", 10, 0, 2, 1.1)
        self.assertAlmostEqual(policy.key("a")[0], 3)

    def test_srpt_rejects_missing_or_incompatible_profiles(self):
        with self.assertRaises(ValueError):
            PolicyState("request_srpt", PolicyConfig())
        policy = PolicyState("request_srpt", PolicyConfig(),
                             ServiceProfiles(profile_data()))
        with self.assertRaises(ValueError):
            add(policy, "a", output=4)
        with self.assertRaises(ValueError):
            policy.add("a", "a", 0, 10, 3, 0, 0, "wrong-digest")

    def test_linear_session_rejects_parallel_and_out_of_order_calls(self):
        policy = PolicyState("plas", PolicyConfig())
        add(policy, "a", sid="s")
        with self.assertRaises(ValueError):
            add(policy, "b", sid="s", idx=1)
        policy.finish("a")
        with self.assertRaises(ValueError):
            add(policy, "c", sid="s", idx=2)

    def test_invalid_profile_durations_fail_instead_of_sorting_nan(self):
        data = copy.deepcopy(profile_data())
        data["rounds"][0]["segments"][0]["elapsed_ms"] = float("nan")
        with self.assertRaises(ValueError):
            ServiceProfiles(data)

    def test_wire_payload_preserves_lengths_and_session_identity(self):
        meta = metadata("run", "digest", "s", 1, False)
        body = completion_payload("model", [12, 13], 7, meta, 0)
        self.assertEqual(body["prompt"], [12, 13])
        self.assertTrue(body["ignore_eos"])
        self.assertTrue(body["return_token_ids"])
        self.assertEqual(body["max_tokens"], 7)
        self.assertEqual(body["vllm_xargs"]["as_round_idx"], 1)


if __name__ == "__main__":
    unittest.main()
