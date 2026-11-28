"""Program-aware anti-starvation for PLAS (Agentix, Algorithm 1).

Keep the shared FCFS/MLFQ implementation unchanged. Execution time and queue
waiting time have separate, persistent ledgers; external/tool waits never enter
either ledger. A promotion resets only the current call's fairness counters.
"""

from agentic_serving.policies import PolicyState


class PLASPolicyState(PolicyState):
    # Explicit experimental choice, not a value claimed by the Agentix paper.
    STARVATION_RATIO = 10.0

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.session_wait_ms = {}
        self._accounted_at = {}
        self._wait_ms = {}
        self._epoch_wait_ms = {}
        self._epoch_service_ms = {}

    def add(self, *args, **kwargs):
        state = super().add(*args, **kwargs)
        rid = state.request_id
        self._accounted_at[rid] = state.waiting_since
        self._wait_ms[rid] = self._epoch_wait_ms[rid] = 0.0
        self._epoch_service_ms[rid] = 0.0
        return state

    def account_wait(self, request_id, now):
        elapsed = max(0.0, now - self._accounted_at[request_id]) * 1000
        self._wait_ms[request_id] += elapsed
        self._epoch_wait_ms[request_id] += elapsed
        self._accounted_at[request_id] = max(now, self._accounted_at[request_id])

    def age(self, now):
        promotions = []
        for rid, state in self.calls.items():
            self.account_wait(rid, now)
            wait = self.session_wait_ms.get(state.session_id, 0.0) + self._epoch_wait_ms[rid]
            service = self.session_service.get(state.session_id, 0.0) + self._epoch_service_ms[rid]
            # Retain the measured minimum no-execution interval as a guard:
            # ratio debt must not re-promote a running call after every token.
            # A quantum floor makes the first call well-defined at zero service.
            denominator = max(service, self.config.base_quantum_ms)
            if (state.level > 0
                    and (now - state.waiting_since) * 1000 >= self.config.starvation_ms
                    and wait / denominator >= self.STARVATION_RATIO):
                promotions.append({"request_id": rid, "session_id": state.session_id,
                                   "from_level": state.level, "wait_ms": wait,
                                   "service_ms": service, "ratio": wait / denominator})
                state.level = 0
                state.level_service_ms = 0.0
                state.ticket = self.ticket()
                state.waiting_since = now
                self._epoch_wait_ms[rid] = self._epoch_service_ms[rid] = 0.0
        return promotions

    def charge(self, request_id, elapsed_ms, prompt_done, output_done, now):
        # age() last accounted through scheduling start. Charge any subsequent
        # queue/host gap, then skip the measured execution window itself.
        self.account_wait(request_id, now - elapsed_ms / 1000)
        super().charge(request_id, elapsed_ms, prompt_done, output_done, now)
        self._epoch_service_ms[request_id] += elapsed_ms
        self._accounted_at[request_id] = now

    def finish(self, request_id):
        state = self.calls[request_id]
        sid = state.session_id
        self.session_wait_ms[sid] = self.session_wait_ms.get(sid, 0.0) + self._wait_ms[request_id]
        state = super().finish(request_id)
        for ledger in (self._accounted_at, self._wait_ms, self._epoch_wait_ms,
                       self._epoch_service_ms):
            ledger.pop(request_id)
        return state
