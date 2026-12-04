"""VigilVoiceEngine: Single-turn and deterministic crc32-sharded concurrent verification."""

from __future__ import annotations

import threading
import time
import zlib
from collections import Counter
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from vigilvoice.ledger.audit_ledger import AuditLedger, IntegrityReport
from vigilvoice.models.events import CallContext, TurnEvent
from vigilvoice.models.verdicts import ActionType, TurnVerdict, ViolationRecord
from vigilvoice.policy.compiler import PolicyBundle, PolicyCompiler
from vigilvoice.tier1.engine import Tier1Engine, Tier1Result
from vigilvoice.tier1.fsm import CallSessionState
from vigilvoice.tier1.normalizer import normalize_for_inspection
from vigilvoice.tier1.pii import PIIRedactor
from vigilvoice.tier2.engine import Tier2Engine, Tier2Result
from vigilvoice.tier2.telemetry_auditor import TelemetryAnomalyAuditor
from vigilvoice.tier2.text_auditor import CalibratedTextAuditor
from vigilvoice.tier3.router import CircuitBreaker, TenantBreakerState, Tier3Router

_ACTION_PRIORITY: dict[ActionType, int] = {
    ActionType.PASS: 0,
    ActionType.WARN: 1,
    ActionType.REDACT_AND_LOG: 2,
    ActionType.ESCALATE_TIER3: 3,
    ActionType.ABORT_CALL: 4,
}


@dataclass(frozen=True)
class _StageAItem:
    stream_pos: int
    ctx: CallContext
    turn: TurnEvent
    session: CallSessionState | None
    t1_res: Tier1Result | None
    t2_res: Tier2Result | None
    stage_latency_us: float


class PipelineSummary(BaseModel):
    """Aggregate execution, safety, breaker, ledger, and SLA summary for a stream run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    total_calls: int
    total_turns: int
    unique_turns_processed: int
    duplicate_events_skipped: int
    malformed_records_quarantined: int = 0
    action_counts: dict[str, int] = Field(default_factory=dict)
    tier1_trigger_count: int
    tier2_trigger_count: int
    tier3_escalation_count: int
    tier3_budget_shed_count: int
    tenant_breaker_states: dict[str, str] = Field(default_factory=dict)
    ledger_integrity: IntegrityReport
    p50_us: float
    p95_us: float
    p99_us: float
    wall_time_ms: float
    throughput_turns_per_sec: float
    policy_version: str
    policy_checksum: str


class VigilVoiceEngine:
    """Orchestrates Tier 1 -> Tier 2 -> Tier 3 -> AuditLedger under strict call-ID sharding."""

    def __init__(
        self,
        policy_bundle: PolicyBundle,
        tier1_engine: Tier1Engine,
        tier2_engine: Tier2Engine,
        tier3_router: Tier3Router,
        ledger: AuditLedger,
        num_workers: int = 4,
    ) -> None:
        if num_workers < 1:
            raise ValueError("num_workers must be >= 1.")
        self.policy_bundle = policy_bundle
        self.tier1 = tier1_engine
        self.tier2 = tier2_engine
        self.tier3 = tier3_router
        self.circuit_breaker: CircuitBreaker = tier3_router.circuit_breaker
        self.ledger = ledger
        self.num_workers = num_workers
        self._policy_tag = policy_bundle.policy_checksum[:12]

        self._shard_sessions: list[dict[str, CallSessionState]] = [
            {} for _ in range(num_workers)
        ]
        self._shard_locks: list[threading.Lock] = [threading.Lock() for _ in range(num_workers)]

    @classmethod
    def from_policy_path(
        cls,
        policy_path: Path | str,
        seed: int = 42,
        num_workers: int = 4,
        ledger_path: Path | str | None = None,
    ) -> VigilVoiceEngine:
        """Compile declarative policy and initialize offline Tier 1-3 engines and AuditLedger."""
        bundle = PolicyCompiler.compile_file(policy_path)
        t1 = Tier1Engine(bundle)
        text_auditor = CalibratedTextAuditor.train_default(seed=seed)
        tel_auditor = TelemetryAnomalyAuditor.train_default(n_samples=600, seed=seed)
        redactor = PIIRedactor(bundle)
        t2 = Tier2Engine(bundle, text_auditor, tel_auditor, redactor)
        breaker = CircuitBreaker()
        t3 = Tier3Router(bundle, circuit_breaker=breaker)
        ledger = AuditLedger(persistence_path=ledger_path)
        return cls(
            policy_bundle=bundle,
            tier1_engine=t1,
            tier2_engine=t2,
            tier3_router=t3,
            ledger=ledger,
            num_workers=num_workers,
        )

    def _shard_for(self, call_id: str) -> int:
        return zlib.crc32(call_id.encode("utf-8")) % self.num_workers

    def get_session_state(self, call_id: str) -> CallSessionState | None:
        """Return a snapshot reference of the CallSessionState for call_id, if present."""
        shard = self._shard_for(call_id)
        with self._shard_locks[shard]:
            return self._shard_sessions[shard].get(call_id)

    def process_turn(
        self,
        context: CallContext,
        turn: TurnEvent,
        *,
        _shard_sessions: dict[str, CallSessionState] | None = None,
    ) -> TurnVerdict:
        """Evaluate a single turn through idempotency, breaker, Tier 1-3, and AuditLedger."""
        start_ns = time.perf_counter_ns()

        existing = self.ledger.get_by_event_id(turn.event_id)
        if existing is not None:
            return existing.verdict

        if self.circuit_breaker.is_call_aborted(turn.call_id):
            latency_us = (time.perf_counter_ns() - start_ns) / 1_000.0
            verdict = TurnVerdict(
                event_id=turn.event_id,
                call_id=turn.call_id,
                turn_index=turn.turn_index,
                action=ActionType.ABORT_CALL,
                risk_score=1.0,
                fsm_state="ABORTED",
                violations=[],
                processing_latency_us=latency_us,
                policy_version=self._policy_tag,
                escalated_to_tier3=False,
            )
            return self.ledger.append(verdict).verdict

        if _shard_sessions is not None:
            session = self._get_or_create_session(_shard_sessions, turn.call_id)
            return self._evaluate_with_session(context, turn, session, start_ns)

        shard = self._shard_for(turn.call_id)
        with self._shard_locks[shard]:
            session = self._get_or_create_session(self._shard_sessions[shard], turn.call_id)
            return self._evaluate_with_session(context, turn, session, start_ns)

    def _get_or_create_session(
        self, sessions: dict[str, CallSessionState], call_id: str
    ) -> CallSessionState:
        session = sessions.get(call_id)
        if session is None:
            session = self.tier1.new_session(call_id)
            sessions[call_id] = session
        return session

    def _evaluate_with_session(
        self,
        context: CallContext,
        turn: TurnEvent,
        session: CallSessionState,
        start_ns: int,
    ) -> TurnVerdict:
        t1_res = self.tier1.evaluate(context, turn, session)
        if t1_res.recommended_action == ActionType.ABORT_CALL:
            t2_res: Tier2Result | None = None
        else:
            t2_input = (
                normalize_for_inspection(t1_res.redacted_transcript)
                if t1_res.pii_detected
                else t1_res.normalized_text
            )
            t2_res = self.tier2.evaluate(turn, t2_input, session.last_sentiment)
        session.last_sentiment = turn.telemetry.sentiment_score
        return self._commit_stage_b(context, turn, session, t1_res, t2_res, start_ns)

    def _commit_stage_b(
        self,
        context: CallContext,
        turn: TurnEvent,
        session: CallSessionState,
        t1_res: Tier1Result,
        t2_res: Tier2Result | None,
        start_ns: int,
        precomputed_us: float | None = None,
    ) -> TurnVerdict:
        if t1_res.recommended_action == ActionType.ABORT_CALL or t2_res is None:
            t2_stub = self._empty_tier2_stub()
            t3_outcome = self.tier3.route(context, turn, t1_res, t2_stub)
            if t3_outcome.final_action == ActionType.ABORT_CALL:
                self.circuit_breaker.trip_call(turn.call_id)
            latency_us = (
                precomputed_us + (time.perf_counter_ns() - start_ns) / 1_000.0
                if precomputed_us is not None
                else (time.perf_counter_ns() - start_ns) / 1_000.0
            )
            verdict = TurnVerdict(
                event_id=turn.event_id,
                call_id=turn.call_id,
                turn_index=turn.turn_index,
                action=t3_outcome.final_action,
                risk_score=1.0,
                fsm_state=t1_res.fsm_state,
                violations=list(t1_res.violations),
                processing_latency_us=latency_us,
                policy_version=self._policy_tag,
                escalated_to_tier3=t3_outcome.escalated,
            )
            return self.ledger.append(verdict).verdict

        merged_violations: list[ViolationRecord] = [*t1_res.violations, *t2_res.violations]
        highest_action = (
            t1_res.recommended_action
            if _ACTION_PRIORITY[t1_res.recommended_action]
            >= _ACTION_PRIORITY[t2_res.recommended_action]
            else t2_res.recommended_action
        )

        escalated_to_tier3 = False
        final_action = highest_action
        fsm_state = t1_res.fsm_state

        if highest_action in (ActionType.ESCALATE_TIER3, ActionType.ABORT_CALL):
            t3_outcome = self.tier3.route(context, turn, t1_res, t2_res)
            escalated_to_tier3 = t3_outcome.escalated
            final_action = t3_outcome.final_action
            if (
                t1_res.recommended_action == ActionType.REDACT_AND_LOG
                and _ACTION_PRIORITY[final_action] < _ACTION_PRIORITY[ActionType.REDACT_AND_LOG]
            ):
                final_action = ActionType.REDACT_AND_LOG
            merged_violations.extend(t3_outcome.extra_violations)
            if final_action == ActionType.ABORT_CALL:
                self.circuit_breaker.trip_call(turn.call_id)
                if "ABORTED" in self.policy_bundle.state_set:
                    session.current_state = "ABORTED"
                    fsm_state = "ABORTED"
        else:
            self.circuit_breaker.record_outcome(context.tenant_id, is_critical_breach=False)

        risk_score = self._compute_risk_score(final_action, t1_res, t2_res.combined_risk)
        latency_us = (
            precomputed_us + (time.perf_counter_ns() - start_ns) / 1_000.0
            if precomputed_us is not None
            else (time.perf_counter_ns() - start_ns) / 1_000.0
        )
        verdict = TurnVerdict(
            event_id=turn.event_id,
            call_id=turn.call_id,
            turn_index=turn.turn_index,
            action=final_action,
            risk_score=risk_score,
            fsm_state=fsm_state,
            violations=merged_violations,
            processing_latency_us=latency_us,
            policy_version=self._policy_tag,
            escalated_to_tier3=escalated_to_tier3,
        )
        return self.ledger.append(verdict).verdict

    def process_stream(
        self,
        records: Iterable[tuple[CallContext, TurnEvent]],
        *,
        num_workers: int | None = None,
        malformed_records_quarantined: int = 0,
    ) -> PipelineSummary:
        """Execute Stage A across crc32(call_id) shards and commit Stage B in stream order."""
        workers = num_workers if num_workers is not None else self.num_workers
        if workers < 1:
            raise ValueError("num_workers must be >= 1.")

        wall_start_ns = time.perf_counter_ns()
        shards: list[list[tuple[int, CallContext, TurnEvent]]] = [[] for _ in range(workers)]
        call_ids: set[str] = set()
        tenant_ids: set[str] = set()
        total_turns = 0

        for pos, (ctx, turn) in enumerate(records):
            shard_idx = zlib.crc32(ctx.call_id.encode("utf-8")) % workers
            shards[shard_idx].append((pos, ctx, turn))
            call_ids.add(ctx.call_id)
            tenant_ids.add(ctx.tenant_id)
            total_turns += 1

        while len(self._shard_sessions) < workers:
            self._shard_sessions.append({})
            self._shard_locks.append(threading.Lock())

        # Stage A: concurrent per-shard Tier 1 + Tier 2 with zero cross-shard lock contention.
        def _run_shard_stage_a(shard_id: int) -> list[_StageAItem]:
            local_sessions = self._shard_sessions[shard_id]
            seen_ids: set[str] = set()
            local_aborted: set[str] = set()
            out: list[_StageAItem] = []

            for pos, ctx, turn in shards[shard_id]:
                t0_ns = time.perf_counter_ns()
                if turn.event_id in seen_ids or self.ledger.get_by_event_id(turn.event_id):
                    out.append(_StageAItem(pos, ctx, turn, None, None, None, 0.0))
                    continue
                seen_ids.add(turn.event_id)

                if turn.call_id in local_aborted or self.circuit_breaker.is_call_aborted(
                    turn.call_id
                ):
                    dt_us = (time.perf_counter_ns() - t0_ns) / 1_000.0
                    out.append(_StageAItem(pos, ctx, turn, None, None, None, dt_us))
                    continue

                session = self._get_or_create_session(local_sessions, turn.call_id)
                t1_res = self.tier1.evaluate(ctx, turn, session)
                if t1_res.recommended_action == ActionType.ABORT_CALL:
                    local_aborted.add(turn.call_id)
                    t2_res = None
                else:
                    t2_input = (
                        normalize_for_inspection(t1_res.redacted_transcript)
                        if t1_res.pii_detected
                        else t1_res.normalized_text
                    )
                    t2_res = self.tier2.evaluate(turn, t2_input, session.last_sentiment)
                    if t2_res.recommended_action == ActionType.ABORT_CALL:
                        local_aborted.add(turn.call_id)
                session.last_sentiment = turn.telemetry.sentiment_score
                dt_us = (time.perf_counter_ns() - t0_ns) / 1_000.0
                out.append(_StageAItem(pos, ctx, turn, session, t1_res, t2_res, dt_us))
            return out

        if workers == 1:
            shard_outputs = [_run_shard_stage_a(0)]
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                shard_outputs = list(pool.map(_run_shard_stage_a, range(workers)))

        ordered_items: list[_StageAItem] = [
            item for chunk in shard_outputs for item in chunk
        ]
        ordered_items.sort(key=lambda item: item.stream_pos)

        # Stage B: deterministic stream-order Tier 3 routing, CircuitBreaker & AuditLedger commit.
        all_latencies: list[float] = []
        total_duplicates = 0
        total_t1 = 0
        total_t2 = 0
        total_t3 = 0
        action_counter: Counter[str] = Counter()

        for item in ordered_items:
            t_b_ns = time.perf_counter_ns()
            existing = self.ledger.get_by_event_id(item.turn.event_id)
            if existing is not None:
                total_duplicates += 1
                action_counter[existing.verdict.action.value] += 1
                continue

            if item.t1_res is None or item.session is None or self.circuit_breaker.is_call_aborted(
                item.turn.call_id
            ):
                if item.session is not None and "ABORTED" in self.policy_bundle.state_set:
                    item.session.current_state = "ABORTED"
                dt_us = item.stage_latency_us + (time.perf_counter_ns() - t_b_ns) / 1_000.0
                verdict = TurnVerdict(
                    event_id=item.turn.event_id,
                    call_id=item.turn.call_id,
                    turn_index=item.turn.turn_index,
                    action=ActionType.ABORT_CALL,
                    risk_score=1.0,
                    fsm_state="ABORTED",
                    violations=[],
                    processing_latency_us=dt_us,
                    policy_version=self._policy_tag,
                    escalated_to_tier3=False,
                )
                verdict = self.ledger.append(verdict).verdict
            else:
                verdict = self._commit_stage_b(
                    item.ctx,
                    item.turn,
                    item.session,
                    item.t1_res,
                    item.t2_res,
                    t_b_ns,
                    precomputed_us=item.stage_latency_us,
                )

            action_counter[verdict.action.value] += 1
            all_latencies.append(verdict.processing_latency_us)
            if any(v.tier == 1 for v in verdict.violations):
                total_t1 += 1
            if any(v.tier == 2 for v in verdict.violations):
                total_t2 += 1
            if verdict.escalated_to_tier3:
                total_t3 += 1

        wall_ms = (time.perf_counter_ns() - wall_start_ns) / 1_000_000.0
        wall_sec = max(wall_ms / 1_000.0, 1e-9)
        unique_processed = total_turns - total_duplicates

        if all_latencies:
            arr = np.asarray(all_latencies, dtype=np.float64)
            p50 = float(np.percentile(arr, 50))
            p95 = float(np.percentile(arr, 95))
            p99 = float(np.percentile(arr, 99))
        else:
            p50 = p95 = p99 = 0.0

        tenant_states: dict[str, str] = {
            tid: self.circuit_breaker.get_tenant_state(tid).value for tid in sorted(tenant_ids)
        }
        if not tenant_states:
            tenant_states = {"default": TenantBreakerState.CLOSED.value}

        integrity = self.ledger.verify_integrity()
        return PipelineSummary(
            total_calls=len(call_ids),
            total_turns=total_turns,
            unique_turns_processed=unique_processed,
            duplicate_events_skipped=total_duplicates,
            malformed_records_quarantined=malformed_records_quarantined,
            action_counts=dict(sorted(action_counter.items())),
            tier1_trigger_count=total_t1,
            tier2_trigger_count=total_t2,
            tier3_escalation_count=total_t3,
            tier3_budget_shed_count=self.tier3.shed_count,
            tenant_breaker_states=tenant_states,
            ledger_integrity=integrity,
            p50_us=round(p50, 2),
            p95_us=round(p95, 2),
            p99_us=round(p99, 2),
            wall_time_ms=round(wall_ms, 2),
            throughput_turns_per_sec=round(total_turns / wall_sec, 2),
            policy_version=self.policy_bundle.spec.policy_version,
            policy_checksum=self.policy_bundle.policy_checksum,
        )

    @staticmethod
    def _compute_risk_score(
        final_action: ActionType, t1_res: Tier1Result, combined_t2_risk: float
    ) -> float:
        if final_action == ActionType.ABORT_CALL:
            return max(0.95, combined_t2_risk)
        if final_action == ActionType.ESCALATE_TIER3:
            return max(0.70, combined_t2_risk)
        if t1_res.pii_detected and final_action == ActionType.REDACT_AND_LOG:
            return max(0.40, combined_t2_risk)
        return float(max(0.0, min(1.0, combined_t2_risk)))

    @staticmethod
    def _empty_tier2_stub() -> Tier2Result:
        return Tier2Result(
            text_risk=0.0,
            telemetry_risk=0.0,
            combined_risk=0.0,
            top_text_features=[],
            telemetry_anomalies=[],
            violations=[],
            recommended_action=ActionType.PASS,
            latency_us=0.0,
        )
