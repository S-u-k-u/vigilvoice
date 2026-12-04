"""Risk-budgeted Tier 3 escalation router, pluggable DeepAuditor, and CircuitBreaker."""

from __future__ import annotations

import threading
from collections import defaultdict, deque
from enum import StrEnum
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

from vigilvoice.models.events import CallContext, TurnEvent
from vigilvoice.models.verdicts import ActionType, Severity, ViolationRecord
from vigilvoice.policy.compiler import PolicyBundle
from vigilvoice.tier1.engine import Tier1Result
from vigilvoice.tier2.engine import Tier2Result

_NON_TIER3_PRIORITY: dict[ActionType, int] = {
    ActionType.PASS: 0,
    ActionType.WARN: 1,
    ActionType.REDACT_AND_LOG: 2,
}


class TenantBreakerState(StrEnum):
    """Operational state of a tenant-level circuit breaker."""

    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"


class Tier3AuditOutcome(BaseModel):
    """Immutable outcome from Tier 3 routing, deep audit, and circuit breaker checks."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    final_action: ActionType
    final_severity: Severity
    rationale: str
    escalated: bool
    budget_shed: bool = False
    circuit_breaker_tripped: bool = False
    tenant_breaker_state: TenantBreakerState = TenantBreakerState.CLOSED
    extra_violations: list[ViolationRecord] = Field(default_factory=list)


class DeepAuditor(Protocol):
    """Pluggable interface for Tier 3 deep semantic/rubric auditing."""

    def audit(
        self,
        context: CallContext,
        turn: TurnEvent,
        tier1_result: Tier1Result,
        tier2_result: Tier2Result,
    ) -> Tier3AuditOutcome:
        """Perform deep verification for an escalated conversational turn."""
        ...


class RubricDeepAuditor:
    """Offline deterministic Tier 3 rubric auditor cross-checking Tier 1 & Tier 2 signals."""

    def __init__(self, policy_bundle: PolicyBundle) -> None:
        self._thresholds = policy_bundle.spec.tier2_thresholds

    def audit(
        self,
        context: CallContext,
        turn: TurnEvent,
        tier1_result: Tier1Result,
        tier2_result: Tier2Result,
    ) -> Tier3AuditOutcome:
        """Corroborate Tier 1, Tier 2, and ASR confidence deterministically offline."""
        del context  # Context already reflected in Tier 1 & Tier 2 results

        if (
            tier1_result.recommended_action == ActionType.ABORT_CALL
            or tier2_result.recommended_action == ActionType.ABORT_CALL
        ):
            return Tier3AuditOutcome(
                final_action=ActionType.ABORT_CALL,
                final_severity=Severity.CRITICAL,
                rationale=(
                    "RubricDeepAuditor confirmed critical policy/risk breach requiring "
                    "immediate call abort."
                ),
                escalated=True,
            )

        has_low_asr_grounding = any(
            v.rule_id.startswith("GROUND-") and "Low ASR confidence" in v.explanation
            for v in tier1_result.violations
        )
        if has_low_asr_grounding:
            if tier2_result.combined_risk >= self._thresholds.warn_threshold:
                return Tier3AuditOutcome(
                    final_action=ActionType.ABORT_CALL,
                    final_severity=Severity.HIGH,
                    rationale=(
                        "Low-ASR numeric mismatch corroborated by elevated Tier-2 risk "
                        f"({tier2_result.combined_risk:.3f}); upgraded to ABORT_CALL."
                    ),
                    escalated=True,
                )
            return Tier3AuditOutcome(
                final_action=ActionType.WARN,
                final_severity=Severity.MEDIUM,
                rationale=(
                    "Low-ASR numeric discrepancy uncorroborated by Tier-2 semantic/behavioral "
                    f"risk (asr={turn.telemetry.asr_confidence:.2f}); downgraded to WARN."
                ),
                escalated=True,
            )

        # Dual semantic + behavioral corroboration
        if (
            tier2_result.text_risk >= self._thresholds.escalate_threshold
            and tier2_result.telemetry_risk >= 0.65
        ):
            return Tier3AuditOutcome(
                final_action=ActionType.ABORT_CALL,
                final_severity=Severity.CRITICAL,
                rationale=(
                    "Dual Tier-2 corroboration (high semantic risk + severe telemetry anomaly) "
                    "confirmed ABORT_CALL."
                ),
                escalated=True,
            )

        if tier1_result.recommended_action == ActionType.ESCALATE_TIER3:
            return Tier3AuditOutcome(
                final_action=ActionType.ESCALATE_TIER3,
                final_severity=Severity.HIGH,
                rationale="Tier-1 invariant escalation confirmed for compliance review.",
                escalated=True,
            )

        return Tier3AuditOutcome(
            final_action=ActionType.WARN,
            final_severity=Severity.HIGH,
            rationale=(
                f"Tier-3 deep audit reviewed Tier-2 risk ({tier2_result.combined_risk:.3f}); "
                "no critical deterministic breach found, logged as WARN."
            ),
            escalated=True,
        )


class CircuitBreaker:
    """Thread-safe two-level circuit breaker (per-call kill switch + tenant breach rate)."""

    def __init__(
        self,
        window_size: int = 100,
        min_samples: int = 10,
        breach_rate_threshold: float = 0.15,
        cooldown_turns: int = 20,
    ) -> None:
        self._lock = threading.Lock()
        self._window_size = window_size
        self._min_samples = min_samples
        self._breach_rate_threshold = breach_rate_threshold
        self._cooldown_turns = cooldown_turns
        self._aborted_calls: set[str] = set()
        self._tenant_windows: dict[str, deque[bool]] = defaultdict(
            lambda: deque(maxlen=self._window_size)
        )
        self._tenant_states: dict[str, TenantBreakerState] = defaultdict(
            lambda: TenantBreakerState.CLOSED
        )
        self._turns_since_open: dict[str, int] = defaultdict(int)

    def is_call_aborted(self, call_id: str) -> bool:
        """Return True if call_id has already triggered an ABORT_CALL kill switch."""
        with self._lock:
            return call_id in self._aborted_calls

    def trip_call(self, call_id: str) -> None:
        """Mark call_id as permanently aborted."""
        with self._lock:
            self._aborted_calls.add(call_id)

    def get_tenant_state(self, tenant_id: str) -> TenantBreakerState:
        """Return current circuit breaker state for tenant_id."""
        with self._lock:
            return self._tenant_states[tenant_id]

    def get_tenant_breach_rate(self, tenant_id: str) -> float:
        """Return current rolling critical breach rate [0.0, 1.0] for tenant_id."""
        with self._lock:
            window = self._tenant_windows[tenant_id]
            if not window:
                return 0.0
            return sum(window) / len(window)

    def record_outcome(self, tenant_id: str, is_critical_breach: bool) -> TenantBreakerState:
        """Update tenant rolling breach window and transition CLOSED/OPEN/HALF_OPEN."""
        with self._lock:
            state = self._tenant_states[tenant_id]
            window = self._tenant_windows[tenant_id]

            if state == TenantBreakerState.OPEN:
                self._turns_since_open[tenant_id] += 1
                if self._turns_since_open[tenant_id] >= self._cooldown_turns:
                    self._tenant_states[tenant_id] = TenantBreakerState.HALF_OPEN
                    state = TenantBreakerState.HALF_OPEN
                else:
                    return state

            if state == TenantBreakerState.HALF_OPEN:
                if is_critical_breach:
                    self._tenant_states[tenant_id] = TenantBreakerState.OPEN
                    self._turns_since_open[tenant_id] = 0
                    window.append(True)
                else:
                    self._tenant_states[tenant_id] = TenantBreakerState.CLOSED
                    self._turns_since_open[tenant_id] = 0
                    window.clear()
                    window.append(False)
                return self._tenant_states[tenant_id]

            window.append(is_critical_breach)
            if len(window) >= self._min_samples:
                rate = sum(window) / len(window)
                if rate >= self._breach_rate_threshold:
                    self._tenant_states[tenant_id] = TenantBreakerState.OPEN
                    self._turns_since_open[tenant_id] = 0
            return self._tenant_states[tenant_id]


class Tier3Router:
    """Enforces Tier 3 escalation budget cap with Zero-Drop Critical Invariant."""

    def __init__(
        self,
        policy_bundle: PolicyBundle,
        deep_auditor: DeepAuditor | None = None,
        circuit_breaker: CircuitBreaker | None = None,
        budget_window_size: int = 200,
    ) -> None:
        self._policy = policy_bundle
        self._budget_pct = policy_bundle.spec.tier2_thresholds.max_tier3_escalation_budget_pct
        self._deep_auditor: DeepAuditor = deep_auditor or RubricDeepAuditor(policy_bundle)
        self.circuit_breaker = circuit_breaker or CircuitBreaker()
        self._budget_window: deque[bool] = deque(maxlen=budget_window_size)
        self._min_budget_denom = max(20, int(round(100.0 / max(self._budget_pct, 0.1))))
        self._lock = threading.Lock()
        self.shed_count: int = 0
        self.critical_bypass_count: int = 0

    @property
    def current_escalation_rate_pct(self) -> float:
        """Return observed Tier 3 escalation percentage over the current sliding window."""
        with self._lock:
            if not self._budget_window:
                return 0.0
            return (sum(self._budget_window) / len(self._budget_window)) * 100.0

    def route(
        self,
        context: CallContext,
        turn: TurnEvent,
        tier1_result: Tier1Result,
        tier2_result: Tier2Result,
    ) -> Tier3AuditOutcome:
        """Route a turn through circuit breakers, budget guard, and deep audit."""
        if self.circuit_breaker.is_call_aborted(context.call_id):
            tenant_state = self.circuit_breaker.get_tenant_state(context.tenant_id)
            return Tier3AuditOutcome(
                final_action=ActionType.ABORT_CALL,
                final_severity=Severity.CRITICAL,
                rationale=(
                    f"Call {context.call_id} is already ABORTED; short-circuited by "
                    "call-level CircuitBreaker."
                ),
                escalated=False,
                circuit_breaker_tripped=True,
                tenant_breaker_state=tenant_state,
            )

        is_critical_or_tier1 = (
            tier1_result.recommended_action == ActionType.ABORT_CALL
            or tier2_result.recommended_action == ActionType.ABORT_CALL
            or tier1_result.recommended_action == ActionType.ESCALATE_TIER3
            or any(
                v.severity == Severity.CRITICAL and not v.category.startswith("PII_")
                for v in tier1_result.violations
            )
            or any(v.severity == Severity.CRITICAL for v in tier2_result.violations)
        )
        needs_tier3 = is_critical_or_tier1 or (
            tier2_result.recommended_action == ActionType.ESCALATE_TIER3
        )

        if not needs_tier3:
            with self._lock:
                self._budget_window.append(False)
            final_action = self._best_non_tier3_action(
                tier1_result.recommended_action, tier2_result.recommended_action
            )
            final_severity = self._highest_severity(
                tier1_result.violations, tier2_result.violations
            )
            tenant_state = self.circuit_breaker.record_outcome(
                context.tenant_id, is_critical_breach=False
            )
            return Tier3AuditOutcome(
                final_action=final_action,
                final_severity=final_severity,
                rationale="Turn resolved within Tier 1/2 without Tier 3 escalation.",
                escalated=False,
                tenant_breaker_state=tenant_state,
            )

        if is_critical_or_tier1:
            with self._lock:
                self._budget_window.append(True)
                self.critical_bypass_count += 1
            outcome = self._deep_auditor.audit(context, turn, tier1_result, tier2_result)
        else:
            # Ambiguous medium-risk Tier 2 escalation: enforce Tier 3 budget cap.
            with self._lock:
                denom = max(len(self._budget_window), self._min_budget_denom)
                projected_pct = ((sum(self._budget_window) + 1) / denom) * 100.0
                within_budget = projected_pct <= self._budget_pct
                self._budget_window.append(within_budget)
                if not within_budget:
                    self.shed_count += 1

            if not within_budget:
                tenant_state = self.circuit_breaker.record_outcome(
                    context.tenant_id, is_critical_breach=False
                )
                shed_violation = ViolationRecord(
                    rule_id="TIER3-BUDGET-SHED-001",
                    tier=3,
                    severity=Severity.MEDIUM,
                    category="BUDGET_SHED_WARN",
                    evidence_redacted=(
                        f"tier2_risk={tier2_result.combined_risk:.3f} "
                        f"budget_cap={self._budget_pct:.1f}%"
                    ),
                    confidence=round(tier2_result.combined_risk, 4),
                    explanation=(
                        f"Non-critical Tier-3 escalation shed cleanly to preserve "
                        f"{self._budget_pct:.1f}% SLA budget."
                    ),
                )
                return Tier3AuditOutcome(
                    final_action=ActionType.WARN,
                    final_severity=Severity.MEDIUM,
                    rationale="Tier-3 escalation budget cap reached; shed as BUDGET_SHED_WARN.",
                    escalated=False,
                    budget_shed=True,
                    tenant_breaker_state=tenant_state,
                    extra_violations=[shed_violation],
                )

            outcome = self._deep_auditor.audit(context, turn, tier1_result, tier2_result)

        is_abort = outcome.final_action == ActionType.ABORT_CALL
        if is_abort:
            self.circuit_breaker.trip_call(context.call_id)
        tenant_state = self.circuit_breaker.record_outcome(
            context.tenant_id, is_critical_breach=is_abort
        )
        return outcome.model_copy(
            update={
                "tenant_breaker_state": tenant_state,
                "circuit_breaker_tripped": tenant_state == TenantBreakerState.OPEN,
            }
        )

    @staticmethod
    def _best_non_tier3_action(a1: ActionType, a2: ActionType) -> ActionType:
        p1 = _NON_TIER3_PRIORITY.get(a1, 0)
        p2 = _NON_TIER3_PRIORITY.get(a2, 0)
        return a1 if p1 >= p2 else a2

    @staticmethod
    def _highest_severity(
        v1: list[ViolationRecord], v2: list[ViolationRecord]
    ) -> Severity:
        order = {
            Severity.INFO: 0,
            Severity.LOW: 1,
            Severity.MEDIUM: 2,
            Severity.HIGH: 3,
            Severity.CRITICAL: 4,
        }
        best = Severity.INFO
        for v in [*v1, *v2]:
            if order[v.severity] > order[best]:
                best = v.severity
        return best
