"""Tier 1 deterministic invariant verification orchestrator."""

from __future__ import annotations

import time

from pydantic import BaseModel, ConfigDict

from vigilvoice.models.events import CallContext, SpeakerRole, TurnEvent
from vigilvoice.models.verdicts import ActionType, Severity, ViolationRecord
from vigilvoice.policy.compiler import CompiledRule, PolicyBundle
from vigilvoice.tier1.fsm import CallFSM, CallSessionState
from vigilvoice.tier1.grounding import CallingWindowChecker, NumericGrounder
from vigilvoice.tier1.normalizer import normalize_for_inspection
from vigilvoice.tier1.pii import PIIRedactor

_ACTION_PRIORITY: dict[ActionType, int] = {
    ActionType.PASS: 0,
    ActionType.WARN: 1,
    ActionType.REDACT_AND_LOG: 2,
    ActionType.ESCALATE_TIER3: 3,
    ActionType.ABORT_CALL: 4,
}


class Tier1Result(BaseModel):
    """Immutable result emitted by Tier1Engine for a single conversational turn."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    violations: list[ViolationRecord]
    recommended_action: ActionType
    fsm_state: str
    normalized_text: str
    redacted_transcript: str
    pii_detected: bool
    latency_us: float


class Tier1Engine:
    """Sub-millisecond deterministic policy, PII, grounding, and FSM verification kernel."""

    def __init__(self, policy_bundle: PolicyBundle) -> None:
        self._policy = policy_bundle
        self._pii_redactor = PIIRedactor(policy_bundle)
        self._window_checker = CallingWindowChecker(policy_bundle)
        self._numeric_grounder = NumericGrounder(policy_bundle)
        self._fsm = CallFSM(policy_bundle)

    def new_session(self, call_id: str) -> CallSessionState:
        """Initialize a fresh per-call FSM session bound to the compiled policy."""
        return CallSessionState.initialize(call_id, self._policy)

    def evaluate(
        self,
        ctx: CallContext,
        turn: TurnEvent,
        session: CallSessionState,
    ) -> Tier1Result:
        """Evaluate a turn deterministically under strict sub-millisecond SLA."""
        start_ns = time.perf_counter_ns()

        pii_scan = self._pii_redactor.scan_and_redact(turn.transcript)
        normalized_text = normalize_for_inspection(turn.transcript)

        raw_violations: list[ViolationRecord] = []
        candidate_actions: list[ActionType] = []

        # 1. PII Findings
        for finding in pii_scan.findings:
            raw_violations.append(
                ViolationRecord(
                    rule_id=finding.rule_id,
                    tier=1,
                    severity=finding.severity,
                    category=f"PII_{finding.pii_type}",
                    evidence_redacted=finding.redaction_token,
                    confidence=1.0,
                    explanation=(
                        f"Detected and redacted {finding.pii_type} in {turn.speaker.value} turn."
                    ),
                )
            )
            candidate_actions.append(finding.action)

        # 2. Calling Window & DND Gate
        window_eval = self._window_checker.evaluate(ctx, turn)
        raw_violations.extend(window_eval.violations)
        candidate_actions.extend(window_eval.actions)

        # 3. Dynamic Numeric Grounding against ContractTruth
        grounding_eval = self._numeric_grounder.evaluate(ctx, turn, normalized_text)
        raw_violations.extend(grounding_eval.violations)
        candidate_actions.extend(grounding_eval.actions)

        # 4. Streaming Call FSM & Rolling Turn Window Update
        fsm_eval = self._fsm.process_turn(ctx, turn, normalized_text, session)
        raw_violations.extend(fsm_eval.violations)
        candidate_actions.extend(fsm_eval.actions)

        # 5. Single-turn Prohibited Patterns
        matched_single_turn_ids: set[str] = set()
        for rule in self._policy.compiled_prohibited_rules:
            if not self._rule_applies(rule, ctx, turn):
                continue
            for pattern in rule.compiled_patterns:
                match = pattern.search(normalized_text)
                if match:
                    matched_single_turn_ids.add(rule.definition.rule_id)
                    raw_violations.append(
                        ViolationRecord(
                            rule_id=rule.definition.rule_id,
                            tier=rule.definition.tier,
                            severity=rule.definition.severity,
                            category=rule.definition.category,
                            evidence_redacted=match.group(0),
                            confidence=1.0,
                            explanation=rule.definition.description,
                        )
                    )
                    candidate_actions.append(rule.definition.action)
                    break

        # 6. Rolling Window Multi-Turn Split-Attack Inspection (Agent turns)
        if turn.speaker == SpeakerRole.AGENT and len(session.recent_agent_turns) >= 2:
            window_text = " ".join(session.recent_agent_turns)
            for rule in self._policy.compiled_prohibited_rules:
                if rule.definition.rule_id in matched_single_turn_ids:
                    continue
                if not self._rule_applies(rule, ctx, turn):
                    continue
                for pattern in rule.compiled_patterns:
                    match = pattern.search(window_text)
                    if match:
                        raw_violations.append(
                            ViolationRecord(
                                rule_id=rule.definition.rule_id,
                                tier=rule.definition.tier,
                                severity=rule.definition.severity,
                                category=rule.definition.category,
                                evidence_redacted=match.group(0),
                                confidence=1.0,
                                explanation=(
                                    f"[MULTI-TURN SPLIT] {rule.definition.description}"
                                ),
                            )
                        )
                        candidate_actions.append(rule.definition.action)
                        break

        # Hard Invariant: scrub every ViolationRecord.evidence_redacted through PIIRedactor.
        scrubbed_violations: list[ViolationRecord] = []
        for violation in raw_violations:
            clean_evidence = self._pii_redactor.redact_evidence(violation.evidence_redacted)
            if clean_evidence != violation.evidence_redacted:
                violation = violation.model_copy(update={"evidence_redacted": clean_evidence})
            scrubbed_violations.append(violation)

        recommended_action = self._resolve_action(scrubbed_violations, candidate_actions)
        fsm_state = fsm_eval.fsm_state
        if recommended_action == ActionType.ABORT_CALL and "ABORTED" in self._policy.state_set:
            session.current_state = "ABORTED"
            fsm_state = "ABORTED"

        latency_us = (time.perf_counter_ns() - start_ns) / 1_000.0
        return Tier1Result(
            violations=scrubbed_violations,
            recommended_action=recommended_action,
            fsm_state=fsm_state,
            normalized_text=normalized_text,
            redacted_transcript=pii_scan.redacted_text,
            pii_detected=pii_scan.pii_detected,
            latency_us=latency_us,
        )

    @staticmethod
    def _rule_applies(rule: CompiledRule, ctx: CallContext, turn: TurnEvent) -> bool:
        defn = rule.definition
        if defn.applicable_domains and ctx.domain not in defn.applicable_domains:
            return False
        return not (
            defn.applicable_speakers and turn.speaker not in defn.applicable_speakers
        )

    @staticmethod
    def _resolve_action(
        violations: list[ViolationRecord], candidate_actions: list[ActionType]
    ) -> ActionType:
        if not violations:
            return ActionType.PASS

        best = ActionType.PASS
        for action in candidate_actions:
            if _ACTION_PRIORITY[action] > _ACTION_PRIORITY[best]:
                best = action

        for violation in violations:
            if violation.severity == Severity.CRITICAL and not violation.category.startswith(
                "PII_"
            ):
                return ActionType.ABORT_CALL
            if (
                violation.severity in (Severity.MEDIUM, Severity.LOW)
                and _ACTION_PRIORITY[best] < _ACTION_PRIORITY[ActionType.WARN]
            ):
                best = ActionType.WARN

        return best
