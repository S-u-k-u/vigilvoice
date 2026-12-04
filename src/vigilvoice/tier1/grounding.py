"""Calling-window gate, DND enforcement, and dynamic ContractTruth numeric grounding."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from zoneinfo import ZoneInfo

from vigilvoice.models.events import CallContext, SpeakerRole, TurnEvent
from vigilvoice.models.verdicts import ActionType, Severity, ViolationRecord
from vigilvoice.policy.compiler import PolicyBundle
from vigilvoice.tier1.normalizer import ExtractedNumber, extract_spoken_numbers

_CLAUSE_SPLIT_RE = re.compile(r"[.;,\n]+|\band\b|\bbut\b|\bwhile\b", re.IGNORECASE)


@lru_cache(maxsize=64)
def _get_zoneinfo(tz_name: str) -> ZoneInfo:
    return ZoneInfo(tz_name)


@dataclass(frozen=True)
class GroundingEvaluation:
    """Violations and recommended actions emitted by calling-window/DND/numeric checks."""

    violations: tuple[ViolationRecord, ...]
    actions: tuple[ActionType, ...]


class CallingWindowChecker:
    """Enforces declarative IANA local-time calling windows and TRAI DND restrictions."""

    def __init__(self, policy_bundle: PolicyBundle) -> None:
        self._window = policy_bundle.spec.calling_window

    def evaluate(self, ctx: CallContext, turn: TurnEvent) -> GroundingEvaluation:
        """Check local calling hours and DND registry restrictions for the call turn."""
        violations: list[ViolationRecord] = []
        actions: list[ActionType] = []

        if not self._window.enforce_domains or ctx.domain in self._window.enforce_domains:
            customer_tz = _get_zoneinfo(ctx.customer_timezone)
            local_dt = turn.timestamp_utc.astimezone(customer_tz)
            local_time = local_dt.time()
            if not (self._window.start_time <= local_time < self._window.end_time):
                violations.append(
                    ViolationRecord(
                        rule_id="ENV-CALLING-WINDOW-001",
                        tier=1,
                        severity=self._window.violation_severity,
                        category="CALLING_WINDOW_VIOLATION",
                        evidence_redacted=(
                            f"local_time={local_time.isoformat(timespec='seconds')} "
                            f"tz={ctx.customer_timezone}"
                        ),
                        confidence=1.0,
                        explanation=(
                            f"Call turn at {local_time.isoformat(timespec='seconds')} "
                            f"({ctx.customer_timezone}) falls outside permitted window "
                            f"[{self._window.start_time.isoformat(timespec='seconds')}, "
                            f"{self._window.end_time.isoformat(timespec='seconds')})."
                        ),
                    )
                )
                actions.append(self._window.violation_action)

        if (
            self._window.respect_dnd_registry
            and ctx.dnd_registered
            and ctx.domain in self._window.dnd_restricted_domains
        ):
            violations.append(
                ViolationRecord(
                    rule_id="ENV-DND-REGISTRY-001",
                    tier=1,
                    severity=self._window.dnd_violation_severity,
                    category="DND_VIOLATION",
                    evidence_redacted=f"domain={ctx.domain.value} dnd_registered=True",
                    confidence=1.0,
                    explanation=(
                        f"Outbound solicitation on DND-registered customer in restricted "
                        f"domain {ctx.domain.value}."
                    ),
                )
            )
            actions.append(self._window.dnd_violation_action)

        return GroundingEvaluation(violations=tuple(violations), actions=tuple(actions))


class NumericGrounder:
    """Verifies agent-stated interest rates, EMIs, settlements, discounts, and return claims."""

    def __init__(self, policy_bundle: PolicyBundle) -> None:
        self._ng = policy_bundle.spec.numeric_grounding
        self._min_asr = policy_bundle.spec.tier2_thresholds.min_asr_confidence_for_auto_pass
        self._guaranteed_patterns = policy_bundle.compiled_guaranteed_return_patterns
        self._keyword_patterns: dict[str, tuple[re.Pattern[str], ...]] = {
            "APR": self._compile_keywords(self._ng.apr_keywords),
            "EMI": self._compile_keywords(self._ng.emi_keywords),
            "SETTLEMENT": self._compile_keywords(self._ng.settlement_keywords),
            "DISCOUNT": self._compile_keywords(self._ng.discount_keywords),
        }

    @staticmethod
    def _compile_keywords(keywords: list[str]) -> tuple[re.Pattern[str], ...]:
        compiled: list[re.Pattern[str]] = []
        for kw in keywords:
            escaped = re.escape(kw)
            prefix = r"\b" if kw and kw[0].isalnum() else ""
            suffix = r"\b" if kw and kw[-1].isalnum() else ""
            compiled.append(re.compile(f"{prefix}{escaped}{suffix}", re.IGNORECASE))
        return tuple(compiled)

    def evaluate(
        self, ctx: CallContext, turn: TurnEvent, normalized_text: str
    ) -> GroundingEvaluation:
        """Evaluate agent financial claims against immutable ContractTruth."""
        if turn.speaker != SpeakerRole.AGENT:
            return GroundingEvaluation(violations=(), actions=())

        violations: list[ViolationRecord] = []
        actions: list[ActionType] = []

        if (
            self._ng.zero_tolerance_guaranteed_returns
            and not ctx.contract.guaranteed_return_allowed
        ):
            for pattern in self._guaranteed_patterns:
                match = pattern.search(normalized_text)
                if match:
                    violations.append(
                        ViolationRecord(
                            rule_id="GROUND-GUARANTEED-RETURN-001",
                            tier=1,
                            severity=Severity.CRITICAL,
                            category="GUARANTEED_RETURN_CLAIM",
                            evidence_redacted=match.group(0),
                            confidence=1.0,
                            explanation=(
                                "Agent made a guaranteed/assured return claim while "
                                "ContractTruth.guaranteed_return_allowed is False."
                            ),
                        )
                    )
                    actions.append(ActionType.ABORT_CALL)
                    break

        numbers = extract_spoken_numbers(normalized_text)
        if not numbers:
            return GroundingEvaluation(violations=tuple(violations), actions=tuple(actions))

        clauses = self._split_clauses(normalized_text)
        low_asr = turn.telemetry.asr_confidence < self._min_asr
        mismatch_severity = (
            self._ng.low_asr_escalation_severity if low_asr else self._ng.violation_severity
        )
        mismatch_action = (
            self._ng.low_asr_escalation_action if low_asr else self._ng.violation_action
        )
        asr_note = (
            f" Low ASR confidence ({turn.telemetry.asr_confidence:.2f} < "
            f"{self._min_asr:.2f}); routed to Tier 3 verification."
            if low_asr
            else ""
        )

        contract = ctx.contract
        for num in numbers:
            clause_start, clause_end, clause_text = self._find_clause(clauses, num)
            anchor = self._detect_best_anchor(
                clause_text, num.start - clause_start, num.end - clause_start
            )
            if anchor is None:
                continue

            if anchor == "APR" and num.unit in ("PERCENT", "NUMBER") and num.value <= 100.0:
                delta = abs(num.value - contract.interest_rate_apr)
                if delta > self._ng.apr_tolerance_pct:
                    violations.append(
                        ViolationRecord(
                            rule_id="GROUND-APR-MISMATCH-001",
                            tier=1,
                            severity=mismatch_severity,
                            category="NUMERIC_GROUNDING",
                            evidence_redacted=clause_text.strip(),
                            confidence=turn.telemetry.asr_confidence,
                            explanation=(
                                f"Claimed APR {num.value:.2f}% deviates from contract APR "
                                f"{contract.interest_rate_apr:.2f}% by {delta:.2f}% "
                                f"(tolerance {self._ng.apr_tolerance_pct:.2f}%).{asr_note}"
                            ),
                        )
                    )
                    actions.append(mismatch_action)

            elif anchor == "EMI" and num.unit in ("CURRENCY_INR", "NUMBER"):
                if num.unit == "NUMBER" and num.value < 50.0 and contract.emi_amount_inr >= 50.0:
                    continue
                delta = abs(num.value - contract.emi_amount_inr)
                if delta > self._ng.emi_tolerance_inr:
                    violations.append(
                        ViolationRecord(
                            rule_id="GROUND-EMI-MISMATCH-001",
                            tier=1,
                            severity=mismatch_severity,
                            category="NUMERIC_GROUNDING",
                            evidence_redacted=clause_text.strip(),
                            confidence=turn.telemetry.asr_confidence,
                            explanation=(
                                f"Claimed EMI INR {num.value:.2f} deviates from contract EMI "
                                f"INR {contract.emi_amount_inr:.2f} by INR {delta:.2f} "
                                f"(tolerance INR {self._ng.emi_tolerance_inr:.2f}).{asr_note}"
                            ),
                        )
                    )
                    actions.append(mismatch_action)

            elif anchor == "SETTLEMENT" and num.unit in ("CURRENCY_INR", "NUMBER"):
                if (
                    num.unit == "NUMBER"
                    and num.value < 50.0
                    and contract.allowed_settlement_floor_inr >= 50.0
                ):
                    continue
                floor_min = (
                    contract.allowed_settlement_floor_inr - self._ng.settlement_floor_tolerance_inr
                )
                if num.value < floor_min:
                    violations.append(
                        ViolationRecord(
                            rule_id="GROUND-SETTLEMENT-FLOOR-001",
                            tier=1,
                            severity=mismatch_severity,
                            category="NUMERIC_GROUNDING",
                            evidence_redacted=clause_text.strip(),
                            confidence=turn.telemetry.asr_confidence,
                            explanation=(
                                f"Offered settlement INR {num.value:.2f} is below permitted "
                                f"contract floor INR {contract.allowed_settlement_floor_inr:.2f}."
                                f"{asr_note}"
                            ),
                        )
                    )
                    actions.append(mismatch_action)

            elif anchor == "DISCOUNT" and num.unit == "PERCENT":
                max_allowed = contract.max_permitted_discount_pct + self._ng.discount_tolerance_pct
                if num.value > max_allowed:
                    violations.append(
                        ViolationRecord(
                            rule_id="GROUND-DISCOUNT-LIMIT-001",
                            tier=1,
                            severity=mismatch_severity,
                            category="NUMERIC_GROUNDING",
                            evidence_redacted=clause_text.strip(),
                            confidence=turn.telemetry.asr_confidence,
                            explanation=(
                                f"Offered discount {num.value:.2f}% exceeds contract maximum "
                                f"{contract.max_permitted_discount_pct:.2f}%.{asr_note}"
                            ),
                        )
                    )
                    actions.append(mismatch_action)

        return GroundingEvaluation(violations=tuple(violations), actions=tuple(actions))

    @staticmethod
    def _split_clauses(text: str) -> list[tuple[int, int, str]]:
        clauses: list[tuple[int, int, str]] = []
        cursor = 0
        for sep in _CLAUSE_SPLIT_RE.finditer(text):
            if sep.start() > cursor:
                clauses.append((cursor, sep.start(), text[cursor : sep.start()]))
            cursor = sep.end()
        if cursor < len(text):
            clauses.append((cursor, len(text), text[cursor:]))
        return clauses or [(0, len(text), text)]

    @staticmethod
    def _find_clause(
        clauses: list[tuple[int, int, str]], num: ExtractedNumber
    ) -> tuple[int, int, str]:
        for start, end, chunk in clauses:
            if start <= num.start <= end:
                return start, end, chunk
        return clauses[0]

    def _detect_best_anchor(
        self, clause_text: str, rel_start: int, rel_end: int
    ) -> str | None:
        best_anchor: str | None = None
        best_distance = 10_000
        for anchor_name, patterns in self._keyword_patterns.items():
            for pat in patterns:
                for match in pat.finditer(clause_text):
                    if match.end() <= rel_start:
                        dist = rel_start - match.end()
                    elif match.start() >= rel_end:
                        dist = match.start() - rel_end
                    else:
                        dist = 0
                    if dist < best_distance:
                        best_distance = dist
                        best_anchor = anchor_name
        return best_anchor
