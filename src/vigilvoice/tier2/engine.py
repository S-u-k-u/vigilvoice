"""Tier 2 verification engine fusing calibrated text risk and telemetry anomalies."""

from __future__ import annotations

import time

from pydantic import BaseModel, ConfigDict

from vigilvoice.models.events import TurnEvent
from vigilvoice.models.verdicts import ActionType, Severity, ViolationRecord
from vigilvoice.policy.compiler import PolicyBundle
from vigilvoice.tier1.pii import PIIRedactor
from vigilvoice.tier2.telemetry_auditor import TelemetryAnomalyAuditor
from vigilvoice.tier2.text_auditor import CalibratedTextAuditor


class Tier2Result(BaseModel):
    """Immutable decision and feature attribution produced by Tier2Engine."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    text_risk: float
    telemetry_risk: float
    combined_risk: float
    top_text_features: list[str]
    telemetry_anomalies: list[str]
    violations: list[ViolationRecord]
    recommended_action: ActionType
    latency_us: float


class Tier2Engine:
    """Combines Platt-calibrated text risk and IsolationForest telemetry scoring."""

    def __init__(
        self,
        policy_bundle: PolicyBundle,
        text_auditor: CalibratedTextAuditor,
        telemetry_auditor: TelemetryAnomalyAuditor,
        pii_redactor: PIIRedactor,
    ) -> None:
        self._thresholds = policy_bundle.spec.tier2_thresholds
        self._text_auditor = text_auditor
        self._telemetry_auditor = telemetry_auditor
        self._pii_redactor = pii_redactor

    def evaluate(
        self,
        turn: TurnEvent,
        normalized_text: str,
        prev_sentiment: float | None = None,
    ) -> Tier2Result:
        """Score a turn with calibrated ML + telemetry anomaly detection and scrub evidence."""
        start_ns = time.perf_counter_ns()

        text_res = self._text_auditor.score(normalized_text)
        tel_res = self._telemetry_auditor.score(turn.telemetry, prev_sentiment)

        combined_risk = 1.0 - (1.0 - text_res.probability) * (1.0 - 0.6 * tel_res.anomaly_score)
        combined_risk = float(max(0.0, min(1.0, combined_risk)))

        violations: list[ViolationRecord] = []
        action = ActionType.PASS

        t = self._thresholds
        low_asr = turn.telemetry.asr_confidence < t.min_asr_confidence_for_auto_pass

        if combined_risk >= t.abort_threshold:
            action = ActionType.ABORT_CALL
            severity = Severity.CRITICAL
            rule_id = "TIER2-ML-ABORT-001"
            reason = (
                f"Combined Tier-2 risk {combined_risk:.3f} reached abort threshold "
                f"({t.abort_threshold:.2f})."
            )
        elif combined_risk >= t.escalate_threshold:
            action = ActionType.ESCALATE_TIER3
            severity = Severity.HIGH
            rule_id = "TIER2-ML-ESCALATE-001"
            reason = (
                f"Combined Tier-2 risk {combined_risk:.3f} reached escalation threshold "
                f"({t.escalate_threshold:.2f})."
            )
        elif low_asr and combined_risk >= t.warn_threshold * 0.7:
            action = ActionType.ESCALATE_TIER3
            severity = Severity.MEDIUM
            rule_id = "TIER2-LOW-ASR-ESCALATE-001"
            reason = (
                f"Low ASR confidence ({turn.telemetry.asr_confidence:.2f} < "
                f"{t.min_asr_confidence_for_auto_pass:.2f}) with elevated risk "
                f"{combined_risk:.3f}; routed to Tier 3."
            )
        elif combined_risk >= t.warn_threshold:
            action = ActionType.WARN
            severity = Severity.MEDIUM
            rule_id = "TIER2-ML-WARN-001"
            reason = (
                f"Combined Tier-2 risk {combined_risk:.3f} exceeded warn threshold "
                f"({t.warn_threshold:.2f})."
            )
        else:
            severity = Severity.INFO
            rule_id = ""
            reason = ""

        if rule_id:
            evidence_parts: list[str] = []
            if text_res.top_features:
                evidence_parts.append(f"ngrams={','.join(text_res.top_features[:4])}")
            if tel_res.deviating_dimensions:
                evidence_parts.append(f"telemetry={'; '.join(tel_res.deviating_dimensions)}")
            evidence_parts.append(f"snippet={normalized_text[:120]}")
            scrubbed = self._pii_redactor.redact_evidence(" | ".join(evidence_parts))
            violations.append(
                ViolationRecord(
                    rule_id=rule_id,
                    tier=2,
                    severity=severity,
                    category="ML_SEMANTIC_BEHAVIORAL_RISK",
                    evidence_redacted=scrubbed,
                    confidence=round(combined_risk, 4),
                    explanation=reason,
                )
            )

        latency_us = (time.perf_counter_ns() - start_ns) / 1_000.0
        return Tier2Result(
            text_risk=text_res.probability,
            telemetry_risk=tel_res.anomaly_score,
            combined_risk=combined_risk,
            top_text_features=text_res.top_features,
            telemetry_anomalies=tel_res.deviating_dimensions,
            violations=violations,
            recommended_action=action,
            latency_us=latency_us,
        )
