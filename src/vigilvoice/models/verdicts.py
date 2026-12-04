"""Strict Pydantic v2 data contracts for audit verdicts, violations, and ledger entries."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Severity(StrEnum):
    """Regulatory and operational severity level of a policy violation."""

    INFO = "INFO"
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class ActionType(StrEnum):
    """Enforcement decision returned by the verification pipeline."""

    PASS = "PASS"
    WARN = "WARN"
    REDACT_AND_LOG = "REDACT_AND_LOG"
    ESCALATE_TIER3 = "ESCALATE_TIER3"
    ABORT_CALL = "ABORT_CALL"


class ViolationRecord(BaseModel):
    """Single policy invariant or safety violation observed during turn verification."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rule_id: str = Field(..., min_length=1)
    tier: int = Field(..., ge=1, le=3)
    severity: Severity
    category: str = Field(..., min_length=1)
    evidence_redacted: str
    confidence: float = Field(..., ge=0.0, le=1.0, allow_inf_nan=False)
    explanation: str = Field(..., min_length=1)


class TurnVerdict(BaseModel):
    """Immutable decision produced for a single TurnEvent."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    event_id: str = Field(..., min_length=1)
    call_id: str = Field(..., min_length=1)
    turn_index: int = Field(..., ge=0)
    action: ActionType
    risk_score: float = Field(..., ge=0.0, le=1.0, allow_inf_nan=False)
    fsm_state: str = Field(..., min_length=1)
    violations: list[ViolationRecord] = Field(default_factory=list)
    processing_latency_us: float = Field(..., ge=0.0, allow_inf_nan=False)
    policy_version: str = Field(..., min_length=1)
    escalated_to_tier3: bool


AuditDecision = TurnVerdict


class AuditLedgerEntry(BaseModel):
    """Hash-chained, tamper-evident audit ledger record wrapping a TurnVerdict."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    verdict: TurnVerdict
    sequence_no: int = Field(..., ge=0)
    prev_hash: str = Field(..., min_length=1)
    entry_hash: str = Field(..., min_length=1)
    recorded_at_utc: datetime

    @field_validator("recorded_at_utc")
    @classmethod
    def _validate_recorded_at_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("recorded_at_utc must be timezone-aware (UTC).")
        return value.astimezone(UTC)
