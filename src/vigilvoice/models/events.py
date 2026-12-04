"""Strict Pydantic v2 data contracts for call contexts, ground truth, and turn events."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, field_validator


class SpeakerRole(StrEnum):
    """Participant role emitting a conversational turn."""

    AGENT = "AGENT"
    CUSTOMER = "CUSTOMER"
    SYSTEM = "SYSTEM"


class CallDomain(StrEnum):
    """Regulated BFSI operational domain for the voice session."""

    DEBT_COLLECTION = "DEBT_COLLECTION"
    WEALTH_ADVISORY = "WEALTH_ADVISORY"
    LOAN_ORIGINATION = "LOAN_ORIGINATION"
    SUPPORT = "SUPPORT"


def _ensure_utc_datetime(value: datetime) -> datetime:
    """Require timezone-aware datetime and normalize it to UTC."""
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Datetime fields must be timezone-aware (UTC).")
    return value.astimezone(UTC)


class ContractTruth(BaseModel):
    """Immutable ground-truth financial facts tied to a call for numeric grounding checks."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    account_id: str = Field(..., min_length=1)
    principal_amount_inr: float = Field(..., ge=0.0, allow_inf_nan=False)
    interest_rate_apr: float = Field(..., ge=0.0, le=100.0, allow_inf_nan=False)
    emi_amount_inr: float = Field(..., ge=0.0, allow_inf_nan=False)
    overdue_days: int = Field(..., ge=0)
    max_permitted_discount_pct: float = Field(..., ge=0.0, le=100.0, allow_inf_nan=False)
    allowed_settlement_floor_inr: float = Field(..., ge=0.0, allow_inf_nan=False)
    guaranteed_return_allowed: bool = Field(default=False)


class AudioTelemetry(BaseModel):
    """Acoustic and conversational telemetry captured alongside each ASR turn."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    asr_confidence: float = Field(..., ge=0.0, le=1.0, allow_inf_nan=False)
    agent_talk_ratio: float = Field(..., ge=0.0, le=1.0, allow_inf_nan=False)
    interruption_count: int = Field(..., ge=0)
    turn_latency_ms: float = Field(..., ge=0.0, allow_inf_nan=False)
    sentiment_score: float = Field(..., ge=-1.0, le=1.0, allow_inf_nan=False)


class CallContext(BaseModel):
    """Immutable call-level metadata, regulatory context, and contractual ground truth."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    call_id: str = Field(..., min_length=1)
    tenant_id: str = Field(..., min_length=1)
    domain: CallDomain
    started_at_utc: datetime
    customer_timezone: str = Field(default="Asia/Kolkata", min_length=1)
    dnd_registered: bool
    contract: ContractTruth

    @field_validator("started_at_utc")
    @classmethod
    def _validate_started_at_utc(cls, value: datetime) -> datetime:
        return _ensure_utc_datetime(value)

    @field_validator("customer_timezone")
    @classmethod
    def _validate_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, KeyError, ValueError) as exc:
            raise ValueError(f"Invalid IANA timezone: {value!r}") from exc
        return value


class TurnEvent(BaseModel):
    """Immutable per-turn event emitted by the voice orchestration pipeline."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    event_id: str = Field(..., min_length=1)
    call_id: str = Field(..., min_length=1)
    turn_index: int = Field(..., ge=0)
    timestamp_utc: datetime
    speaker: SpeakerRole
    transcript: str
    telemetry: AudioTelemetry
    is_final: bool = Field(default=True)

    @field_validator("timestamp_utc")
    @classmethod
    def _validate_timestamp_utc(cls, value: datetime) -> datetime:
        return _ensure_utc_datetime(value)
