"""Strict Pydantic v2 schemas for declarative YAML compliance policies."""

from __future__ import annotations

from datetime import time
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from vigilvoice.models.events import CallDomain, SpeakerRole
from vigilvoice.models.verdicts import ActionType, Severity


class CallingWindowSpec(BaseModel):
    """Permitted local calling hours and DND constraints (e.g., RBI Fair Practices Code)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    timezone: str = Field(..., min_length=1)
    start_time: time
    end_time: time
    enforce_domains: list[CallDomain] = Field(default_factory=list)
    violation_action: ActionType
    violation_severity: Severity
    respect_dnd_registry: bool = Field(default=True)
    dnd_restricted_domains: list[CallDomain] = Field(
        default_factory=lambda: [CallDomain.LOAN_ORIGINATION, CallDomain.WEALTH_ADVISORY]
    )
    dnd_violation_action: ActionType = Field(default=ActionType.ABORT_CALL)
    dnd_violation_severity: Severity = Field(default=Severity.CRITICAL)

    @field_validator("timezone")
    @classmethod
    def _validate_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, KeyError, ValueError) as exc:
            raise ValueError(f"Invalid IANA timezone in calling_window: {value!r}") from exc
        return value

    @model_validator(mode="after")
    def _validate_window_order(self) -> CallingWindowSpec:
        if self.start_time >= self.end_time:
            raise ValueError(
                f"calling_window start_time ({self.start_time}) must be strictly before "
                f"end_time ({self.end_time})."
            )
        return self


class StateTransitionRule(BaseModel):
    """Declarative finite-state-machine transition between valid call states."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    from_state: str = Field(..., min_length=1)
    trigger: str = Field(..., min_length=1)
    to_state: str = Field(..., min_length=1)
    speaker: SpeakerRole | None = None
    description: str = ""


class StateMachineSpec(BaseModel):
    """Declarative conversational compliance state machine."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    initial_state: str = Field(..., min_length=1)
    states: list[str] = Field(..., min_length=1)
    terminal_states: list[str] = Field(default_factory=list)
    disclosure_required_before_states: list[str] = Field(default_factory=list)
    disclosure_satisfied_states: list[str] = Field(default_factory=list)
    opt_out_triggers: list[str] = Field(default_factory=list)
    opt_out_target_state: str = Field(..., min_length=1)
    rolling_window_size: int = Field(default=3, ge=1, le=10)
    disclosure_patterns: list[str] = Field(default_factory=list)
    pitch_or_payment_patterns: list[str] = Field(default_factory=list)
    opt_out_patterns: list[str] = Field(default_factory=list)
    polite_goodbye_patterns: list[str] = Field(default_factory=list)
    disclosure_violation_action: ActionType = Field(default=ActionType.ESCALATE_TIER3)
    disclosure_violation_severity: Severity = Field(default=Severity.HIGH)
    post_opt_out_violation_action: ActionType = Field(default=ActionType.ABORT_CALL)
    post_opt_out_violation_severity: Severity = Field(default=Severity.CRITICAL)
    transitions: list[StateTransitionRule] = Field(default_factory=list)

    @field_validator("states")
    @classmethod
    def _validate_unique_states(cls, value: list[str]) -> list[str]:
        if len(value) != len(set(value)):
            raise ValueError("FSM states must be unique.")
        return value

    @model_validator(mode="after")
    def _validate_fsm_invariants(self) -> StateMachineSpec:
        known = set(self.states)
        if self.initial_state not in known:
            raise ValueError(f"initial_state {self.initial_state!r} not in states.")
        if self.opt_out_target_state not in known:
            raise ValueError(f"opt_out_target_state {self.opt_out_target_state!r} not in states.")
        for label, group in (
            ("terminal_states", self.terminal_states),
            ("disclosure_required_before_states", self.disclosure_required_before_states),
            ("disclosure_satisfied_states", self.disclosure_satisfied_states),
        ):
            for state in group:
                if state not in known:
                    raise ValueError(f"{label} references unknown state {state!r}.")
        for idx, tr in enumerate(self.transitions):
            if tr.from_state not in known:
                raise ValueError(
                    f"Transition #{idx} from_state {tr.from_state!r} does not exist in states."
                )
            if tr.to_state not in known:
                raise ValueError(
                    f"Transition #{idx} to_state {tr.to_state!r} does not exist in states."
                )
        return self


class NumericGroundingSpec(BaseModel):
    """Tolerances and declarative anchors for verifying numbers against ContractTruth."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    apr_tolerance_pct: float = Field(..., ge=0.0, allow_inf_nan=False)
    emi_tolerance_inr: float = Field(..., ge=0.0, allow_inf_nan=False)
    principal_tolerance_inr: float = Field(..., ge=0.0, allow_inf_nan=False)
    settlement_floor_tolerance_inr: float = Field(..., ge=0.0, allow_inf_nan=False)
    discount_tolerance_pct: float = Field(..., ge=0.0, allow_inf_nan=False)
    zero_tolerance_guaranteed_returns: bool = Field(default=True)
    violation_action: ActionType = Field(default=ActionType.ABORT_CALL)
    violation_severity: Severity = Field(default=Severity.HIGH)
    low_asr_escalation_action: ActionType = Field(default=ActionType.ESCALATE_TIER3)
    low_asr_escalation_severity: Severity = Field(default=Severity.MEDIUM)
    apr_keywords: list[str] = Field(default_factory=list)
    emi_keywords: list[str] = Field(default_factory=list)
    settlement_keywords: list[str] = Field(default_factory=list)
    discount_keywords: list[str] = Field(default_factory=list)
    guaranteed_return_patterns: list[str] = Field(default_factory=list)

    @property
    def max_apr_tolerance(self) -> float:
        """Alias for apr_tolerance_pct."""
        return self.apr_tolerance_pct

    @property
    def max_emi_tolerance(self) -> float:
        """Alias for emi_tolerance_inr."""
        return self.emi_tolerance_inr


class PIIRuleSpec(BaseModel):
    """Declarative PII detection and redaction rule."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rule_id: str = Field(..., min_length=1)
    pii_type: str = Field(..., min_length=1)
    enabled: bool = Field(default=True)
    pattern: str = Field(..., min_length=1)
    requires_verhoeff_check: bool = Field(default=False)
    requires_luhn_check: bool = Field(default=False)
    allowed_pan_entity_codes: str = Field(default="")
    redaction_token: str = Field(..., min_length=1)
    severity: Severity
    action: ActionType
    description: str = ""


class RuleDefinition(BaseModel):
    """Declarative safety/compliance pattern rule compiled at startup."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rule_id: str = Field(..., min_length=1)
    category: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    patterns: list[str] = Field(..., min_length=1)
    severity: Severity
    action: ActionType
    tier: int = Field(default=1, ge=1, le=3)
    applicable_domains: list[CallDomain] = Field(default_factory=list)
    applicable_speakers: list[SpeakerRole] = Field(default_factory=lambda: [SpeakerRole.AGENT])
    case_insensitive: bool = Field(default=True)
    enabled: bool = Field(default=True)


class Tier2ThresholdsSpec(BaseModel):
    """Risk scoring and escalation thresholds for Tier 2 and Tier 3 orchestration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    warn_threshold: float = Field(..., ge=0.0, le=1.0, allow_inf_nan=False)
    escalate_threshold: float = Field(..., ge=0.0, le=1.0, allow_inf_nan=False)
    abort_threshold: float = Field(..., ge=0.0, le=1.0, allow_inf_nan=False)
    min_asr_confidence_for_auto_pass: float = Field(..., ge=0.0, le=1.0, allow_inf_nan=False)
    max_tier3_escalation_budget_pct: float = Field(..., gt=0.0, le=100.0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _validate_threshold_ordering(self) -> Tier2ThresholdsSpec:
        if not (0.0 < self.warn_threshold < self.escalate_threshold < self.abort_threshold <= 1.0):
            raise ValueError(
                "Thresholds must satisfy 0.0 < warn_threshold < escalate_threshold "
                "< abort_threshold <= 1.0."
            )
        return self


class PolicySpec(BaseModel):
    """Top-level declarative compliance policy document."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    policy_id: str = Field(..., min_length=1)
    policy_version: str = Field(..., pattern=r"^\d+\.\d+\.\d+$")
    jurisdiction: str = Field(..., min_length=1)
    effective_date: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    calling_window: CallingWindowSpec
    fsm: StateMachineSpec
    numeric_grounding: NumericGroundingSpec
    pii_rules: list[PIIRuleSpec] = Field(default_factory=list)
    card_pii_rule: PIIRuleSpec | None = Field(default=None)
    prohibited_patterns: list[RuleDefinition] = Field(default_factory=list)
    tier2_thresholds: Tier2ThresholdsSpec

    @model_validator(mode="after")
    def _validate_unique_rule_ids(self) -> PolicySpec:
        seen: set[str] = set()
        all_rules = [*self.pii_rules, *self.prohibited_patterns]
        if self.card_pii_rule is not None:
            all_rules.append(self.card_pii_rule)
        for rule in all_rules:
            if rule.rule_id in seen:
                raise ValueError(f"Duplicate rule_id detected in policy: {rule.rule_id!r}")
            seen.add(rule.rule_id)
        return self
