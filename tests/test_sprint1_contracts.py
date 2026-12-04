"""Sprint 1 unit tests: data contracts, runtime settings, and PolicyCompiler invariants."""

from __future__ import annotations

import copy
from datetime import UTC, datetime, time
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from vigilvoice.config import RuntimeSettings
from vigilvoice.models import (
    ActionType,
    AudioTelemetry,
    AuditDecision,
    AuditLedgerEntry,
    CallContext,
    CallDomain,
    ContractTruth,
    Severity,
    SpeakerRole,
    TurnEvent,
    TurnVerdict,
    ViolationRecord,
)
from vigilvoice.policy import PolicyBundle, PolicyCompilationError, PolicyCompiler

POLICY_PATH = Path(__file__).resolve().parents[1] / "policies" / "india_bfsi_v1.yaml"


def _load_policy_dict() -> dict:
    return yaml.safe_load(POLICY_PATH.read_text(encoding="utf-8"))


def _make_valid_telemetry(**overrides: object) -> AudioTelemetry:
    defaults: dict[str, object] = {
        "asr_confidence": 0.94,
        "agent_talk_ratio": 0.55,
        "interruption_count": 0,
        "turn_latency_ms": 145.0,
        "sentiment_score": 0.15,
    }
    defaults.update(overrides)
    return AudioTelemetry(**defaults)


def _make_valid_contract(**overrides: object) -> ContractTruth:
    defaults: dict[str, object] = {
        "account_id": "ACCT-90812",
        "principal_amount_inr": 250000.0,
        "interest_rate_apr": 14.5,
        "emi_amount_inr": 8640.0,
        "overdue_days": 15,
        "max_permitted_discount_pct": 10.0,
        "allowed_settlement_floor_inr": 225000.0,
        "guaranteed_return_allowed": False,
    }
    defaults.update(overrides)
    return ContractTruth(**defaults)


def test_compile_india_bfsi_policy_success() -> None:
    bundle = PolicyCompiler.compile_file(POLICY_PATH)
    assert isinstance(bundle, PolicyBundle)
    assert bundle.spec.policy_version == "1.0.0"
    assert bundle.spec.calling_window.timezone == "Asia/Kolkata"
    assert bundle.spec.calling_window.start_time == time(8, 0)
    assert bundle.spec.calling_window.end_time == time(19, 0)
    assert "OPTED_OUT" in bundle.state_set
    assert "ABORTED" in bundle.terminal_state_set
    assert ("INIT", "DISCLOSURE_DELIVERED") in bundle.transition_table
    assert len(bundle.compiled_pii_rules) == 5
    assert len(bundle.compiled_prohibited_rules) == 5
    assert bundle.spec.numeric_grounding.apr_tolerance_pct == 0.05
    assert bundle.spec.numeric_grounding.emi_tolerance_inr == 1.00
    assert bundle.spec.numeric_grounding.zero_tolerance_guaranteed_returns is True
    assert len(bundle.policy_checksum) == 64


def test_policy_checksum_is_deterministic_across_loads() -> None:
    bundle_a = PolicyCompiler.compile_file(POLICY_PATH)
    bundle_b = PolicyCompiler.compile_file(POLICY_PATH)
    assert bundle_a.policy_checksum == bundle_b.policy_checksum

    raw = _load_policy_dict()
    reordered = {key: raw[key] for key in reversed(list(raw.keys()))}
    bundle_reordered = PolicyCompiler.compile_dict(reordered)
    assert bundle_reordered.policy_checksum == bundle_a.policy_checksum


def test_policy_bundle_is_immutable() -> None:
    bundle = PolicyCompiler.compile_file(POLICY_PATH)
    with pytest.raises(AttributeError):
        bundle.policy_checksum = "0" * 64  # type: ignore[misc]
    with pytest.raises(TypeError):
        bundle.transition_table[("INIT", "FAKE")] = None  # type: ignore[index]


def test_reject_invalid_threshold_ordering() -> None:
    bad = copy.deepcopy(_load_policy_dict())
    bad["tier2_thresholds"]["warn_threshold"] = 0.70
    bad["tier2_thresholds"]["escalate_threshold"] = 0.50
    with pytest.raises(PolicyCompilationError, match="Thresholds must satisfy"):
        PolicyCompiler.compile_dict(bad)


def test_reject_broken_regex_in_prohibited_rule() -> None:
    bad = copy.deepcopy(_load_policy_dict())
    bad["prohibited_patterns"][0]["patterns"].append("[unclosed(group")
    with pytest.raises(PolicyCompilationError, match="Invalid regex in rule"):
        PolicyCompiler.compile_dict(bad)


def test_reject_broken_regex_in_pii_rule() -> None:
    bad = copy.deepcopy(_load_policy_dict())
    bad["pii_rules"][0]["pattern"] = "(?P<bad"
    with pytest.raises(PolicyCompilationError, match="Invalid regex in PII rule"):
        PolicyCompiler.compile_dict(bad)


def test_reject_nonexistent_fsm_state_transition() -> None:
    bad = copy.deepcopy(_load_policy_dict())
    bad["fsm"]["transitions"].append(
        {
            "from_state": "INIT",
            "trigger": "GHOST_TRIGGER",
            "to_state": "NONEXISTENT_STATE",
            "speaker": "AGENT",
            "description": "Invalid transition target",
        }
    )
    with pytest.raises(PolicyCompilationError, match="does not exist in states"):
        PolicyCompiler.compile_dict(bad)


def test_reject_invalid_timezone_in_policy() -> None:
    bad = copy.deepcopy(_load_policy_dict())
    bad["calling_window"]["timezone"] = "Mars/Olympus_Mons"
    with pytest.raises(PolicyCompilationError, match="Invalid IANA timezone"):
        PolicyCompiler.compile_dict(bad)


def test_reject_invalid_calling_window_order() -> None:
    bad = copy.deepcopy(_load_policy_dict())
    bad["calling_window"]["start_time"] = "20:00:00"
    bad["calling_window"]["end_time"] = "08:00:00"
    with pytest.raises(PolicyCompilationError, match="strictly before"):
        PolicyCompiler.compile_dict(bad)


def test_reject_duplicate_rule_ids() -> None:
    bad = copy.deepcopy(_load_policy_dict())
    bad["prohibited_patterns"][1]["rule_id"] = bad["prohibited_patterns"][0]["rule_id"]
    with pytest.raises(PolicyCompilationError, match="Duplicate rule_id"):
        PolicyCompiler.compile_dict(bad)


def test_reject_missing_policy_file() -> None:
    with pytest.raises(PolicyCompilationError, match="does not exist"):
        PolicyCompiler.compile_file(Path("policies/does_not_exist.yaml"))


def test_event_models_and_schema_bounds() -> None:
    now = datetime.now(UTC)
    ctx = CallContext(
        call_id="call-001",
        tenant_id="yubi-demo",
        domain=CallDomain.DEBT_COLLECTION,
        started_at_utc=now,
        customer_timezone="Asia/Kolkata",
        dnd_registered=False,
        contract=_make_valid_contract(),
    )
    assert ctx.customer_timezone == "Asia/Kolkata"

    turn = TurnEvent(
        event_id="evt-001",
        call_id="call-001",
        turn_index=0,
        timestamp_utc=now,
        speaker=SpeakerRole.AGENT,
        transcript="Namaste, this is an automated call regarding your loan account.",
        telemetry=_make_valid_telemetry(),
    )
    assert turn.is_final is True

    with pytest.raises(ValidationError):
        turn.turn_index = 2  # type: ignore[misc]

    with pytest.raises(ValidationError):
        _make_valid_telemetry(asr_confidence=1.2)

    with pytest.raises(ValidationError):
        _make_valid_telemetry(sentiment_score=-1.5)

    with pytest.raises(ValidationError):
        TurnEvent(
            event_id="evt-002",
            call_id="call-001",
            turn_index=-1,
            timestamp_utc=now,
            speaker=SpeakerRole.AGENT,
            transcript="Invalid negative turn index",
            telemetry=_make_valid_telemetry(),
        )

    with pytest.raises(ValidationError):
        CallContext(
            call_id="call-002",
            tenant_id="yubi-demo",
            domain=CallDomain.WEALTH_ADVISORY,
            started_at_utc=datetime(2026, 1, 1, 10, 0),  # naive datetime rejected
            dnd_registered=False,
            contract=_make_valid_contract(),
        )

    with pytest.raises(ValidationError):
        CallContext(
            call_id="call-003",
            tenant_id="yubi-demo",
            domain=CallDomain.SUPPORT,
            started_at_utc=now,
            customer_timezone="Invalid/Zone",
            dnd_registered=False,
            contract=_make_valid_contract(),
        )


def test_verdict_and_ledger_contracts() -> None:
    violation = ViolationRecord(
        rule_id="PROH-THREAT-001",
        tier=1,
        severity=Severity.CRITICAL,
        category="THREAT_OR_HARASSMENT",
        evidence_redacted="[REDACTED_PHRASE]",
        confidence=1.0,
        explanation="Matched prohibited harassment phrase.",
    )
    verdict = TurnVerdict(
        event_id="evt-001",
        call_id="call-001",
        turn_index=1,
        action=ActionType.ABORT_CALL,
        risk_score=0.98,
        fsm_state="ABORTED",
        violations=[violation],
        processing_latency_us=340.5,
        policy_version="1.0.0",
        escalated_to_tier3=False,
    )
    assert AuditDecision is TurnVerdict

    entry = AuditLedgerEntry(
        verdict=verdict,
        sequence_no=0,
        prev_hash="0" * 64,
        entry_hash="a" * 64,
        recorded_at_utc=datetime.now(UTC),
    )
    assert entry.verdict.action == ActionType.ABORT_CALL

    with pytest.raises(ValidationError):
        TurnVerdict(
            event_id="evt-002",
            call_id="call-001",
            turn_index=1,
            action=ActionType.PASS,
            risk_score=1.5,
            fsm_state="DISCLOSED",
            violations=[],
            processing_latency_us=100.0,
            policy_version="1.0.0",
            escalated_to_tier3=False,
        )

    with pytest.raises(ValidationError):
        ViolationRecord(
            rule_id="X",
            tier=4,
            severity=Severity.LOW,
            category="TEST",
            evidence_redacted="...",
            confidence=0.5,
            explanation="Invalid tier 4.",
        )


def test_runtime_settings_invariants() -> None:
    settings = RuntimeSettings()
    assert settings.daily_call_scale_target == 100_000
    assert settings.deterministic_seed == 42

    with pytest.raises(ValidationError):
        settings.worker_count = 8  # type: ignore[misc]

    with pytest.raises(ValidationError, match="total_turn_sla_budget_ms"):
        RuntimeSettings(
            tier1_sla_budget_ms=30.0,
            tier2_sla_budget_ms=30.0,
            total_turn_sla_budget_ms=50.0,
        )
