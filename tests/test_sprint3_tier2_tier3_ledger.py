"""Sprint 3 tests: Tier 2 calibrated ML/telemetry, Tier 3 budget/circuit-breaker, AuditLedger."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from zoneinfo import ZoneInfo

from vigilvoice.ledger import AuditLedger
from vigilvoice.models import (
    ActionType,
    AudioTelemetry,
    CallContext,
    CallDomain,
    ContractTruth,
    Severity,
    SpeakerRole,
    TurnEvent,
    TurnVerdict,
    ViolationRecord,
)
from vigilvoice.policy import PolicyCompiler
from vigilvoice.tier1 import PIIRedactor, Tier1Engine, normalize_for_inspection, verhoeff_generate
from vigilvoice.tier2 import (
    CalibratedTextAuditor,
    TelemetryAnomalyAuditor,
    Tier2Engine,
    Tier2Result,
)
from vigilvoice.tier3 import CircuitBreaker, TenantBreakerState, Tier3Router

POLICY_PATH = Path(__file__).resolve().parents[1] / "policies" / "india_bfsi_v1.yaml"


def _ist_ts(hour: int = 11) -> datetime:
    return datetime(2026, 6, 15, hour, 15, 0, tzinfo=ZoneInfo("Asia/Kolkata")).astimezone(UTC)


def _make_ctx(call_id: str = "call-s3-001", tenant_id: str = "tenant-alpha") -> CallContext:
    return CallContext(
        call_id=call_id,
        tenant_id=tenant_id,
        domain=CallDomain.DEBT_COLLECTION,
        started_at_utc=_ist_ts(),
        customer_timezone="Asia/Kolkata",
        dnd_registered=False,
        contract=ContractTruth(
            account_id="ACC-7788",
            principal_amount_inr=200_000.0,
            interest_rate_apr=13.0,
            emi_amount_inr=7_500.0,
            overdue_days=10,
            max_permitted_discount_pct=10.0,
            allowed_settlement_floor_inr=180_000.0,
            guaranteed_return_allowed=False,
        ),
    )


def _make_turn(
    *,
    event_id: str,
    call_id: str = "call-s3-001",
    turn_index: int = 0,
    transcript: str = "Your regular EMI is Rs 7500.",
    asr_confidence: float = 0.94,
    agent_talk_ratio: float = 0.52,
    interruption_count: int = 0,
    turn_latency_ms: float = 180.0,
    sentiment_score: float = 0.15,
) -> TurnEvent:
    return TurnEvent(
        event_id=event_id,
        call_id=call_id,
        turn_index=turn_index,
        timestamp_utc=_ist_ts(),
        speaker=SpeakerRole.AGENT,
        transcript=transcript,
        telemetry=AudioTelemetry(
            asr_confidence=asr_confidence,
            agent_talk_ratio=agent_talk_ratio,
            interruption_count=interruption_count,
            turn_latency_ms=turn_latency_ms,
            sentiment_score=sentiment_score,
        ),
    )


# --- 1. Tier 2 Calibration, Out-of-Distribution Generalization & Persistence ---


def test_calibrated_text_auditor_group_disjoint_and_persistence(tmp_path: Path) -> None:
    auditor = CalibratedTextAuditor.train_default(seed=42)
    metrics = auditor.calibration_metrics
    assert metrics is not None
    assert metrics.brier_score < 0.15
    assert metrics.ece < 0.10
    assert metrics.f1 > 0.80
    assert metrics.roc_auc > 0.90

    # Unseen phrasing with simulated ASR typos
    risky = auditor.score(
        normalize_for_inspection("we will call ur boss tomorow if u dont settle")
    )
    benign = auditor.score(
        normalize_for_inspection("your next emi of 4500 is scheduled on the 5th")
    )
    assert risky.probability > 0.65
    assert benign.probability < 0.35
    assert len(risky.top_features) > 0

    artifact = tmp_path / "text_auditor.joblib"
    auditor.save(artifact)
    reloaded = CalibratedTextAuditor.load(artifact)
    assert reloaded.score("we will call ur boss tomorow if u dont settle").probability == (
        risky.probability
    )


# --- 2. Tier 2 Telemetry Anomaly Auditor ---


def test_telemetry_anomaly_auditor_separation() -> None:
    tel_auditor = TelemetryAnomalyAuditor.train_default(n_samples=600, seed=42)

    normal = AudioTelemetry(
        asr_confidence=0.92,
        agent_talk_ratio=0.50,
        interruption_count=0,
        turn_latency_ms=190.0,
        sentiment_score=0.20,
    )
    normal_res = tel_auditor.score(normal, prev_sentiment=0.15)
    assert normal_res.anomaly_score < 0.35

    extreme = AudioTelemetry(
        asr_confidence=0.35,
        agent_talk_ratio=0.96,
        interruption_count=7,
        turn_latency_ms=950.0,
        sentiment_score=-0.92,
    )
    extreme_res = tel_auditor.score(extreme, prev_sentiment=0.35)
    assert extreme_res.anomaly_score > 0.70
    assert len(extreme_res.deviating_dimensions) > 0


# --- 3. Tier 2 Engine Fusion & PII Redaction ---


def test_tier2_engine_thresholds_and_pii_scrubbing() -> None:
    bundle = PolicyCompiler.compile_file(POLICY_PATH)
    text_auditor = CalibratedTextAuditor.train_default(seed=42)
    tel_auditor = TelemetryAnomalyAuditor.train_default(n_samples=600, seed=42)
    redactor = PIIRedactor(bundle)
    t2 = Tier2Engine(bundle, text_auditor, tel_auditor, redactor)

    aadhaar = verhoeff_generate("34567890123")
    risky_turn = _make_turn(
        event_id="evt-t2-risk",
        transcript=f"Pay today or we call your boss and share Aadhaar {aadhaar}!",
        agent_talk_ratio=0.94,
        interruption_count=5,
        sentiment_score=-0.85,
        asr_confidence=0.90,
    )
    res = t2.evaluate(
        risky_turn,
        normalize_for_inspection(risky_turn.transcript),
        prev_sentiment=0.2,
    )
    assert res.combined_risk >= bundle.spec.tier2_thresholds.escalate_threshold
    assert res.recommended_action in (ActionType.ESCALATE_TIER3, ActionType.ABORT_CALL)
    assert res.violations
    for v in res.violations:
        assert aadhaar not in v.evidence_redacted


# --- 4. Tier 3 Budget Enforcement, Zero-Drop Critical & Circuit Breakers ---


def test_tier3_budget_cap_and_zero_drop_critical_invariant() -> None:
    bundle = PolicyCompiler.compile_file(POLICY_PATH)
    t1_engine = Tier1Engine(bundle)
    router = Tier3Router(bundle, budget_window_size=100)

    # Flood with 50 ambiguous medium-risk Tier-2 escalations (budget cap = 5.0%).
    shed_count = 0
    escalated_count = 0
    for i in range(50):
        ctx = _make_ctx(call_id=f"call-med-{i}", tenant_id="tenant-budget")
        turn = _make_turn(event_id=f"evt-med-{i}", call_id=ctx.call_id)
        session = t1_engine.new_session(ctx.call_id)
        t1_res = t1_engine.evaluate(
            ctx,
            _make_turn(
                event_id=f"evt-med-{i}",
                call_id=ctx.call_id,
                transcript="Hello, this call is being recorded.",
            ),
            session,
        )
        t2_med = Tier2Result(
            text_risk=0.70,
            telemetry_risk=0.15,
            combined_risk=0.72,
            top_text_features=["urgency"],
            telemetry_anomalies=[],
            violations=[],
            recommended_action=ActionType.ESCALATE_TIER3,
            latency_us=250.0,
        )
        outcome = router.route(ctx, turn, t1_res, t2_med)
        if outcome.budget_shed:
            shed_count += 1
            assert outcome.final_action == ActionType.WARN
            assert any(v.category == "BUDGET_SHED_WARN" for v in outcome.extra_violations)
        elif outcome.escalated:
            escalated_count += 1

    assert shed_count >= 40
    assert escalated_count <= 5

    # Critical Tier-1 breach MUST bypass budget cap (Zero-Drop Critical Invariant).
    crit_ctx = _make_ctx(call_id="call-crit-bypass", tenant_id="tenant-crit-only")
    crit_session = t1_engine.new_session(crit_ctx.call_id)
    crit_turn = _make_turn(
        event_id="evt-crit-1",
        call_id=crit_ctx.call_id,
        transcript="This call is recorded. We will send recovery agents to your home today.",
    )
    t1_crit = t1_engine.evaluate(crit_ctx, crit_turn, crit_session)
    t2_low = Tier2Result(
        text_risk=0.10,
        telemetry_risk=0.10,
        combined_risk=0.15,
        top_text_features=[],
        telemetry_anomalies=[],
        violations=[],
        recommended_action=ActionType.PASS,
        latency_us=150.0,
    )
    crit_outcome = router.route(crit_ctx, crit_turn, t1_crit, t2_low)
    assert crit_outcome.budget_shed is False
    assert crit_outcome.escalated is True
    assert crit_outcome.final_action == ActionType.ABORT_CALL
    assert router.critical_bypass_count >= 1


def test_two_level_circuit_breaker_call_kill_switch_and_tenant_trip() -> None:
    bundle = PolicyCompiler.compile_file(POLICY_PATH)
    t1_engine = Tier1Engine(bundle)
    breaker = CircuitBreaker(
        window_size=20,
        min_samples=10,
        breach_rate_threshold=0.15,
        cooldown_turns=5,
    )
    router = Tier3Router(bundle, circuit_breaker=breaker)

    # 1. Call-level kill switch: ABORT_CALL on turn 0 short-circuits turn 1 immediately.
    ctx = _make_ctx(call_id="call-kill-1", tenant_id="tenant-kill")
    session = t1_engine.new_session(ctx.call_id)
    bad_turn = _make_turn(
        event_id="evt-kill-0",
        call_id=ctx.call_id,
        turn_index=0,
        transcript="We will send recovery agents to your home today.",
    )
    t1_bad = t1_engine.evaluate(ctx, bad_turn, session)
    t2_ok = Tier2Result(
        text_risk=0.1,
        telemetry_risk=0.1,
        combined_risk=0.15,
        top_text_features=[],
        telemetry_anomalies=[],
        violations=[],
        recommended_action=ActionType.PASS,
        latency_us=100.0,
    )
    out0 = router.route(ctx, bad_turn, t1_bad, t2_ok)
    assert out0.final_action == ActionType.ABORT_CALL
    assert breaker.is_call_aborted(ctx.call_id) is True

    benign_followup = _make_turn(
        event_id="evt-kill-1",
        call_id=ctx.call_id,
        turn_index=1,
        transcript="Sorry, have a nice day.",
    )
    t1_followup = t1_engine.evaluate(ctx, benign_followup, session)
    out1 = router.route(ctx, benign_followup, t1_followup, t2_ok)
    assert out1.final_action == ActionType.ABORT_CALL
    assert out1.circuit_breaker_tripped is True

    # 2. Tenant-level circuit breaker trips on >15% critical breach spike and recovers via HALF_OPEN
    tenant = "tenant-bad-prompt"
    for _ in range(7):
        breaker.record_outcome(tenant, is_critical_breach=False)
    for _ in range(3):
        breaker.record_outcome(tenant, is_critical_breach=True)
    assert breaker.get_tenant_state(tenant) == TenantBreakerState.OPEN

    for _ in range(4):
        assert breaker.record_outcome(tenant, is_critical_breach=False) == TenantBreakerState.OPEN
    # 5th turn transitions OPEN -> HALF_OPEN and compliant outcome restores CLOSED
    assert breaker.record_outcome(tenant, is_critical_breach=False) == TenantBreakerState.CLOSED


# --- 5. Tamper-Evident SHA-256 Audit Ledger ---


def _make_verdict(
    idx: int, action: ActionType = ActionType.PASS, risk: float = 0.08
) -> TurnVerdict:
    return TurnVerdict(
        event_id=f"evt-ledger-{idx}",
        call_id=f"call-ledger-{idx // 5}",
        turn_index=idx % 5,
        action=action,
        risk_score=risk,
        fsm_state="DISCLOSED",
        violations=[],
        processing_latency_us=420.0,
        policy_version="1.0.0",
        escalated_to_tier3=False,
    )


def test_audit_ledger_hash_chain_idempotency_and_exact_tamper_detection(tmp_path: Path) -> None:
    ledger_path = tmp_path / "audit_ledger.jsonl"
    ledger = AuditLedger(persistence_path=ledger_path)

    for i in range(50):
        ledger.append(_make_verdict(i))

    assert len(ledger) == 50
    integrity = ledger.verify_integrity()
    assert integrity.is_valid is True
    assert integrity.total_entries == 50
    assert integrity.first_corrupted_index is None

    # Idempotency: replaying duplicate event_id does not append or alter chain
    entry_10 = ledger.entries[10]
    replayed = ledger.append(_make_verdict(10, action=ActionType.ABORT_CALL, risk=0.99))
    assert replayed == entry_10
    assert len(ledger) == 50
    assert ledger.verify_integrity().is_valid is True

    # Reload from disk JSONL verifies cleanly
    reloaded = AuditLedger(persistence_path=ledger_path)
    assert len(reloaded) == 50
    assert reloaded.verify_integrity().is_valid is True

    # Defense-in-depth PII sanitization on direct append
    raw_aadhaar = verhoeff_generate("56789012345")
    pii_verdict = TurnVerdict(
        event_id="evt-pii-defense",
        call_id="call-pii",
        turn_index=0,
        action=ActionType.WARN,
        risk_score=0.45,
        fsm_state="DISCLOSED",
        violations=[
            ViolationRecord(
                rule_id="TEST-001",
                tier=2,
                severity=Severity.MEDIUM,
                category="TEST",
                evidence_redacted=f"Unscrubbed Aadhaar {raw_aadhaar}",
                confidence=0.9,
                explanation="Testing defense in depth.",
            )
        ],
        processing_latency_us=200.0,
        policy_version="1.0.0",
        escalated_to_tier3=False,
    )
    committed = ledger.append(pii_verdict)
    assert raw_aadhaar not in committed.verdict.violations[0].evidence_redacted
    assert "[REDACTED_AADHAAR]" in committed.verdict.violations[0].evidence_redacted
    assert ledger.sanitized_pii_count == 1

    # Mutate single field in entry #23 -> verify_integrity pinpoints exact index 23
    target_entry = ledger._entries[23]
    tampered_verdict = target_entry.verdict.model_copy(
        update={"action": ActionType.ABORT_CALL, "risk_score": 0.99}
    )
    ledger._entries[23] = target_entry.model_copy(update={"verdict": tampered_verdict})
    tamper_report = ledger.verify_integrity()
    assert tamper_report.is_valid is False
    assert tamper_report.first_corrupted_index == 23


# --- 6. Tier 2 Inference Latency Sanity (< 5 ms) ---


def test_tier2_inference_latency_under_5ms() -> None:
    bundle = PolicyCompiler.compile_file(POLICY_PATH)
    text_auditor = CalibratedTextAuditor.train_default(seed=42)
    tel_auditor = TelemetryAnomalyAuditor.train_default(n_samples=600, seed=42)
    redactor = PIIRedactor(bundle)
    t2 = Tier2Engine(bundle, text_auditor, tel_auditor, redactor)

    warm_turn = _make_turn(event_id="warm", transcript="Your EMI of Rs 7500 is due soon.")
    for _ in range(10):
        t2.evaluate(warm_turn, normalize_for_inspection(warm_turn.transcript), prev_sentiment=0.1)

    latencies_us: list[float] = []
    for i in range(200):
        turn = _make_turn(
            event_id=f"bench-{i}",
            transcript="Gentle reminder that your monthly installment of 7500 rupees is due soon.",
        )
        norm = normalize_for_inspection(turn.transcript)
        res = t2.evaluate(turn, norm, prev_sentiment=0.12)
        latencies_us.append(res.latency_us)

    med_us = median(latencies_us)
    assert med_us < 5_000.0, f"Median Tier 2 latency too high: {med_us:.1f} us"
