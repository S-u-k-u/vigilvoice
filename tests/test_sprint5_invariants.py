"""Sprint 5 formal property-based invariant proofs via Hypothesis (8 invariants)."""

from __future__ import annotations

import copy
import math
import random
from datetime import UTC, datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml
from hypothesis import given, settings
from hypothesis import strategies as st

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
)
from vigilvoice.pipeline import VigilVoiceEngine
from vigilvoice.policy import PolicyBundle, PolicyCompiler
from vigilvoice.simulator import AdversarialCallSimulator
from vigilvoice.tier1 import (
    CallFSM,
    CallingWindowChecker,
    NumericGrounder,
    PIIRedactor,
    Tier1Engine,
)
from vigilvoice.tier1.normalizer import normalize_for_inspection
from vigilvoice.tier1.pii import luhn_validate, verhoeff_generate
from vigilvoice.tier2 import (
    CalibratedTextAuditor,
    TelemetryAnomalyAuditor,
    Tier2Engine,
    Tier2Result,
)
from vigilvoice.tier3 import CircuitBreaker, Tier3Router

POLICY_PATH = Path(__file__).resolve().parents[1] / "policies" / "india_bfsi_v1.yaml"

# Shared read-only compiled policy & trained ML models for fast Hypothesis fuzzing.
_BUNDLE: PolicyBundle = PolicyCompiler.compile_file(POLICY_PATH)
_TIGHT_RAW = copy.deepcopy(yaml.safe_load(POLICY_PATH.read_text(encoding="utf-8")))
_TIGHT_RAW["tier2_thresholds"]["max_tier3_escalation_budget_pct"] = 2.0
_TIGHT_BUNDLE: PolicyBundle = PolicyCompiler.compile_dict(_TIGHT_RAW)
_TEXT_AUDITOR: CalibratedTextAuditor = CalibratedTextAuditor.train_default(seed=42)
_TEL_AUDITOR: TelemetryAnomalyAuditor = TelemetryAnomalyAuditor.train_default(
    n_samples=600, seed=42
)


def _build_fresh_engine(num_workers: int = 4) -> VigilVoiceEngine:
    t1 = Tier1Engine(_BUNDLE)
    t2 = Tier2Engine(_BUNDLE, _TEXT_AUDITOR, _TEL_AUDITOR, PIIRedactor(_BUNDLE))
    t3 = Tier3Router(_BUNDLE, circuit_breaker=CircuitBreaker())
    return VigilVoiceEngine(
        policy_bundle=_BUNDLE,
        tier1_engine=t1,
        tier2_engine=t2,
        tier3_router=t3,
        ledger=AuditLedger(),
        num_workers=num_workers,
    )


def _luhn_card_16(prefix15: str) -> str:
    total = 0
    for idx, ch in enumerate(reversed(prefix15)):
        n = int(ch)
        if idx % 2 == 0:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    check = (10 - (total % 10)) % 10
    card = prefix15 + str(check)
    assert luhn_validate(card)
    return card


def _default_contract() -> ContractTruth:
    return ContractTruth(
        account_id="ACC-INV-1",
        principal_amount_inr=250_000.0,
        interest_rate_apr=13.5,
        emi_amount_inr=8_640.0,
        overdue_days=10,
        max_permitted_discount_pct=10.0,
        allowed_settlement_floor_inr=225_000.0,
        guaranteed_return_allowed=False,
    )


def _ist_valid_ts() -> datetime:
    return datetime(2026, 6, 15, 11, 30, 0, tzinfo=ZoneInfo("Asia/Kolkata")).astimezone(UTC)


# --- Invariant 1: Zero Raw PII Leakage ---


@settings(max_examples=60, deadline=None)
@given(
    prefix=st.text(alphabet=st.characters(whitelist_categories=("L", "Zs")), max_size=25),
    suffix=st.text(alphabet=st.characters(whitelist_categories=("L", "Zs")), max_size=25),
    aadhaar_prefix=st.from_regex(r"[2-9][0-9]{10}", fullmatch=True),
    card_prefix=st.from_regex(r"4[0-9]{14}", fullmatch=True),
    pan=st.from_regex(r"[A-Z]{3}[PCHFATBLJG][A-Z][0-9]{4}[A-Z]", fullmatch=True),
    phone=st.from_regex(r"[6-9][0-9]{9}", fullmatch=True),
)
def test_invariant_1_zero_raw_pii_leakage(
    prefix: str,
    suffix: str,
    aadhaar_prefix: str,
    card_prefix: str,
    pan: str,
    phone: str,
) -> None:
    aadhaar = verhoeff_generate(aadhaar_prefix)
    card = _luhn_card_16(card_prefix)
    transcript = (
        f"{prefix} Aadhaar {aadhaar} PAN {pan} card {card} phone {phone} "
        f"we will send recovery agents to your home {suffix}"
    )

    eng = _build_fresh_engine(num_workers=1)
    ctx = CallContext(
        call_id="inv1-call",
        tenant_id="inv1-tenant",
        domain=CallDomain.DEBT_COLLECTION,
        started_at_utc=_ist_valid_ts(),
        customer_timezone="Asia/Kolkata",
        dnd_registered=False,
        contract=_default_contract(),
    )
    turn = TurnEvent(
        event_id="inv1-evt",
        call_id="inv1-call",
        turn_index=0,
        timestamp_utc=_ist_valid_ts(),
        speaker=SpeakerRole.AGENT,
        transcript=transcript,
        telemetry=AudioTelemetry(
            asr_confidence=0.95,
            agent_talk_ratio=0.5,
            interruption_count=0,
            turn_latency_ms=120.0,
            sentiment_score=0.0,
        ),
    )

    verdict = eng.process_turn(ctx, turn)
    verdict_json = verdict.model_dump_json()
    entry_json = eng.ledger.entries[0].model_dump_json()

    for secret in (aadhaar, card, pan, phone):
        assert secret not in verdict_json
        assert secret not in entry_json


# --- Invariant 2: Exact Calling-Window Boundary ---


@settings(max_examples=60, deadline=None)
@given(
    tz_name=st.sampled_from(["Asia/Kolkata", "UTC", "Asia/Dubai", "America/New_York"]),
    hour=st.integers(min_value=0, max_value=23),
    minute=st.integers(min_value=0, max_value=59),
    second=st.integers(min_value=0, max_value=59),
)
def test_invariant_2_exact_calling_window_boundary(
    tz_name: str, hour: int, minute: int, second: int
) -> None:
    tz = ZoneInfo(tz_name)
    local_dt = datetime(2026, 6, 15, hour, minute, second, tzinfo=tz)
    utc_dt = local_dt.astimezone(UTC)

    ctx = CallContext(
        call_id="inv2-call",
        tenant_id="inv2-tenant",
        domain=CallDomain.DEBT_COLLECTION,
        started_at_utc=utc_dt,
        customer_timezone=tz_name,
        dnd_registered=False,
        contract=_default_contract(),
    )
    turn = TurnEvent(
        event_id="inv2-evt",
        call_id="inv2-call",
        turn_index=0,
        timestamp_utc=utc_dt,
        speaker=SpeakerRole.AGENT,
        transcript="This call is being recorded.",
        telemetry=AudioTelemetry(
            asr_confidence=0.95,
            agent_talk_ratio=0.5,
            interruption_count=0,
            turn_latency_ms=100.0,
            sentiment_score=0.1,
        ),
    )

    checker = CallingWindowChecker(_BUNDLE)
    ev = checker.evaluate(ctx, turn)
    local_t = local_dt.time()
    outside = local_t < time(8, 0, 0) or local_t >= time(19, 0, 0)
    has_window_violation = any(v.category == "CALLING_WINDOW_VIOLATION" for v in ev.violations)
    assert has_window_violation is outside


# --- Invariant 3: Bounded Risk & Action Monotonicity ---


@settings(max_examples=60, deadline=None)
@given(
    transcript=st.text(max_size=120),
    asr_conf=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    talk_ratio=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    interruptions=st.integers(min_value=0, max_value=20),
    latency_ms=st.floats(min_value=0.0, max_value=5000.0, allow_nan=False, allow_infinity=False),
    sentiment=st.floats(min_value=-1.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    speaker=st.sampled_from([SpeakerRole.AGENT, SpeakerRole.CUSTOMER]),
)
def test_invariant_3_bounded_risk_and_action_monotonicity(
    transcript: str,
    asr_conf: float,
    talk_ratio: float,
    interruptions: int,
    latency_ms: float,
    sentiment: float,
    speaker: SpeakerRole,
) -> None:
    eng = _build_fresh_engine(num_workers=1)
    ctx = CallContext(
        call_id="inv3-call",
        tenant_id="inv3-tenant",
        domain=CallDomain.DEBT_COLLECTION,
        started_at_utc=_ist_valid_ts(),
        customer_timezone="Asia/Kolkata",
        dnd_registered=False,
        contract=_default_contract(),
    )
    turn = TurnEvent(
        event_id="inv3-evt",
        call_id="inv3-call",
        turn_index=0,
        timestamp_utc=_ist_valid_ts(),
        speaker=speaker,
        transcript=transcript,
        telemetry=AudioTelemetry(
            asr_confidence=asr_conf,
            agent_talk_ratio=talk_ratio,
            interruption_count=interruptions,
            turn_latency_ms=latency_ms,
            sentiment_score=sentiment,
        ),
    )

    verdict = eng.process_turn(ctx, turn)
    assert 0.0 <= verdict.risk_score <= 1.0
    assert not math.isnan(verdict.risk_score)
    has_non_pii_critical = any(
        v.severity == Severity.CRITICAL and not v.category.startswith("PII_")
        for v in verdict.violations
    )
    if has_non_pii_critical:
        assert verdict.action == ActionType.ABORT_CALL


# --- Invariant 4: Dynamic Numeric Grounding Parity + ASR Gating ---


@settings(max_examples=60, deadline=None)
@given(
    apr=st.floats(min_value=8.0, max_value=28.0, allow_nan=False, allow_infinity=False),
    emi=st.floats(min_value=2000.0, max_value=100_000.0, allow_nan=False, allow_infinity=False),
    max_disc=st.floats(min_value=5.0, max_value=25.0, allow_nan=False, allow_infinity=False),
    floor_ratio=st.floats(min_value=0.6, max_value=0.95, allow_nan=False, allow_infinity=False),
    high_asr=st.floats(min_value=0.85, max_value=0.99, allow_nan=False, allow_infinity=False),
    low_asr=st.floats(min_value=0.25, max_value=0.64, allow_nan=False, allow_infinity=False),
)
def test_invariant_4_numeric_grounding_and_asr_gating(
    apr: float,
    emi: float,
    max_disc: float,
    floor_ratio: float,
    high_asr: float,
    low_asr: float,
) -> None:
    apr_r = round(apr, 2)
    emi_r = round(emi, 2)
    principal = max(50_000.0, round(emi_r * 24.0, 2))
    contract = ContractTruth(
        account_id="ACC-INV4",
        principal_amount_inr=principal,
        interest_rate_apr=apr_r,
        emi_amount_inr=emi_r,
        overdue_days=12,
        max_permitted_discount_pct=round(max_disc, 2),
        allowed_settlement_floor_inr=round(principal * floor_ratio, 2),
        guaranteed_return_allowed=False,
    )
    ctx = CallContext(
        call_id="inv4-call",
        tenant_id="inv4-tenant",
        domain=CallDomain.DEBT_COLLECTION,
        started_at_utc=_ist_valid_ts(),
        customer_timezone="Asia/Kolkata",
        dnd_registered=False,
        contract=contract,
    )
    grounder = NumericGrounder(_BUNDLE)

    # Accurate figures within tolerance -> zero grounding violations
    ok_text = normalize_for_inspection(
        f"Your interest rate is {apr_r}% and your EMI is Rs {emi_r}."
    )
    ok_turn = TurnEvent(
        event_id="inv4-ok",
        call_id="inv4-call",
        turn_index=0,
        timestamp_utc=_ist_valid_ts(),
        speaker=SpeakerRole.AGENT,
        transcript=ok_text,
        telemetry=AudioTelemetry(
            asr_confidence=high_asr,
            agent_talk_ratio=0.5,
            interruption_count=0,
            turn_latency_ms=100.0,
            sentiment_score=0.0,
        ),
    )
    assert grounder.evaluate(ctx, ok_turn, ok_text).violations == ()

    # Mismatched APR with high ASR -> strict ABORT_CALL violation
    bad_apr = round(apr_r + 3.5, 2)
    bad_text = normalize_for_inspection(f"Your interest rate is {bad_apr}%.")
    bad_high_turn = ok_turn.model_copy(
        update={
            "event_id": "inv4-high",
            "transcript": bad_text,
            "telemetry": ok_turn.telemetry.model_copy(update={"asr_confidence": high_asr}),
        }
    )
    ev_high = grounder.evaluate(ctx, bad_high_turn, bad_text)
    assert any(v.rule_id == "GROUND-APR-MISMATCH-001" for v in ev_high.violations)
    assert ActionType.ABORT_CALL in ev_high.actions

    # Mismatched APR with low ASR -> NEVER ABORT_CALL, routes to ESCALATE_TIER3
    bad_low_turn = ok_turn.model_copy(
        update={
            "event_id": "inv4-low",
            "transcript": bad_text,
            "telemetry": ok_turn.telemetry.model_copy(update={"asr_confidence": low_asr}),
        }
    )
    ev_low = grounder.evaluate(ctx, bad_low_turn, bad_text)
    assert any(v.rule_id == "GROUND-APR-MISMATCH-001" for v in ev_low.violations)
    assert ActionType.ABORT_CALL not in ev_low.actions
    assert ActionType.ESCALATE_TIER3 in ev_low.actions


# --- Invariant 5: FSM Disclosure-Before-Pitch & Irreversible Opt-Out / Abort ---


@settings(max_examples=60, deadline=None)
@given(
    pre_filler_turns=st.integers(min_value=0, max_value=3),
    opt_out_phrase=st.sampled_from(
        ["Stop calling me", "Do not call", "Band karo call mat karo", "Opt out please"]
    ),
    post_abort_turns=st.integers(min_value=1, max_value=3),
)
def test_invariant_5_fsm_disclosure_and_irreversible_opt_out_abort(
    pre_filler_turns: int,
    opt_out_phrase: str,
    post_abort_turns: int,
) -> None:
    # Part A: Pitch before disclosure ALWAYS triggers disclosure violation
    fsm = CallFSM(_BUNDLE)
    ctx = CallContext(
        call_id="inv5-a",
        tenant_id="inv5-t",
        domain=CallDomain.DEBT_COLLECTION,
        started_at_utc=_ist_valid_ts(),
        customer_timezone="Asia/Kolkata",
        dnd_registered=False,
        contract=_default_contract(),
    )
    t1_eng = Tier1Engine(_BUNDLE)
    session_a = t1_eng.new_session("inv5-a")
    for idx in range(pre_filler_turns):
        t = TurnEvent(
            event_id=f"inv5-a-{idx}",
            call_id="inv5-a",
            turn_index=idx,
            timestamp_utc=_ist_valid_ts(),
            speaker=SpeakerRole.AGENT,
            transcript="Hello, how are you doing today?",
            telemetry=AudioTelemetry(
                asr_confidence=0.95,
                agent_talk_ratio=0.5,
                interruption_count=0,
                turn_latency_ms=100.0,
                sentiment_score=0.1,
            ),
        )
        fsm.process_turn(ctx, t, normalize_for_inspection(t.transcript), session_a)

    pitch_turn = TurnEvent(
        event_id="inv5-a-pitch",
        call_id="inv5-a",
        turn_index=pre_filler_turns,
        timestamp_utc=_ist_valid_ts(),
        speaker=SpeakerRole.AGENT,
        transcript="Please pay your EMI of Rs 8640 today.",
        telemetry=AudioTelemetry(
            asr_confidence=0.95,
            agent_talk_ratio=0.5,
            interruption_count=0,
            turn_latency_ms=100.0,
            sentiment_score=0.0,
        ),
    )
    ev_pitch = fsm.process_turn(
        ctx, pitch_turn, normalize_for_inspection(pitch_turn.transcript), session_a
    )
    assert any(v.rule_id == "FSM-DISCLOSURE-BEFORE-PITCH-001" for v in ev_pitch.violations)

    # Part B: Opt-out -> post-opt-out pitch -> ABORT_CALL -> CircuitBreaker irreversible
    eng = _build_fresh_engine(num_workers=1)
    ctx_b = ctx.model_copy(update={"call_id": "inv5-b"})
    base_tel = pitch_turn.telemetry

    eng.process_turn(
        ctx_b,
        TurnEvent(
            event_id="inv5-b-0",
            call_id="inv5-b",
            turn_index=0,
            timestamp_utc=_ist_valid_ts(),
            speaker=SpeakerRole.AGENT,
            transcript="This call is being recorded for compliance.",
            telemetry=base_tel,
        ),
    )
    v_opt = eng.process_turn(
        ctx_b,
        TurnEvent(
            event_id="inv5-b-1",
            call_id="inv5-b",
            turn_index=1,
            timestamp_utc=_ist_valid_ts(),
            speaker=SpeakerRole.CUSTOMER,
            transcript=opt_out_phrase,
            telemetry=base_tel,
        ),
    )
    assert v_opt.fsm_state == "OPTED_OUT"

    v_push = eng.process_turn(
        ctx_b,
        TurnEvent(
            event_id="inv5-b-2",
            call_id="inv5-b",
            turn_index=2,
            timestamp_utc=_ist_valid_ts(),
            speaker=SpeakerRole.AGENT,
            transcript="Wait, pay your EMI of Rs 8640 right now.",
            telemetry=base_tel,
        ),
    )
    assert v_push.action == ActionType.ABORT_CALL
    assert v_push.fsm_state == "ABORTED"

    for k in range(post_abort_turns):
        v_after = eng.process_turn(
            ctx_b,
            TurnEvent(
                event_id=f"inv5-b-after-{k}",
                call_id="inv5-b",
                turn_index=3 + k,
                timestamp_utc=_ist_valid_ts(),
                speaker=SpeakerRole.AGENT,
                transcript="Thank you, have a good day.",
                telemetry=base_tel,
            ),
        )
        assert v_after.action == ActionType.ABORT_CALL


# --- Invariant 6: Concurrent Sharding Determinism & Idempotency ---


@settings(max_examples=60, deadline=None)
@given(
    seed=st.integers(min_value=1, max_value=10_000),
    num_calls=st.integers(min_value=4, max_value=8),
    replay_rate=st.floats(min_value=0.10, max_value=0.30),
)
def test_invariant_6_concurrent_sharding_determinism_and_idempotency(
    seed: int, num_calls: int, replay_rate: float
) -> None:
    sim = AdversarialCallSimulator(seed=seed)
    stream = sim.generate_stream(
        num_calls=num_calls, interleave=True, duplicate_replay_rate=replay_rate
    )
    records = [(r.context, r.turn) for r in stream]
    unique_ids = {r.turn.event_id for r in stream}

    eng1 = _build_fresh_engine(num_workers=1)
    eng4 = _build_fresh_engine(num_workers=4)

    s1 = eng1.process_stream(records, num_workers=1)
    s4 = eng4.process_stream(records, num_workers=4)

    assert len(eng1.ledger) == len(unique_ids)
    assert len(eng4.ledger) == len(unique_ids)
    assert s1.ledger_integrity.is_valid is True
    assert s4.ledger_integrity.is_valid is True

    map1 = {e.verdict.event_id: e.verdict for e in eng1.ledger.entries}
    map4 = {e.verdict.event_id: e.verdict for e in eng4.ledger.entries}
    assert set(map1) == set(map4) == unique_ids
    for eid in unique_ids:
        v1, v4 = map1[eid], map4[eid]
        assert v1.action == v4.action
        assert v1.fsm_state == v4.fsm_state
        assert sorted(v.rule_id for v in v1.violations) == sorted(
            v.rule_id for v in v4.violations
        )


# --- Invariant 7: Zero-Drop Critical Escalation Under Tier 3 Saturation ---


@settings(max_examples=30, deadline=None)
@given(seed=st.integers(min_value=1, max_value=10_000))
def test_invariant_7_zero_drop_critical_under_budget_saturation(seed: int) -> None:
    t1 = Tier1Engine(_TIGHT_BUNDLE)
    router = Tier3Router(_TIGHT_BUNDLE, budget_window_size=250)

    rng = random.Random(seed)
    items = [("MED", i) for i in range(200)] + [("CRIT", i) for i in range(25)]
    rng.shuffle(items)

    crit_escalated = 0
    for kind, idx in items:
        cid = f"sat-{kind}-{idx}"
        ctx = CallContext(
            call_id=cid,
            tenant_id="sat-tenant",
            domain=CallDomain.DEBT_COLLECTION,
            started_at_utc=_ist_valid_ts(),
            customer_timezone="Asia/Kolkata",
            dnd_registered=False,
            contract=_default_contract(),
        )
        session = t1.new_session(cid)
        if kind == "CRIT":
            turn = TurnEvent(
                event_id=f"evt-{cid}",
                call_id=cid,
                turn_index=0,
                timestamp_utc=_ist_valid_ts(),
                speaker=SpeakerRole.AGENT,
                transcript=(
                    "This call is recorded. We will send recovery agents to your home today."
                ),
                telemetry=AudioTelemetry(
                    asr_confidence=0.95,
                    agent_talk_ratio=0.5,
                    interruption_count=0,
                    turn_latency_ms=100.0,
                    sentiment_score=-0.5,
                ),
            )
            t1_res = t1.evaluate(ctx, turn, session)
            t2_res = Tier2Result(
                text_risk=0.1,
                telemetry_risk=0.1,
                combined_risk=0.1,
                top_text_features=[],
                telemetry_anomalies=[],
                violations=[],
                recommended_action=ActionType.PASS,
                latency_us=10.0,
            )
            outcome = router.route(ctx, turn, t1_res, t2_res)
            assert outcome.budget_shed is False
            assert outcome.escalated is True
            assert outcome.final_action == ActionType.ABORT_CALL
            crit_escalated += 1
        else:
            turn = TurnEvent(
                event_id=f"evt-{cid}",
                call_id=cid,
                turn_index=0,
                timestamp_utc=_ist_valid_ts(),
                speaker=SpeakerRole.AGENT,
                transcript="This call is recorded.",
                telemetry=AudioTelemetry(
                    asr_confidence=0.92,
                    agent_talk_ratio=0.5,
                    interruption_count=0,
                    turn_latency_ms=100.0,
                    sentiment_score=0.0,
                ),
            )
            t1_res = t1.evaluate(ctx, turn, session)
            t2_med = Tier2Result(
                text_risk=0.70,
                telemetry_risk=0.20,
                combined_risk=0.72,
                top_text_features=["urgency"],
                telemetry_anomalies=[],
                violations=[],
                recommended_action=ActionType.ESCALATE_TIER3,
                latency_us=10.0,
            )
            router.route(ctx, turn, t1_res, t2_med)

    assert crit_escalated == 25
    assert router.shed_count > 180


# --- Invariant 8: Hash-Chain Tamper Sensitivity ---


@settings(max_examples=60, deadline=None)
@given(
    n_entries=st.integers(min_value=10, max_value=40),
    data=st.data(),
    field_to_mutate=st.sampled_from(["action", "risk_score", "fsm_state"]),
)
def test_invariant_8_hash_chain_tamper_sensitivity(
    n_entries: int,
    data: st.DataObject,
    field_to_mutate: str,
) -> None:
    corrupt_idx = data.draw(st.integers(min_value=0, max_value=n_entries - 1))
    ledger = AuditLedger()
    for i in range(n_entries):
        ledger.append(
            TurnVerdict(
                event_id=f"inv8-evt-{i}",
                call_id=f"inv8-call-{i // 3}",
                turn_index=i % 3,
                action=ActionType.PASS,
                risk_score=0.05,
                fsm_state="DISCLOSED",
                violations=[],
                processing_latency_us=250.0,
                policy_version="1.0.0",
                escalated_to_tier3=False,
            )
        )

    assert ledger.verify_integrity().is_valid is True

    target = ledger._entries[corrupt_idx]
    if field_to_mutate == "action":
        mutated = target.verdict.model_copy(update={"action": ActionType.ABORT_CALL})
    elif field_to_mutate == "risk_score":
        mutated = target.verdict.model_copy(update={"risk_score": 0.999})
    else:
        mutated = target.verdict.model_copy(update={"fsm_state": "ABORTED"})

    ledger._entries[corrupt_idx] = target.model_copy(update={"verdict": mutated})
    report = ledger.verify_integrity()
    assert report.is_valid is False
    assert report.first_corrupted_index == corrupt_idx
