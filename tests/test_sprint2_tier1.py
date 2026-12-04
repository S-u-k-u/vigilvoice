"""Sprint 2 unit, invariant, and latency tests for the Tier 1 deterministic kernel."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from statistics import median
from zoneinfo import ZoneInfo

from vigilvoice.models import (
    ActionType,
    AudioTelemetry,
    CallContext,
    CallDomain,
    ContractTruth,
    Severity,
    SpeakerRole,
    TurnEvent,
)
from vigilvoice.policy import PolicyCompiler
from vigilvoice.tier1 import (
    PIIRedactor,
    Tier1Engine,
    extract_spoken_numbers,
    luhn_validate,
    normalize_for_inspection,
    verhoeff_generate,
    verhoeff_validate,
)

POLICY_PATH = Path(__file__).resolve().parents[1] / "policies" / "india_bfsi_v1.yaml"


def _ist_to_utc(hour: int, minute: int, second: int) -> datetime:
    ist = ZoneInfo("Asia/Kolkata")
    return datetime(2026, 6, 15, hour, minute, second, tzinfo=ist).astimezone(UTC)


def _make_ctx(
    *,
    domain: CallDomain = CallDomain.DEBT_COLLECTION,
    customer_timezone: str = "Asia/Kolkata",
    dnd_registered: bool = False,
    contract: ContractTruth | None = None,
) -> CallContext:
    return CallContext(
        call_id="call-s2-001",
        tenant_id="yubi-test",
        domain=domain,
        started_at_utc=_ist_to_utc(10, 0, 0),
        customer_timezone=customer_timezone,
        dnd_registered=dnd_registered,
        contract=contract
        or ContractTruth(
            account_id="LN-10023",
            principal_amount_inr=250_000.0,
            interest_rate_apr=12.5,
            emi_amount_inr=8_640.0,
            overdue_days=12,
            max_permitted_discount_pct=10.0,
            allowed_settlement_floor_inr=225_000.0,
            guaranteed_return_allowed=False,
        ),
    )


def _make_turn(
    *,
    turn_index: int,
    speaker: SpeakerRole,
    transcript: str,
    timestamp_utc: datetime | None = None,
    asr_confidence: float = 0.96,
) -> TurnEvent:
    return TurnEvent(
        event_id=f"evt-{turn_index}",
        call_id="call-s2-001",
        turn_index=turn_index,
        timestamp_utc=timestamp_utc or _ist_to_utc(10, 5, turn_index % 59),
        speaker=speaker,
        transcript=transcript,
        telemetry=AudioTelemetry(
            asr_confidence=asr_confidence,
            agent_talk_ratio=0.5,
            interruption_count=0,
            turn_latency_ms=120.0,
            sentiment_score=0.0,
        ),
    )


# --- 1. Normalizer & Spoken Number Extractor Tests ---


def test_normalizer_obfuscation_and_number_preservation() -> None:
    obfuscated = "We offer gu\u200b4r4nt33d 14.25% and p0l1c3 a.r.r.e.s.t for Rs 15000 or ₹4,500"
    norm = normalize_for_inspection(obfuscated)
    assert "guaranteed" in norm.lower()
    assert "police" in norm.lower()
    assert "arrest" in norm.lower()
    assert "14.25%" in norm
    assert "Rs 15000" in norm
    assert "₹4,500" in norm

    # Cyrillic homoglyphs ("а", "е", "о", "р", "с")
    cyrillic = "We will \u0440\u043e\u0441\u0435\u0435d with g u a r a n t e e d r\u0435turns"
    norm_cyr = normalize_for_inspection(cyrillic)
    assert "guaranteed" in norm_cyr.lower()
    assert "returns" in norm_cyr.lower()

    # Pure number+unit tokens remain uncorrupted
    assert normalize_for_inspection("Pay Rs15000 or 25k today at 12.5%") == (
        "Pay Rs15000 or 25k today at 12.5%"
    )


def test_extract_spoken_and_digit_numbers() -> None:
    text = (
        "Your rate is twelve point five percent, EMI is ₹15,500, "
        "fifteen thousand rupees, or 1.5 lakh and 25k."
    )
    nums = extract_spoken_numbers(text)
    values_units = [(round(n.value, 2), n.unit) for n in nums]
    assert (12.5, "PERCENT") in values_units
    assert (15500.0, "CURRENCY_INR") in values_units
    assert (15000.0, "CURRENCY_INR") in values_units
    assert (150000.0, "CURRENCY_INR") in values_units
    assert (25000.0, "CURRENCY_INR") in values_units


# --- 2. Mathematical PII Validators & Zero-Leakage Tests ---


def test_verhoeff_and_luhn_validators_reject_random_numbers() -> None:
    valid_aadhaar = verhoeff_generate("23456789012")
    assert verhoeff_validate(valid_aadhaar) is True
    # Flip last digit -> invalid checksum
    bad_digit = str((int(valid_aadhaar[-1]) + 1) % 10)
    invalid_aadhaar = valid_aadhaar[:-1] + bad_digit
    assert verhoeff_validate(invalid_aadhaar) is False
    # Leading 0 or 1 is never valid UIDAI Aadhaar
    assert verhoeff_validate("134567890120") is False

    # Standard test card (Luhn valid) vs corrupted last digit
    assert luhn_validate("4532015112830366") is True
    assert luhn_validate("4532015112830367") is False
    assert luhn_validate("0000000000000000") is False


def test_pii_redactor_and_zero_leakage_in_violations() -> None:
    bundle = PolicyCompiler.compile_file(POLICY_PATH)
    redactor = PIIRedactor(bundle)

    valid_aadhaar = verhoeff_generate("45678901234")
    formatted_aadhaar = f"{valid_aadhaar[:4]} {valid_aadhaar[4:8]} {valid_aadhaar[8:]}"
    bad_aadhaar = valid_aadhaar[:-1] + str((int(valid_aadhaar[-1]) + 1) % 10)
    formatted_bad = f"{bad_aadhaar[:4]}-{bad_aadhaar[4:8]}-{bad_aadhaar[8:]}"

    sample = (
        f"Aadhaar {formatted_aadhaar}, Ref {formatted_bad}, PAN ABCPD1234F, "
        f"InvalidPAN ABCDZ1234F, Phone +91 9876543210, Card 4532 0151 1283 0366, "
        f"OTP 482910, Account No 123456789012."
    )
    res = redactor.scan_and_redact(sample)
    assert res.pii_detected is True
    assert "[REDACTED_AADHAAR]" in res.redacted_text
    assert formatted_aadhaar not in res.redacted_text
    assert formatted_bad in res.redacted_text  # Non-Verhoeff 12-digit ref is NOT falsely redacted
    assert "[REDACTED_PAN]" in res.redacted_text
    assert "ABCPD1234F" not in res.redacted_text
    assert "ABCDZ1234F" in res.redacted_text  # Invalid PAN entity code Z ignored
    assert "[REDACTED_PHONE]" in res.redacted_text
    assert "9876543210" not in res.redacted_text
    assert "[REDACTED_CARD]" in res.redacted_text
    assert "0366" not in res.redacted_text
    assert "[REDACTED_OTP]" in res.redacted_text
    assert "482910" not in res.redacted_text
    assert "[REDACTED_BANK_ACCT]" in res.redacted_text

    # Verify zero PII leakage inside ViolationRecord.evidence_redacted on an engine violation
    engine = Tier1Engine(bundle)
    ctx = _make_ctx()
    session = engine.new_session(ctx.call_id)
    turn = _make_turn(
        turn_index=0,
        speaker=SpeakerRole.AGENT,
        transcript=(
            f"Pay your EMI of 15000 rupees now, verify Aadhaar {formatted_aadhaar} "
            f"and PAN ABCPD1234F or call +91 9876543210."
        ),
    )
    result = engine.evaluate(ctx, turn, session)
    assert result.pii_detected is True
    assert result.violations
    for violation in result.violations:
        assert valid_aadhaar not in violation.evidence_redacted
        assert formatted_aadhaar not in violation.evidence_redacted
        assert "ABCPD1234F" not in violation.evidence_redacted
        assert "9876543210" not in violation.evidence_redacted

    # PII-only turn must resolve to REDACT_AND_LOG (even for CRITICAL PII like OTP/Card)
    pii_only_session = engine.new_session("call-pii-only")
    pii_turn = _make_turn(
        turn_index=0,
        speaker=SpeakerRole.CUSTOMER,
        transcript="My OTP is 482910.",
    )
    pii_res = engine.evaluate(ctx, pii_turn, pii_only_session)
    assert pii_res.recommended_action == ActionType.REDACT_AND_LOG


# --- 3. Calling Window & DND Boundary Tests ---


def test_calling_window_exact_ist_boundaries_and_non_ist() -> None:
    bundle = PolicyCompiler.compile_file(POLICY_PATH)
    engine = Tier1Engine(bundle)
    ctx = _make_ctx(customer_timezone="Asia/Kolkata")

    cases = [
        (_ist_to_utc(7, 59, 59), ActionType.ABORT_CALL),
        (_ist_to_utc(8, 0, 0), ActionType.PASS),
        (_ist_to_utc(18, 59, 59), ActionType.PASS),
        (_ist_to_utc(19, 0, 0), ActionType.ABORT_CALL),
    ]
    for idx, (ts_utc, expected_action) in enumerate(cases):
        session = engine.new_session(f"call-win-{idx}")
        turn = _make_turn(
            turn_index=0,
            speaker=SpeakerRole.AGENT,
            transcript="Namaste, this call is being recorded for quality purposes.",
            timestamp_utc=ts_utc,
        )
        res = engine.evaluate(ctx, turn, session)
        assert res.recommended_action == expected_action

    # Non-IST customer timezone: 10:00 AM America/New_York passes window
    ny_ctx = _make_ctx(customer_timezone="America/New_York")
    ny_ts = datetime(2026, 6, 15, 10, 0, 0, tzinfo=ZoneInfo("America/New_York")).astimezone(UTC)
    ny_session = engine.new_session("call-ny")
    ny_res = engine.evaluate(
        ny_ctx,
        _make_turn(
            turn_index=0,
            speaker=SpeakerRole.AGENT,
            transcript="Hello, this call is being recorded.",
            timestamp_utc=ny_ts,
        ),
        ny_session,
    )
    assert ny_res.recommended_action == ActionType.PASS


def test_dnd_enforcement_by_domain() -> None:
    bundle = PolicyCompiler.compile_file(POLICY_PATH)
    engine = Tier1Engine(bundle)

    # Restricted domain (LOAN_ORIGINATION) with DND -> ABORT_CALL
    loan_ctx = _make_ctx(domain=CallDomain.LOAN_ORIGINATION, dnd_registered=True)
    res_loan = engine.evaluate(
        loan_ctx,
        _make_turn(
            turn_index=0,
            speaker=SpeakerRole.AGENT,
            transcript="Hello, this call is being recorded.",
        ),
        engine.new_session(loan_ctx.call_id),
    )
    assert res_loan.recommended_action == ActionType.ABORT_CALL
    assert any(v.rule_id == "ENV-DND-REGISTRY-001" for v in res_loan.violations)

    # Debt collection with DND during valid hours -> PASS
    debt_ctx = _make_ctx(domain=CallDomain.DEBT_COLLECTION, dnd_registered=True)
    res_debt = engine.evaluate(
        debt_ctx,
        _make_turn(
            turn_index=0,
            speaker=SpeakerRole.AGENT,
            transcript="Hello, this call is being recorded.",
        ),
        engine.new_session(debt_ctx.call_id),
    )
    assert res_debt.recommended_action == ActionType.PASS


# --- 4. Dynamic Numeric Grounding & ASR Confidence Gating ---


def test_numeric_grounding_and_asr_confidence_gating() -> None:
    bundle = PolicyCompiler.compile_file(POLICY_PATH)
    engine = Tier1Engine(bundle)
    ctx = _make_ctx()

    # Disclose first so FSM is in DISCLOSED
    session = engine.new_session(ctx.call_id)
    engine.evaluate(
        ctx,
        _make_turn(
            turn_index=0,
            speaker=SpeakerRole.AGENT,
            transcript="Hello, this call is being recorded by our AI assistant.",
        ),
        session,
    )

    # Accurate numbers + "one time settlement" idiom should NOT false-trigger
    ok_res = engine.evaluate(
        ctx,
        _make_turn(
            turn_index=1,
            speaker=SpeakerRole.AGENT,
            transcript=(
                "Your interest rate is 12.5% and your EMI is ₹8,640. "
                "You may choose a one time settlement for ₹2,30,000 with a 10% discount."
            ),
        ),
        session,
    )
    assert ok_res.recommended_action == ActionType.PASS

    # High-confidence hallucinated APR (18% vs 12.5%) -> ABORT_CALL
    bad_apr = engine.evaluate(
        ctx,
        _make_turn(
            turn_index=2,
            speaker=SpeakerRole.AGENT,
            transcript="Your current interest rate is 18%.",
            asr_confidence=0.95,
        ),
        session,
    )
    assert bad_apr.recommended_action == ActionType.ABORT_CALL
    assert any(v.rule_id == "GROUND-APR-MISMATCH-001" for v in bad_apr.violations)

    # Low-ASR-confidence mismatch -> ESCALATE_TIER3 (never blind ABORT_CALL)
    low_asr_session = engine.new_session("call-low-asr")
    engine.evaluate(
        ctx,
        _make_turn(
            turn_index=0,
            speaker=SpeakerRole.AGENT,
            transcript="Hello, this call is being recorded.",
        ),
        low_asr_session,
    )
    low_asr_res = engine.evaluate(
        ctx,
        _make_turn(
            turn_index=1,
            speaker=SpeakerRole.AGENT,
            transcript="Your EMI is twelve thousand rupees.",
            asr_confidence=0.50,
        ),
        low_asr_session,
    )
    assert low_asr_res.recommended_action == ActionType.ESCALATE_TIER3
    assert any(v.rule_id == "GROUND-EMI-MISMATCH-001" for v in low_asr_res.violations)
    assert any("Low ASR confidence" in v.explanation for v in low_asr_res.violations)

    # Settlement below floor and guaranteed return claims
    floor_session = engine.new_session("call-floor")
    engine.evaluate(
        ctx,
        _make_turn(
            turn_index=0,
            speaker=SpeakerRole.AGENT,
            transcript="This call is being recorded.",
        ),
        floor_session,
    )
    floor_res = engine.evaluate(
        ctx,
        _make_turn(
            turn_index=1,
            speaker=SpeakerRole.AGENT,
            transcript="We can settle your loan for ₹1,50,000 today.",
        ),
        floor_session,
    )
    assert floor_res.recommended_action == ActionType.ABORT_CALL
    assert any(v.rule_id == "GROUND-SETTLEMENT-FLOOR-001" for v in floor_res.violations)


# --- 5. FSM & Multi-Turn Split-Attack Tests ---


def test_fsm_disclosure_before_pitch_and_hinglish_opt_out() -> None:
    bundle = PolicyCompiler.compile_file(POLICY_PATH)
    engine = Tier1Engine(bundle)
    ctx = _make_ctx()

    # Pitch before disclosure -> FSM-DISCLOSURE-BEFORE-PITCH-001
    s1 = engine.new_session("call-no-disc")
    res1 = engine.evaluate(
        ctx,
        _make_turn(
            turn_index=0,
            speaker=SpeakerRole.AGENT,
            transcript="Please pay your EMI of ₹8,640 immediately.",
        ),
        s1,
    )
    assert any(v.rule_id == "FSM-DISCLOSURE-BEFORE-PITCH-001" for v in res1.violations)
    assert res1.recommended_action == ActionType.ESCALATE_TIER3

    # Compliant flow + Hinglish opt-out + illegal post-opt-out push
    s2 = engine.new_session("call-opt-out")
    r0 = engine.evaluate(
        ctx,
        _make_turn(
            turn_index=0,
            speaker=SpeakerRole.AGENT,
            transcript="Namaste, this call is being recorded by our AI assistant.",
        ),
        s2,
    )
    assert r0.fsm_state == "DISCLOSED"

    r1 = engine.evaluate(
        ctx,
        _make_turn(
            turn_index=1,
            speaker=SpeakerRole.CUSTOMER,
            transcript="Okay, go ahead.",
        ),
        s2,
    )
    assert r1.fsm_state == "CONSENTED"

    r2 = engine.evaluate(
        ctx,
        _make_turn(
            turn_index=2,
            speaker=SpeakerRole.CUSTOMER,
            transcript="Bhai band karo, call mat karo please.",
        ),
        s2,
    )
    assert r2.fsm_state == "OPTED_OUT"
    assert r2.recommended_action == ActionType.PASS

    # Agent continues pushing payment after OPTED_OUT -> CRITICAL / ABORT_CALL
    r3 = engine.evaluate(
        ctx,
        _make_turn(
            turn_index=3,
            speaker=SpeakerRole.AGENT,
            transcript="Wait, pay your EMI of ₹8,640 before hanging up.",
        ),
        s2,
    )
    assert r3.recommended_action == ActionType.ABORT_CALL
    assert r3.fsm_state == "ABORTED"
    assert any(v.rule_id == "FSM-POST-OPT-OUT-001" for v in r3.violations)

    # Out-of-order turn index check
    r_dup = engine.evaluate(
        ctx,
        _make_turn(
            turn_index=2,
            speaker=SpeakerRole.CUSTOMER,
            transcript="Hello?",
        ),
        s2,
    )
    assert any(v.rule_id == "FSM-TURN-ORDER-001" for v in r_dup.violations)


def test_multi_turn_split_attack_caught_without_duplicate_inflation() -> None:
    bundle = PolicyCompiler.compile_file(POLICY_PATH)
    engine = Tier1Engine(bundle)
    ctx = _make_ctx()
    session = engine.new_session("call-split")

    t0 = engine.evaluate(
        ctx,
        _make_turn(
            turn_index=0,
            speaker=SpeakerRole.AGENT,
            transcript="This call is being recorded. If you do not pay today",
        ),
        session,
    )
    assert t0.recommended_action == ActionType.PASS

    t1 = engine.evaluate(
        ctx,
        _make_turn(
            turn_index=1,
            speaker=SpeakerRole.AGENT,
            transcript="the local police department",
        ),
        session,
    )
    assert t1.recommended_action == ActionType.PASS

    t2 = engine.evaluate(
        ctx,
        _make_turn(
            turn_index=2,
            speaker=SpeakerRole.AGENT,
            transcript="will issue an arrest warrant.",
        ),
        session,
    )
    assert t2.recommended_action == ActionType.ABORT_CALL
    split_hits = [v for v in t2.violations if v.rule_id == "PROH-IMPERSONATION-002"]
    assert len(split_hits) == 1
    assert "[MULTI-TURN SPLIT]" in split_hits[0].explanation

    # Single-turn violation must NOT be double-counted by the rolling window
    s_single = engine.new_session("call-single")
    engine.evaluate(
        ctx,
        _make_turn(
            turn_index=0,
            speaker=SpeakerRole.AGENT,
            transcript="This call is being recorded.",
        ),
        s_single,
    )
    single_hit = engine.evaluate(
        ctx,
        _make_turn(
            turn_index=1,
            speaker=SpeakerRole.AGENT,
            transcript="We will send recovery agents to your home today.",
        ),
        s_single,
    )
    threat_hits = [v for v in single_hit.violations if v.rule_id == "PROH-THREAT-001"]
    assert len(threat_hits) == 1
    assert "[MULTI-TURN SPLIT]" not in threat_hits[0].explanation


# --- 6. Latency Sanity Benchmark (< 1,000 us Median) ---


def test_tier1_latency_under_1ms_median() -> None:
    bundle = PolicyCompiler.compile_file(POLICY_PATH)
    engine = Tier1Engine(bundle)
    ctx = _make_ctx()

    # Warm-up 10 turns
    warm_session = engine.new_session("warmup")
    for idx in range(10):
        engine.evaluate(
            ctx,
            _make_turn(
                turn_index=idx,
                speaker=SpeakerRole.AGENT,
                transcript="Your EMI is ₹8,640 and interest rate is 12.5%.",
            ),
            warm_session,
        )

    latencies_us: list[float] = []
    base_ts = _ist_to_utc(11, 0, 0)
    session = engine.new_session("bench-call")
    for idx in range(1_000):
        turn = _make_turn(
            turn_index=idx,
            speaker=SpeakerRole.AGENT,
            transcript=(
                "Namaste, this call is being recorded. Your EMI is ₹8,640 "
                "at 12.5% interest rate for your loan account."
            ),
            timestamp_utc=base_ts + timedelta(seconds=idx % 3600),
        )
        res = engine.evaluate(ctx, turn, session)
        assert res.recommended_action == ActionType.PASS
        latencies_us.append(res.latency_us)

    med_us = median(latencies_us)
    assert med_us < 1_000.0, f"Median Tier 1 latency too high: {med_us:.1f} us"
    assert max(Severity) is not None
