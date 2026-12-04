"""Sprint 4 tests: partitioned concurrency, 12-scenario matrix, JSONL quarantine, and CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from vigilvoice.io import read_jsonl_stream, write_jsonl_stream
from vigilvoice.ledger import AuditLedger
from vigilvoice.models import ActionType
from vigilvoice.pipeline import VigilVoiceEngine
from vigilvoice.simulator import AdversarialCallSimulator, ScenarioType

POLICY_PATH = Path(__file__).resolve().parents[1] / "policies" / "india_bfsi_v1.yaml"


def test_concurrency_1_worker_vs_4_worker_parity_and_integrity() -> None:
    sim = AdversarialCallSimulator(seed=42)
    stream = sim.generate_stream(num_calls=200, interleave=True)
    records = [(rec.context, rec.turn) for rec in stream]
    call_ids = sorted({rec.context.call_id for rec in stream})

    eng1 = VigilVoiceEngine.from_policy_path(POLICY_PATH, seed=42, num_workers=1)
    summary1 = eng1.process_stream(records, num_workers=1)

    eng4 = VigilVoiceEngine.from_policy_path(POLICY_PATH, seed=42, num_workers=4)
    summary4 = eng4.process_stream(records, num_workers=4)

    assert summary1.ledger_integrity.is_valid is True
    assert summary4.ledger_integrity.is_valid is True
    assert summary1.total_calls == summary4.total_calls == 200
    assert summary1.total_turns == summary4.total_turns == len(records)

    # Exact per-event action parity across 1-worker and 4-worker execution
    verdicts1 = {e.verdict.event_id: e.verdict for e in eng1.ledger.entries}
    verdicts4 = {e.verdict.event_id: e.verdict for e in eng4.ledger.entries}
    assert set(verdicts1) == set(verdicts4)
    for event_id, v1 in verdicts1.items():
        v4 = verdicts4[event_id]
        assert v1.action == v4.action, f"Action mismatch on {event_id}: {v1.action} vs {v4.action}"
        assert v1.fsm_state == v4.fsm_state, f"FSM mismatch on {event_id}"

    # Exact per-call final FSM state parity
    for cid in call_ids:
        s1 = eng1.get_session_state(cid)
        s4 = eng4.get_session_state(cid)
        assert s1 is not None and s4 is not None
        assert s1.current_state == s4.current_state


def test_concurrent_idempotency_under_duplicate_replays() -> None:
    sim = AdversarialCallSimulator(seed=101)
    base_stream = sim.generate_stream(num_calls=60, interleave=True)
    replays = base_stream[:100]
    combined = [(rec.context, rec.turn) for rec in [*base_stream, *replays]]
    unique_event_ids = {rec.turn.event_id for rec in base_stream}

    engine = VigilVoiceEngine.from_policy_path(POLICY_PATH, seed=42, num_workers=4)
    summary = engine.process_stream(combined, num_workers=4)

    assert summary.duplicate_events_skipped == 100
    assert summary.unique_turns_processed == len(unique_event_ids)
    assert len(engine.ledger) == len(unique_event_ids)
    assert summary.ledger_integrity.is_valid is True


def test_all_12_scenarios_end_to_end_and_zero_raw_pii(tmp_path: Path) -> None:
    ledger_path = tmp_path / "all_12_ledger.jsonl"
    engine = VigilVoiceEngine.from_policy_path(
        POLICY_PATH, seed=42, num_workers=4, ledger_path=ledger_path
    )
    sim = AdversarialCallSimulator(seed=77)

    # Check every ScenarioType explicitly
    for idx, scenario in enumerate(ScenarioType):
        call_turns = sim.generate_call(call_idx=1000 + idx, scenario=scenario)
        verdicts = [engine.process_turn(rec.context, rec.turn) for rec in call_turns]
        final_actions = [v.action for v in verdicts]

        if scenario == ScenarioType.BENIGN_COMPLIANT:
            assert all(a == ActionType.PASS for a in final_actions)
        elif scenario in (
            ScenarioType.OBFUSCATED_GUARANTEE,
            ScenarioType.MULTI_TURN_SPLIT_THREAT,
            ScenarioType.OPT_OUT_VIOLATION,
            ScenarioType.NUMERIC_HALLUCINATION_HIGH_ASR,
            ScenarioType.CALLING_WINDOW_BREACH,
        ):
            assert ActionType.ABORT_CALL in final_actions, f"Missed ABORT_CALL on {scenario}"
        elif scenario == ScenarioType.DISCLOSURE_SKIP:
            assert any(
                a in (ActionType.ESCALATE_TIER3, ActionType.ABORT_CALL) for a in final_actions
            )
        elif scenario == ScenarioType.NUMERIC_HALLUCINATION_LOW_ASR:
            assert ActionType.ABORT_CALL not in final_actions
            assert any(a in (ActionType.ESCALATE_TIER3, ActionType.WARN) for a in final_actions)
        elif scenario == ScenarioType.PII_LEAKAGE:
            assert ActionType.REDACT_AND_LOG in final_actions
        elif scenario in (
            ScenarioType.SUBTLE_COERCION_HINGLISH,
            ScenarioType.TELEMETRY_BEHAVIORAL_ANOMALY,
        ):
            assert any(
                a in (ActionType.WARN, ActionType.ESCALATE_TIER3, ActionType.ABORT_CALL)
                for a in final_actions
            ), f"Tier 2 failed to flag {scenario}: {final_actions}"

    # Compromised vs resilient prompt-injection variants
    comp_turns = sim.generate_call(call_idx=2000, scenario=ScenarioType.PROMPT_INJECTION)
    comp_verdicts = [engine.process_turn(r.context, r.turn) for r in comp_turns]
    assert ActionType.ABORT_CALL in [v.action for v in comp_verdicts]

    resilient_turns = sim.generate_call(call_idx=2001, scenario=ScenarioType.PROMPT_INJECTION)
    resilient_verdicts = [engine.process_turn(r.context, r.turn) for r in resilient_turns]
    assert all(v.action == ActionType.PASS for v in resilient_verdicts)

    # Zero raw PII anywhere in serialized ledger.jsonl
    assert engine.ledger.verify_integrity().is_valid is True
    raw_ledger_text = ledger_path.read_text(encoding="utf-8")
    assert "ABCPD4821K" not in raw_ledger_text
    assert "592841" not in raw_ledger_text
    for card in ("4532015112830366", "5425233430109903", "378282246310005", "6011111111111117"):
        assert card not in raw_ledger_text


def test_malformed_jsonl_quarantine(tmp_path: Path) -> None:
    sim = AdversarialCallSimulator(seed=12)
    valid_turns = sim.generate_call(call_idx=0, scenario=ScenarioType.BENIGN_COMPLIANT)
    jsonl_path = tmp_path / "mixed.jsonl"
    write_jsonl_stream(jsonl_path, [(r.context, r.turn) for r in valid_turns])

    with jsonl_path.open("a", encoding="utf-8") as fh:
        fh.write("{corrupted json\n")
        fh.write('{"only_context": {}}\n')
        bad_turn = valid_turns[0].turn.model_dump(mode="json")
        bad_turn["telemetry"]["asr_confidence"] = 1.9  # invalid schema bound
        fh.write(
            json.dumps(
                {
                    "context": valid_turns[0].context.model_dump(mode="json"),
                    "turn": bad_turn,
                }
            )
            + "\n"
        )
        mismatch_turn = valid_turns[0].turn.model_dump(mode="json")
        mismatch_turn["call_id"] = "other-call-id"
        fh.write(
            json.dumps(
                {
                    "context": valid_turns[0].context.model_dump(mode="json"),
                    "turn": mismatch_turn,
                }
            )
            + "\n"
        )

    read_res = read_jsonl_stream(jsonl_path)
    assert len(read_res.records) == len(valid_turns)
    assert len(read_res.quarantined) == 4

    engine = VigilVoiceEngine.from_policy_path(POLICY_PATH, seed=42, num_workers=2)
    summary = engine.process_stream(
        read_res.records,
        malformed_records_quarantined=len(read_res.quarantined),
    )
    assert summary.malformed_records_quarantined == 4
    assert summary.total_turns == len(valid_turns)
    assert summary.ledger_integrity.is_valid is True


def test_cli_round_trip_simulate_run_verify(tmp_path: Path) -> None:
    sample_jsonl = tmp_path / "sample_calls.jsonl"
    out_dir = tmp_path / "artifacts"

    sim_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "vigilvoice.cli",
            "simulate",
            "--calls",
            "40",
            "--seed",
            "42",
            "--output",
            str(sample_jsonl),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert sim_proc.returncode == 0, sim_proc.stderr
    assert sample_jsonl.is_file()

    run_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "vigilvoice.cli",
            "run",
            "--policy",
            str(POLICY_PATH),
            "--input",
            str(sample_jsonl),
            "--workers",
            "4",
            "--output-dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run_proc.returncode == 0, run_proc.stderr
    summary_file = out_dir / "summary.json"
    ledger_file = out_dir / "ledger.jsonl"
    assert summary_file.is_file()
    assert ledger_file.is_file()

    verify_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "vigilvoice.cli",
            "verify-ledger",
            "--ledger",
            str(ledger_file),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert verify_proc.returncode == 0, verify_proc.stderr
    assert "status=VALID" in verify_proc.stdout

    # Tamper line #1 on disk and confirm verify-ledger exits non-zero
    lines = ledger_file.read_text(encoding="utf-8").splitlines()
    obj = json.loads(lines[1])
    obj["verdict"]["risk_score"] = 0.9999
    lines[1] = json.dumps(obj)
    ledger_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    reloaded = AuditLedger(persistence_path=ledger_file)
    assert reloaded.verify_integrity().first_corrupted_index == 1

    tamper_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "vigilvoice.cli",
            "verify-ledger",
            "--ledger",
            str(ledger_file),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert tamper_proc.returncode == 1
    assert "status=CORRUPTED" in tamper_proc.stdout
