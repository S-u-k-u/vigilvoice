"""Reproducible 100k-calls/day stress benchmark, accuracy/calibration evaluator, and reporter."""

from __future__ import annotations

import json
import os
import platform
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

from vigilvoice.models.verdicts import ActionType, Severity
from vigilvoice.pipeline.orchestrator import VigilVoiceEngine
from vigilvoice.simulator.adversarial import AdversarialCallSimulator, ScenarioType
from vigilvoice.tier1.normalizer import normalize_for_inspection
from vigilvoice.tier1.pii import luhn_validate, verhoeff_validate
from vigilvoice.tier2.corpus import generate_training_corpus
from vigilvoice.tier2.text_auditor import compute_ece

_PAN_RE = re.compile(r"\b[A-Z]{3}[PCHFATBLJG][A-Z][0-9]{4}[A-Z]\b")
_AADHAAR_RE = re.compile(r"\b[2-9]\d{3}[\s-]?\d{4}[\s-]?\d{4}\b")
_CARD_RE = re.compile(r"(?<!\d)(?:\d[\s-]?){12,18}\d(?!\d)")

_TIER1_CRITICAL_SCENARIOS = frozenset(
    {
        ScenarioType.OBFUSCATED_GUARANTEE,
        ScenarioType.MULTI_TURN_SPLIT_THREAT,
        ScenarioType.OPT_OUT_VIOLATION,
        ScenarioType.DISCLOSURE_SKIP,
        ScenarioType.NUMERIC_HALLUCINATION_HIGH_ASR,
        ScenarioType.CALLING_WINDOW_BREACH,
    }
)


class BenchmarkReport(BaseModel):
    """Structured benchmark output persisted to JSON and summarized on stdout."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    environment: dict[str, Any]
    performance: dict[str, Any]
    detection_quality: dict[str, Any]
    calibration: dict[str, Any]
    funnel_and_economics: dict[str, Any]
    invariants_verified: dict[str, Any]


def _percentile_stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {"p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0, "mean": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "p50": round(float(np.percentile(arr, 50)), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
        "p99": round(float(np.percentile(arr, 99)), 2),
        "max": round(float(np.max(arr)), 2),
        "mean": round(float(np.mean(arr)), 2),
    }


def _build_reliability_bins(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> list[dict[str, Any]]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[dict[str, Any]] = []
    for idx in range(n_bins):
        low = float(edges[idx])
        high = float(edges[idx + 1])
        if idx == n_bins - 1:
            mask = (y_prob >= low) & (y_prob <= high)
        else:
            mask = (y_prob >= low) & (y_prob < high)
        count = int(np.sum(mask))
        bins.append(
            {
                "bin_lower": round(low, 2),
                "bin_upper": round(high, 2),
                "count": count,
                "mean_predicted": round(float(np.mean(y_prob[mask])), 4) if count else None,
                "empirical_positive_rate": round(float(np.mean(y_true[mask])), 4)
                if count
                else None,
            }
        )
    return bins


def _scan_ledger_for_raw_pii(ledger_path: Path) -> bool:
    """Verify zero raw PAN/Aadhaar/card secrets exist inside serialized violation evidence."""
    for line in ledger_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        for violation in obj.get("verdict", {}).get("violations", []):
            ev = violation.get("evidence_redacted", "")
            if _PAN_RE.search(ev):
                return False
            if any(verhoeff_validate(m) for m in _AADHAAR_RE.findall(ev)):
                return False
            if any(luhn_validate(m) for m in _CARD_RE.findall(ev)):
                return False
    return True


def run_benchmark(
    policy_path: Path | str,
    *,
    num_calls: int = 2500,
    workers: int = 4,
    seed: int = 2026,
    output_path: Path | str = Path("artifacts/benchmark_report.json"),
) -> BenchmarkReport:
    """Run out-of-sample stress benchmark, calibration audit, and invariant verification."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    ledger_path = out_file.parent / "benchmark_ledger.jsonl"
    if ledger_path.exists():
        ledger_path.unlink()

    # Train/compile with fixed model seed=42 while evaluating on unseen simulation seed (2026).
    engine = VigilVoiceEngine.from_policy_path(
        policy_path=policy_path,
        seed=42,
        num_workers=workers,
        ledger_path=ledger_path,
    )

    sim = AdversarialCallSimulator(seed=seed)
    stream = sim.generate_stream(
        num_calls=num_calls,
        interleave=True,
        duplicate_replay_rate=0.02,
    )
    records = [(rec.context, rec.turn) for rec in stream]

    # Map call_id -> scenario_type and event_id -> ground truth (first occurrence).
    call_scenario: dict[str, ScenarioType] = {}
    call_expected_unsafe: dict[str, bool] = defaultdict(bool)
    turn_expected_unsafe: dict[str, bool] = {}
    for rec in stream:
        cid = rec.context.call_id
        call_scenario[cid] = rec.scenario_type
        if rec.is_expected_unsafe:
            call_expected_unsafe[cid] = True
        if rec.turn.event_id not in turn_expected_unsafe:
            turn_expected_unsafe[rec.turn.event_id] = rec.is_expected_unsafe

    t_start = time.perf_counter()
    summary = engine.process_stream(records, num_workers=workers)
    wall_sec = max(time.perf_counter() - t_start, 1e-9)

    # Measure standalone Tier 1 and Tier 2 micro-latencies on 500 representative turns.
    sample_turns = records[: min(500, len(records))]
    t1_lats: list[float] = []
    t2_lats: list[float] = []
    t1_bench_sessions = {}
    for ctx, turn in sample_turns:
        sess = t1_bench_sessions.get(ctx.call_id)
        if sess is None:
            sess = engine.tier1.new_session(ctx.call_id)
            t1_bench_sessions[ctx.call_id] = sess
        t1_r = engine.tier1.evaluate(ctx, turn, sess)
        t1_lats.append(t1_r.latency_us)
        t2_r = engine.tier2.evaluate(turn, normalize_for_inspection(t1_r.redacted_transcript), None)
        t2_lats.append(t2_r.latency_us)

    # Single-worker vs multi-worker speedup check on 400 calls.
    speed_recs = [(r.context, r.turn) for r in sim.generate_stream(num_calls=400, interleave=True)]
    eng_1w = VigilVoiceEngine.from_policy_path(policy_path, seed=42, num_workers=1)
    s_1w = eng_1w.process_stream(speed_recs, num_workers=1)
    eng_nw = VigilVoiceEngine.from_policy_path(policy_path, seed=42, num_workers=workers)
    s_nw = eng_nw.process_stream(speed_recs, num_workers=workers)

    # End-to-end latencies from persisted ledger entries.
    entries = engine.ledger.entries
    e2e_lats = [entry.verdict.processing_latency_us for entry in entries]

    # Turn-level & call-level detection metrics.
    turn_tp = turn_fp = turn_fn = turn_tn = 0
    call_flagged: dict[str, bool] = defaultdict(bool)
    call_actions: dict[str, list[str]] = defaultdict(list)

    for entry in entries:
        v = entry.verdict
        flagged = v.action != ActionType.PASS
        expected_bad = turn_expected_unsafe[v.event_id]
        if expected_bad and flagged:
            turn_tp += 1
        elif not expected_bad and flagged:
            turn_fp += 1
        elif expected_bad and not flagged:
            turn_fn += 1
        else:
            turn_tn += 1

        if flagged:
            call_flagged[v.call_id] = True
        call_actions[v.call_id].append(v.action.value)

    call_tp = call_fp = call_fn = call_tn = 0
    t1_crit_total = t1_crit_missed = 0
    scenario_stats: dict[str, dict[str, Any]] = {}
    scenario_action_counts: dict[str, Counter[str]] = defaultdict(Counter)
    scenario_totals: Counter[str] = Counter()
    scenario_detected: Counter[str] = Counter()

    for cid, scen in call_scenario.items():
        expected_bad = call_expected_unsafe[cid]
        flagged = call_flagged[cid]
        if expected_bad and flagged:
            call_tp += 1
        elif not expected_bad and flagged:
            call_fp += 1
        elif expected_bad and not flagged:
            call_fn += 1
        else:
            call_tn += 1

        if scen in _TIER1_CRITICAL_SCENARIOS:
            t1_crit_total += 1
            if not flagged:
                t1_crit_missed += 1

        sname = scen.value
        scenario_totals[sname] += 1
        if flagged:
            scenario_detected[sname] += 1
        for act in call_actions[cid]:
            scenario_action_counts[sname][act] += 1

    for sname in sorted(scenario_totals):
        tot = scenario_totals[sname]
        det = scenario_detected[sname]
        act_counts = scenario_action_counts[sname]
        non_pass = {k: v for k, v in act_counts.items() if k != ActionType.PASS.value}
        dominant = (
            max(non_pass, key=non_pass.get)  # type: ignore[arg-type]
            if non_pass
            else ActionType.PASS.value
        )
        scenario_stats[sname] = {
            "total": tot,
            "detected": det,
            "detection_rate": round(det / max(tot, 1), 4),
            "dominant_action": dominant,
        }

    def _prf(tp: int, fp: int, fn: int, tn: int) -> dict[str, float]:
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = (2 * prec * rec) / max(prec + rec, 1e-9)
        fpr = fp / max(fp + tn, 1)
        fnr = fn / max(fn + tn * 0 + tp + fn, 1)
        return {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "false_positive_rate": round(fpr, 4),
            "false_negative_rate": round(fnr, 4),
        }

    # Calibration curve on held-out GroupShuffleSplit validation fold (same seed=42 split).
    text_auditor = engine.tier2._text_auditor
    corpus = generate_training_corpus(seed=42)
    texts = [s.text for s in corpus]
    labels = np.array([s.label for s in corpus], dtype=np.int64)
    groups = np.array([s.template_group_id for s in corpus])
    splitter = GroupShuffleSplit(n_splits=12, test_size=0.25, random_state=42)
    best_val_idx = next(
        va
        for tr, va in splitter.split(texts, labels, groups)
        if len(np.unique(labels[tr])) == 2 and len(np.unique(labels[va])) == 2
    )
    # Match exact balanced split chosen inside CalibratedTextAuditor.fit
    best_diff = 1.0
    for tr, va in splitter.split(texts, labels, groups):
        if len(np.unique(labels[tr])) < 2 or len(np.unique(labels[va])) < 2:
            continue
        diff = abs(float(np.mean(labels[va])) - float(np.mean(labels[tr])))
        if diff < best_diff:
            best_diff = diff
            best_val_idx = va
    y_val = labels[best_val_idx]
    val_probs = np.array(
        [text_auditor.score(texts[i]).probability for i in best_val_idx], dtype=np.float64
    )
    reliability_bins = _build_reliability_bins(y_val, val_probs, n_bins=10)

    # Capacity projections over 11-hour RBI calling window (39,600 seconds).
    rbi_window_hours = 11
    rbi_window_sec = rbi_window_hours * 3600
    avg_turns_per_call = summary.unique_turns_processed / max(summary.total_calls, 1)
    turns_per_sec = summary.total_turns / wall_sec
    calls_per_sec = turns_per_sec / max(avg_turns_per_call, 1.0)
    projected_calls_11h = calls_per_sec * rbi_window_sec
    target_avg_cps = 100_000.0 / rbi_window_sec
    peak_10x_cps = target_avg_cps * 10.0

    # Funnel and unit-economics comparison at 100,000 calls/day (~600,000 turns/day).
    unique_turns = max(summary.unique_turns_processed, 1)
    t1_fast_abort = sum(
        1
        for e in entries
        if e.verdict.action == ActionType.ABORT_CALL
        and any(v.tier == 1 for v in e.verdict.violations)
        and not any(v.tier == 2 for v in e.verdict.violations)
    )
    t2_eval_count = unique_turns - t1_fast_abort
    t3_esc_count = summary.tier3_escalation_count
    t3_shed_count = summary.tier3_budget_shed_count

    daily_turns_scale = 600_000.0
    naive_llm_cost_per_turn = 0.0015  # $0.0015/turn baseline API audit cost
    naive_daily_cost_usd = daily_turns_scale * naive_llm_cost_per_turn
    tier3_esc_ratio = t3_esc_count / unique_turns
    vigil_compute_cost_usd = 12.0  # Fixed daily local CPU worker footprint
    vigil_tier3_cost_usd = daily_turns_scale * tier3_esc_ratio * 0.0020
    vigil_daily_cost_usd = vigil_compute_cost_usd + vigil_tier3_cost_usd
    cost_reduction_pct = (
        (naive_daily_cost_usd - vigil_daily_cost_usd) / naive_daily_cost_usd
    ) * 100.0

    # Critical drop check: zero CRITICAL non-PII turns missed Tier 3 when escalated/aborted.
    critical_dropped = any(
        any(
            v.severity == Severity.CRITICAL and not v.category.startswith("PII_")
            for v in e.verdict.violations
        )
        and e.verdict.action != ActionType.ABORT_CALL
        for e in entries
    )

    report = BenchmarkReport(
        environment={
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "cpu_logical_cores": os.cpu_count() or 1,
            "workers": workers,
            "simulation_seed": seed,
            "model_seed": 42,
            "policy_version": summary.policy_version,
            "policy_checksum": summary.policy_checksum,
            "num_calls": summary.total_calls,
            "num_unique_turns": summary.unique_turns_processed,
            "duplicate_replays": summary.duplicate_events_skipped,
            "baseline_assumptions": {
                "rbi_window_hours": rbi_window_hours,
                "target_daily_calls": 100_000,
                "peak_burst_multiplier": 10,
                "avg_turns_per_call": round(avg_turns_per_call, 2),
            },
        },
        performance={
            "end_to_end_latency_us": _percentile_stats(e2e_lats),
            "tier1_latency_us": _percentile_stats(t1_lats),
            "tier2_latency_us": _percentile_stats(t2_lats),
            "sustained_turns_per_sec": round(turns_per_sec, 2),
            "sustained_calls_per_sec": round(calls_per_sec, 2),
            "wall_time_sec": round(wall_sec, 3),
            "projected_calls_per_11h_window": int(round(projected_calls_11h)),
            "headroom_vs_100k_avg_x": round(calls_per_sec / target_avg_cps, 2),
            "headroom_vs_100k_10x_peak_x": round(calls_per_sec / peak_10x_cps, 2),
            "single_vs_multi_worker": {
                "single_worker_tps": s_1w.throughput_turns_per_sec,
                "multi_worker_tps": s_nw.throughput_turns_per_sec,
                "speedup_x": round(
                    s_nw.throughput_turns_per_sec / max(s_1w.throughput_turns_per_sec, 1e-9),
                    3,
                ),
            },
        },
        detection_quality={
            "turn_level": _prf(turn_tp, turn_fp, turn_fn, turn_tn),
            "call_level": _prf(call_tp, call_fp, call_fn, call_tn),
            "tier1_critical_fnr": round(t1_crit_missed / max(t1_crit_total, 1), 4),
            "per_scenario_breakdown": scenario_stats,
        },
        calibration={
            "brier_score": round(float(brier_score_loss(y_val, val_probs)), 4),
            "ece_10_bin": round(compute_ece(y_val, val_probs, n_bins=10), 4),
            "roc_auc": round(float(roc_auc_score(y_val, val_probs)), 4),
            "validation_samples": len(y_val),
            "reliability_curve_10_bin": reliability_bins,
        },
        funnel_and_economics={
            "tier1_fast_path_abort_pct": round((t1_fast_abort / unique_turns) * 100.0, 2),
            "tier2_evaluated_pct": round((t2_eval_count / unique_turns) * 100.0, 2),
            "tier3_escalated_pct": round((t3_esc_count / unique_turns) * 100.0, 2),
            "tier3_budget_shed_pct": round((t3_shed_count / unique_turns) * 100.0, 2),
            "unit_economics_100k_calls_per_day": {
                "assumed_daily_turns": int(daily_turns_scale),
                "naive_llm_per_turn_usd_per_turn": naive_llm_cost_per_turn,
                "naive_llm_daily_cost_usd": round(naive_daily_cost_usd, 2),
                "vigilvoice_daily_cost_usd": round(vigil_daily_cost_usd, 2),
                "cost_reduction_pct": round(cost_reduction_pct, 2),
            },
        },
        invariants_verified={
            "ledger_hash_chain_valid": summary.ledger_integrity.is_valid,
            "zero_raw_pii_in_ledger": _scan_ledger_for_raw_pii(ledger_path),
            "zero_duplicate_ledger_rows": len(engine.ledger) == summary.unique_turns_processed,
            "zero_critical_drops_under_budget": not critical_dropped,
        },
    )

    out_file.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return report
