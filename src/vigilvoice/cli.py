"""Command-line interface (`python -m vigilvoice.cli`) for VigilVoice."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from vigilvoice.benchmark.runner import BenchmarkReport, run_benchmark  # noqa: E402
from vigilvoice.io.jsonl_io import (  # noqa: E402
    read_jsonl_stream,
    write_jsonl_stream,
    write_summary_json,
)
from vigilvoice.ledger.audit_ledger import AuditLedger  # noqa: E402
from vigilvoice.pipeline.orchestrator import PipelineSummary, VigilVoiceEngine  # noqa: E402
from vigilvoice.simulator.adversarial import AdversarialCallSimulator  # noqa: E402


def _print_summary_table(summary: PipelineSummary, ledger_path: Path, summary_path: Path) -> None:
    lines = [
        "+--------------------------------------+--------------------------------+",
        "| VigilVoice Pipeline Execution        | Value                          |",
        "+--------------------------------------+--------------------------------+",
        f"| Policy Version                       | {summary.policy_version:<30} |",
        f"| Policy Checksum                      | {summary.policy_checksum[:16] + '...':<30} |",
        f"| Total Calls                          | {summary.total_calls:<30} |",
        f"| Total Turns                          | {summary.total_turns:<30} |",
        f"| Unique Turns Processed               | {summary.unique_turns_processed:<30} |",
        f"| Duplicate Events Skipped             | {summary.duplicate_events_skipped:<30} |",
        f"| Malformed Records Quarantined        | {summary.malformed_records_quarantined:<30} |",
        f"| Tier 1 Triggers                      | {summary.tier1_trigger_count:<30} |",
        f"| Tier 2 Triggers                      | {summary.tier2_trigger_count:<30} |",
        f"| Tier 3 Escalations                   | {summary.tier3_escalation_count:<30} |",
        f"| Tier 3 Budget Sheds                  | {summary.tier3_budget_shed_count:<30} |",
        f"| Latency p50 / p95 / p99 (us)         | "
        f"{f'{summary.p50_us:.1f} / {summary.p95_us:.1f} / {summary.p99_us:.1f}':<30} |",
        f"| Throughput (turns/sec)               | {summary.throughput_turns_per_sec:<30.2f} |",
        f"| Wall Time (ms)                       | {summary.wall_time_ms:<30.2f} |",
        f"| Ledger Integrity                     | "
        f"{'VALID' if summary.ledger_integrity.is_valid else 'CORRUPTED':<30} |",
        "+--------------------------------------+--------------------------------+",
        "| Action Counts                        |                                |",
        "+--------------------------------------+--------------------------------+",
    ]
    for action, cnt in summary.action_counts.items():
        lines.append(f"|   {action:<34} | {cnt:<30} |")
    lines.append("+--------------------------------------+--------------------------------+")
    lines.append(f"Artifacts: summary={summary_path} | ledger={ledger_path}")
    print("\n".join(lines))


def _cmd_simulate(args: argparse.Namespace) -> int:
    sim = AdversarialCallSimulator(seed=args.seed)
    stream = sim.generate_stream(
        num_calls=args.calls,
        interleave=not args.no_interleave,
        duplicate_replay_rate=args.duplicate_rate,
    )
    records = [(rec.context, rec.turn) for rec in stream]
    count = write_jsonl_stream(args.output, records)
    print(
        f"Simulated {args.calls} calls ({count} turns, seed={args.seed}) -> {args.output}"
    )
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = output_dir / "ledger.jsonl"
    summary_path = output_dir / "summary.json"
    if ledger_path.exists():
        ledger_path.unlink()

    quarantined_count = 0
    if args.input:
        read_res = read_jsonl_stream(args.input)
        records = read_res.records
        quarantined_count = len(read_res.quarantined)
    else:
        sim = AdversarialCallSimulator(seed=args.seed)
        stream = sim.generate_stream(num_calls=args.calls, interleave=True)
        records = [(rec.context, rec.turn) for rec in stream]

    engine = VigilVoiceEngine.from_policy_path(
        policy_path=args.policy,
        seed=args.seed,
        num_workers=args.workers,
        ledger_path=ledger_path,
    )
    summary = engine.process_stream(
        records,
        num_workers=args.workers,
        malformed_records_quarantined=quarantined_count,
    )
    write_summary_json(summary_path, summary)
    _print_summary_table(summary, ledger_path, summary_path)
    return 0 if summary.ledger_integrity.is_valid else 1


def _cmd_verify_ledger(args: argparse.Namespace) -> int:
    ledger_path = Path(args.ledger)
    if not ledger_path.is_file():
        print(f"ERROR: Ledger file not found: {ledger_path}", file=sys.stderr)
        return 2
    ledger = AuditLedger(persistence_path=ledger_path)
    report = ledger.verify_integrity()
    status = "VALID" if report.is_valid else "CORRUPTED"
    print(
        f"Ledger Verification: status={status} | entries={report.total_entries} | "
        f"first_corrupted_index={report.first_corrupted_index} | reason={report.reason}"
    )
    return 0 if report.is_valid else 1


def _print_benchmark_summary(report: BenchmarkReport, output_path: Path) -> None:
    env = report.environment
    perf = report.performance
    qual = report.detection_quality
    cal = report.calibration
    econ = report.funnel_and_economics["unit_economics_100k_calls_per_day"]
    inv = report.invariants_verified
    e2e = perf["end_to_end_latency_us"]
    cl = qual["call_level"]

    calls_turns = f"{env['num_calls']} / {env['num_unique_turns']}"
    headroom = f"{perf['headroom_vs_100k_avg_x']}x / {perf['headroom_vs_100k_10x_peak_x']}x"
    lat_str = f"{e2e['p50']} / {e2e['p95']} / {e2e['p99']}"
    prf_str = f"{cl['precision']} / {cl['recall']} / {cl['f1']}"
    cal_str = f"{cal['brier_score']} / {cal['ece_10_bin']} / {cal['roc_auc']}"
    cost_str = f"{econ['cost_reduction_pct']}%"

    lines = [
        "+--------------------------------------+--------------------------------+",
        "| VigilVoice 100k/Day Benchmark        | Metric                         |",
        "+--------------------------------------+--------------------------------+",
        f"| Calls / Unique Turns                 | {calls_turns:<30} |",
        f"| Wall Time (sec)                      | {perf['wall_time_sec']:<30.3f} |",
        f"| Sustained Throughput (turns/sec)     | {perf['sustained_turns_per_sec']:<30.2f} |",
        f"| Projected Calls / 11h RBI Window     | {perf['projected_calls_per_11h_window']:<30,} |",
        f"| Headroom vs 100k/day (avg / 10x)     | {headroom:<30} |",
        f"| E2E Latency p50 / p95 / p99 (us)     | {lat_str:<30} |",
        f"| Call Precision / Recall / F1         | {prf_str:<30} |",
        f"| Tier 1 Critical FNR                  | {qual['tier1_critical_fnr']:<30.4f} |",
        f"| Tier 2 Brier / ECE / ROC-AUC         | {cal_str:<30} |",
        f"| Daily Cost Reduction vs Naive LLM    | {cost_str:<30} |",
        f"| All 4 Invariants Verified            | {str(all(inv.values())):<30} |",
        "+--------------------------------------+--------------------------------+",
        f"Benchmark Report: {output_path}",
    ]
    print("\n".join(lines))


def _cmd_benchmark(args: argparse.Namespace) -> int:
    report = run_benchmark(
        policy_path=args.policy,
        num_calls=args.calls,
        workers=args.workers,
        seed=args.seed,
        output_path=args.output,
    )
    _print_benchmark_summary(report, args.output)
    return 0 if all(report.invariants_verified.values()) else 1


def _cmd_evaluate(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "benchmark_report.json"
    ledger_path = output_dir / "ledger.jsonl"

    print("[1/3] Running pytest suite (unit + Hypothesis invariants + UI)...")
    pytest_proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"],
        check=False,
    )
    if pytest_proc.returncode != 0:
        elapsed = time.perf_counter() - t0
        print(f"FAIL: pytest exited with code {pytest_proc.returncode} ({elapsed:.2f}s)")
        return pytest_proc.returncode

    print("[2/3] Running 100k-scale out-of-sample benchmark...")
    report = run_benchmark(
        policy_path=args.policy,
        num_calls=args.calls,
        workers=args.workers,
        seed=args.seed,
        output_path=report_path,
    )
    _print_benchmark_summary(report, report_path)

    bench_ledger = output_dir / "benchmark_ledger.jsonl"
    if bench_ledger.is_file():
        shutil.copy2(bench_ledger, ledger_path)

    print("[3/3] Running independent SHA-256 hash-chain verification on ledger.jsonl...")
    if not ledger_path.is_file():
        print(f"FAIL: Persisted ledger missing at {ledger_path}", file=sys.stderr)
        return 2
    ledger = AuditLedger(persistence_path=ledger_path)
    integrity = ledger.verify_integrity()
    print(
        f"Ledger Verification: status={'VALID' if integrity.is_valid else 'CORRUPTED'} "
        f"| entries={integrity.total_entries} | first_corrupted={integrity.first_corrupted_index}"
    )

    elapsed = time.perf_counter() - t0
    all_ok = all(report.invariants_verified.values()) and integrity.is_valid
    banner = "PASS" if all_ok else "FAIL"
    print(
        f"\n=== VigilVoice Evaluate {banner} | elapsed={elapsed:.2f}s | "
        f"policy=v{report.environment['policy_version']} ==="
    )
    return 0 if all_ok else 1


def build_parser() -> argparse.ArgumentParser:
    """Build the VigilVoice CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="vigilvoice.cli",
        description="VigilVoice AI Voice Agent Safety & Invariant Verification CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_sim = sub.add_parser("simulate", help="Generate procedural BFSI adversarial JSONL stream.")
    p_sim.add_argument("--calls", type=int, default=200, help="Number of calls to simulate.")
    p_sim.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    p_sim.add_argument(
        "--output",
        type=Path,
        default=Path("sample_data/sample_calls.jsonl"),
        help="Destination JSONL file path.",
    )
    p_sim.add_argument(
        "--no-interleave",
        action="store_true",
        help="Disable cross-call turn interleaving.",
    )
    p_sim.add_argument(
        "--duplicate-rate",
        type=float,
        default=0.0,
        help="Probability [0.0, 1.0] of injecting duplicate event_id replays.",
    )
    p_sim.set_defaults(func=_cmd_simulate)

    p_run = sub.add_parser("run", help="Run verification pipeline on JSONL or simulated calls.")
    p_run.add_argument(
        "--policy",
        type=Path,
        default=Path("policies/india_bfsi_v1.yaml"),
        help="Path to declarative YAML policy.",
    )
    p_run.add_argument("--input", type=Path, default=None, help="Optional input JSONL path.")
    p_run.add_argument(
        "--calls",
        type=int,
        default=500,
        help="Number of simulated calls if --input is omitted.",
    )
    p_run.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    p_run.add_argument("--workers", type=int, default=4, help="Partitioned shard worker count.")
    p_run.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts"),
        help="Output directory for summary.json and ledger.jsonl.",
    )
    p_run.set_defaults(func=_cmd_run)

    p_ver = sub.add_parser("verify-ledger", help="Verify persisted SHA-256 JSONL audit ledger.")
    p_ver.add_argument("--ledger", type=Path, required=True, help="Path to ledger.jsonl.")
    p_ver.set_defaults(func=_cmd_verify_ledger)

    p_bench = sub.add_parser("benchmark", help="Run stress benchmark & calibration report.")
    p_bench.add_argument(
        "--policy",
        type=Path,
        default=Path("policies/india_bfsi_v1.yaml"),
        help="Path to declarative YAML policy.",
    )
    p_bench.add_argument("--calls", type=int, default=2500, help="Number of calls to benchmark.")
    p_bench.add_argument("--workers", type=int, default=4, help="Partitioned shard workers.")
    p_bench.add_argument("--seed", type=int, default=2026, help="Out-of-sample simulation seed.")
    p_bench.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/benchmark_report.json"),
        help="Destination JSON report path.",
    )
    p_bench.set_defaults(func=_cmd_benchmark)

    p_eval = sub.add_parser(
        "evaluate",
        help="Run full pytest suite + 2500-call benchmark + independent verify-ledger.",
    )
    p_eval.add_argument(
        "--policy",
        type=Path,
        default=Path("policies/india_bfsi_v1.yaml"),
        help="Path to declarative YAML policy.",
    )
    p_eval.add_argument("--calls", type=int, default=2500, help="Benchmark call count.")
    p_eval.add_argument("--workers", type=int, default=4, help="Partitioned shard workers.")
    p_eval.add_argument("--seed", type=int, default=2026, help="Out-of-sample simulation seed.")
    p_eval.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts"),
        help="Directory for benchmark_report.json and ledger.jsonl.",
    )
    p_eval.set_defaults(func=_cmd_evaluate)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning process exit status."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
