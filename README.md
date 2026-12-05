# VigilVoice — AI Voice Agent Safety & Invariant Verification

Production-grade, 100% offline compliance, invariant verification, and cryptographic auditing platform for regulated Indian BFSI AI voice agents operating at **100,000+ daily calls** scale (Yubi Engineering Campus Challenge — Problem 4).

## Architecture

```text
  Call Stream (JSONL / Simulator)
        │
        ▼
  Deterministic Sharding: zlib.crc32(call_id) % num_workers
        │
        ├──► Stage A (Lock-Free Concurrent Shards)
        │      ├──► Tier 1 Deterministic Kernel (< 0.25 ms)
        │      │      • Normalizer (NFKC, zero-width, homoglyphs, leetspeak, spaced chars)
        │      │      • PII Redactor (Verhoeff Aadhaar, Luhn Card, PAN entity, Mobile, OTP)
        │      │      • IANA Calling Window [08:00, 19:00) + TRAI DND + ContractTruth Grounding
        │      │      • Streaming CallFSM (disclosure-before-pitch, Hinglish opt-out, 3-turn split)
        │      │      └─[CRITICAL]──► Fast-Path Kill Switch (bypass Tier 2)
        │      └──► Tier 2 Calibrated ML + Telemetry (< 0.6 ms)
        │             • Word (1-2) + Char-wb (3-5) TF-IDF + Platt-Calibrated LogisticRegression
        │             • 6-Feature IsolationForest Behavioral Telemetry Anomaly Detector
        │             • Noisy-OR Risk Fusion + Low-ASR Confidence Escalation Gating
        │
        └──► Stage B (Deterministic Stream-Order Commit)
               ├──► Tier 3 Risk-Budgeted Router & Two-Level CircuitBreaker
               │      • Zero-Drop Critical Invariant (medium-risk shed cleanly under cap)
               │      • Call Kill-Switch + Tenant Rolling Breach Breaker
               └──► Tamper-Evident SHA-256 AuditLedger
                      • event_id Idempotency + Defense-in-Depth PII Scrubbing + JSONL Chain
```

## Quickstart (One-Command Execution < 3 min)

### Local Execution
```bash
# Install pinned dependencies
make install

# Run full pytest suite (45 tests incl. Hypothesis invariants) + 2,500-call benchmark + verify-ledger
make run
```

### Offline Deterministic Docker Build & Run
```bash
docker build -t vigilvoice:latest .
docker run --rm vigilvoice:latest
```
Default `CMD` runs `python -m vigilvoice.cli evaluate`, verifying all unit/property/UI tests, executing the 2,500-call out-of-sample benchmark, validating `artifacts/ledger.jsonl` SHA-256 chain integrity, and exiting `0` cleanly.

## Out-of-Sample Evaluation CLI

Run VigilVoice against any external unseen JSONL stream (`{"context": ..., "turn": ...}` per line) with malformed-record quarantine:

```bash
python -m vigilvoice.cli run \
  --input path/to/unseen_calls.jsonl \
  --policy policies/india_bfsi_v1.yaml \
  --workers 4 \
  --output-dir artifacts
```

Additional CLI commands:
- `python -m vigilvoice.cli simulate --calls 200 --seed 42 --output sample_data/sample_calls.jsonl`
- `python -m vigilvoice.cli benchmark --calls 2500 --workers 4 --seed 2026 --output artifacts/benchmark_report.json`
- `python -m vigilvoice.cli verify-ledger --ledger artifacts/ledger.jsonl`

## Live Monochrome Operations & Defense Dashboard

Start the 100% offline FastAPI dashboard (zero external CDNs):

```bash
# Local
make ui
# or via Docker
docker run --rm -p 8000:8000 vigilvoice:latest uvicorn vigilvoice.ui.app:app --host 0.0.0.0 --port 8000
```

Open `http://127.0.0.1:8000` to inspect fleet benchmark telemetry, test live adversarial turns (`POST /api/audit-turn`), verify the SHA-256 audit ledger (`GET /api/ledger/verify`), and inspect the active YAML policy.

### Console Screenshots & Benchmark Snapshot

| Metric (4-core sample evaluation) | Observed Result |
| --- | --- |
| Throughput | `1,451.96 turns/sec` |
| Latency (`p50 / p95 / p99`) | `446.3 / 783.3 / 47,309.8 µs` |
| Fleet Headroom (`100k/day` / `10x` burst) | `203.57x` / `20.36x` |
| Call-Level F1 / Tier-1 Critical FNR | `0.9895` / `0.0000` |

**Fleet Telemetry, Adversarial Sandbox & Loaded YAML Policy (`india-bfsi-voice-safety` v1.0.0):**

![VigilVoice Operations Console Overview](docs/screenshots/ops-console-overview.png)

**Live Turn Auditing (`ABORT_CALL` on obfuscated Tier-1 guarantee & `REDACT_AND_LOG` on Verhoeff Aadhaar leak) with Tamper-Evident SHA-256 Hash-Chain Ledger:**

![VigilVoice Live Audit & SHA-256 Ledger](docs/screenshots/ops-console-live-audit.png)

## Repository Structure

```text
vigilvoice/
├── Dockerfile
├── docs/
│   └── screenshots/
├── Makefile
├── README.md
├── SUBMISSION.md
├── pyproject.toml
├── requirements.txt
├── policies/
│   └── india_bfsi_v1.yaml
├── src/vigilvoice/
│   ├── config.py
│   ├── cli.py
│   ├── models/        # events.py, policy.py, verdicts.py
│   ├── policy/        # compiler.py
│   ├── tier1/         # normalizer.py, pii.py, grounding.py, fsm.py, engine.py
│   ├── tier2/         # corpus.py, text_auditor.py, telemetry_auditor.py, engine.py
│   ├── tier3/         # router.py
│   ├── ledger/        # audit_ledger.py
│   ├── pipeline/      # orchestrator.py
│   ├── simulator/     # adversarial.py
│   ├── io/            # jsonl_io.py
│   ├── benchmark/     # runner.py
│   └── ui/            # app.py
└── tests/
    ├── test_sprint1_contracts.py
    ├── test_sprint2_tier1.py
    ├── test_sprint3_tier2_tier3_ledger.py
    ├── test_sprint4_pipeline_simulator.py
    ├── test_sprint5_invariants.py
    └── test_sprint6_ui_and_e2e.py
```
