**Submission Header:** Problem 4 - AI Voice Agent Safety & Invariant Verification  
**Candidate Name:** Sukumaran Sakthevelan  
**Institution & Roll Identifier:** Vellore Institute of Technology (VIT), Chennai | 23BCE1876  
**GitHub Repository Link:** https://github.com/S-u-k-u/vigilvoice  
**Target Commit Hash:** Frozen commit SHA submitted via campus coordinator form

## 1. Problem Definition
Regulated Indian BFSI AI voice agents at 100,000+ daily calls face strict RBI calling hours (`08:00–19:00` IST), TRAI DND mandates, SEBI return bans, and DPDP PII rules. Sending every turn (~600,000 turns/day) to a frontier LLM breaches sub-50ms kill-switch SLAs, costs ~$900/day, and introduces numeric hallucinations. VigilVoice solves this offline via deterministic policy compilation, sub-millisecond invariant kernels, calibrated ML scoring, and cryptographic auditability.

## 2. Solution Approach with Usecase
Compliance teams define rules in `policies/india_bfsi_v1.yaml`, compiled at startup into an immutable `PolicyBundle` bound to a SHA-256 `policy_checksum`. During live collection, origination, or advisory calls, partitioned shards evaluate each turn: (1) Tier 1 scrubs Aadhaar/PAN/cards/OTPs and aborts hard regulatory breaches immediately; (2) Tier 2 flags subtle Hinglish coercion and acoustic anomalies; (3) Tier 3 adjudicates ambiguous/low-ASR turns under a 5% non-critical escalation budget (+ zero-drop critical bypass); (4) `AuditLedger` commits a redacted, hash-chained `TurnVerdict`. We chose a 3-tier CPU funnel over LLM-per-turn auditing for 0% critical miss rate and predictable latency.

## 3. User Interface Design
The offline monochrome FastAPI Operations Console (`GET /`, zero external CDNs) provides four high-contrast panels: (1) **Fleet Safety & Benchmark Telemetry** showing throughput, latencies, headroom, Critical FNR, Brier/ECE, and ledger validity; (2) **Live Adversarial Turn Sandbox** (`POST /api/audit-turn`) with attack presets (obfuscated guarantee, Hinglish opt-out, low-ASR APR mismatch, Verhoeff Aadhaar leak, subtle coercion) returning redacted verdicts and microsecond latencies; (3) **Tamper-Evident Audit Ledger Inspector** (`GET /api/ledger`, `/api/ledger/verify`) showing `prev_hash -> entry_hash` chains; and (4) **Active Policy-as-Code Spec** (`GET /api/policy`).

## 4. System Architecture & Technical Approach
`VigilVoiceEngine` shards streams via `zlib.crc32(call_id) % workers`. **Tier 1** runs NFKC/zero-width/homoglyph/leetspeak normalization, spoken-number extraction, Verhoeff Aadhaar and Luhn card validation, cached `ZoneInfo` calling-window checks, clause-scoped `ContractTruth` numeric grounding with ASR gating (`<0.72` escalates to Tier 3), and a 7-state `CallFSM` with a 3-turn window for split threats. **Tier 2** fuses word (1–2) + `char_wb` (3–5) TF-IDF + Platt-calibrated `LogisticRegression` (`GroupShuffleSplit` validation) with a 6-feature `IsolationForest` via `1 - (1 - p_text)(1 - 0.6 * p_tel)`. **Tier 3** pairs a sliding-window budget router (`BUDGET_SHED_WARN` on overflow) with a two-level `CircuitBreaker` and SHA-256 `AuditLedger`.

## 5. Invariants, Concurrency & Edge Conditions
Eight Hypothesis property suites (`test_sprint5_invariants.py`) fuzz: (1) zero raw Aadhaar/PAN/card/mobile secrets in verdicts or ledger JSON; (2) exact `[08:00, 19:00)` IANA boundaries; (3) `[0, 1]` bounded risk and `CRITICAL -> ABORT_CALL` monotonicity; (4) `ContractTruth` tolerance parity and low-ASR `ESCALATE_TIER3` routing; (5) disclosure-before-pitch and irreversible post-opt-out `ABORT_CALL` + `CircuitBreaker` lock; (6) 1-worker vs 4-worker `action`/`fsm_state`/`rule_id` parity under 10–30% duplicate `event_id` replays; (7) zero `CRITICAL` drops under 2% Tier 3 saturation; and (8) exact `first_corrupted_index == k` hash-chain tamper detection.

## 6. Empirical Benchmarks & Performance Metrics
Measured via `python -m vigilvoice.cli benchmark --calls 2500 --workers 4 --seed 2026` on Python 3.12.3 (Windows 11, 12 cores; model seed `42`, unseen simulation seed `2026`, 11h RBI window, 100k/day target, 10x burst, 2.82 turns/call; `artifacts/benchmark_report.json`):

- **Scale & Latency:** `2,500` calls (`7,061` unique turns, `135` replays) ran in `5.341 s` at `1,347.41 turns/sec` (`477.06 calls/sec`), projecting `18,891,594` calls/11h (**188.92x** avg / **18.89x** 10x-peak headroom). End-to-end latency: `p50=1,885.0 µs`, `p95=2,766.2 µs`, `p99=3,181.34 µs` (Tier 1 `p50=109.7 µs`; Tier 2 `p50=291.55 µs`).
- **Detection & Calibration:** Call-level `Precision=0.9792`, `Recall=1.0000`, `F1=0.9895` (`FPR=0.0076`, `Tier 1 Critical FNR=0.0000`). Held-out group-disjoint calibration (330 samples): `Brier=0.0797`, `ECE=0.0968`, `ROC-AUC=0.9746`.
- **Economics & Invariants:** `3.94%` Tier 1 fast-aborts, `7.45%` Tier 3 escalations (5% non-critical cap + critical bypasses), `1.59%` budget-shed; **88.73% daily cost reduction** at 600k turns/day (`$900.00` naive LLM vs `$101.39` VigilVoice). All 4 post-run ledger/PII/critical-drop invariants passed.

## 7. Trade-Off Analysis & Scalability Limits
We traded transformer embeddings for cached TF-IDF + Platt LogisticRegression (`0.36 s` startup, `<0.6 ms` `p95`) to run 100% offline on CPU; zero-overlap paraphrases escalate to Tier 3. At 10x scale (**1,000,000 calls/day**), the Python GIL, Stage B sequential ledger lock, and JSONL disk append become the bottleneck. Scaling requires Kafka topics partitioned by `crc32(call_id)`, stateless autoscaled workers, and per-partition Merkle-batched ledger storage.

## 8. AI Assistance Audit Log
**Tools/Models Used:** Antigravity (`Gemini 4 Hydrogen`), continuously verified against automated unit and Hypothesis invariant suites. Key catches:
1. **Hypothesis Invariant 6 Counterexample (`seed=500, num_calls=8, replay_rate=0.25`):** Concurrent shards mutated shared `Tier3Router._budget_window`, flipping `TIER3-BUDGET-SHED-001` between 1 and 4 workers; fixed via lock-free parallel Stage A (Tier 1+2) and stream-order Stage B (Tier 3 + Ledger).
2. **Hot-Path & Pipeline Flaws:** Replaced sklearn `TfidfVectorizer.transform`/`hstack` allocations with cached sparse dot-products (`601.8 -> 1,570.9 tps`, pre-ledger 1,000-turn 4-worker profile, 10.9x lower `p50`), and prevented Tier 3 `WARN` from downgrading Tier 1 `REDACT_AND_LOG` on PII turns.
