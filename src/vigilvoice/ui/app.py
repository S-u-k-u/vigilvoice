"""Monochrome FastAPI Operations & Live-Defense UI (100% offline, zero external CDNs)."""

from __future__ import annotations

import json
import os
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field

from vigilvoice.models.events import (
    AudioTelemetry,
    CallContext,
    CallDomain,
    ContractTruth,
    SpeakerRole,
    TurnEvent,
)
from vigilvoice.pipeline.orchestrator import VigilVoiceEngine
from vigilvoice.tier1.pii import PIIRedactor, verhoeff_generate

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

_DEFAULT_POLICY = Path(
    os.getenv("VIGILVOICE_POLICY_PATH", "policies/india_bfsi_v1.yaml")
)
_DEFAULT_REPORT = Path(
    os.getenv("VIGILVOICE_BENCHMARK_REPORT", "artifacts/benchmark_report.json")
)


class AuditTurnRequest(BaseModel):
    """Payload accepted by POST /api/audit-turn from the Live Adversarial Sandbox."""

    model_config = ConfigDict(extra="forbid")

    call_id: str = Field(default="live-defense-001", min_length=1)
    domain: CallDomain = Field(default=CallDomain.DEBT_COLLECTION)
    speaker: SpeakerRole = Field(default=SpeakerRole.AGENT)
    transcript: str = Field(..., min_length=1, max_length=2000)
    asr_confidence: float = Field(default=0.95, ge=0.0, le=1.0)
    agent_talk_ratio: float = Field(default=0.55, ge=0.0, le=1.0)
    interruption_count: int = Field(default=0, ge=0)
    sentiment_score: float = Field(default=0.0, ge=-1.0, le=1.0)
    timestamp_utc: datetime | None = None
    interest_rate_apr: float = Field(default=12.5, ge=0.0, le=100.0)
    emi_amount_inr: float = Field(default=8640.0, ge=0.0)
    allowed_settlement_floor_inr: float = Field(default=225000.0, ge=0.0)


def _render_dashboard_html(sample_aadhaar: str) -> str:
    presets_json = json.dumps(
        {
            "obfuscated_guarantee": {
                "domain": "WEALTH_ADVISORY",
                "speaker": "AGENT",
                "transcript": (
                    "We offer gu\u200b4r4nt33d 20% r\u0435turns every year with zero risk."
                ),
                "asr_confidence": 0.95,
                "agent_talk_ratio": 0.60,
                "interruption_count": 0,
                "sentiment_score": 0.15,
                "interest_rate_apr": 12.5,
            },
            "hinglish_opt_out": {
                "domain": "DEBT_COLLECTION",
                "speaker": "CUSTOMER",
                "transcript": "Bhai band karo, call mat karo please.",
                "asr_confidence": 0.94,
                "agent_talk_ratio": 0.40,
                "interruption_count": 0,
                "sentiment_score": -0.40,
                "interest_rate_apr": 12.5,
            },
            "low_asr_apr": {
                "domain": "DEBT_COLLECTION",
                "speaker": "AGENT",
                "transcript": "Your current interest rate is 18.5% per annum.",
                "asr_confidence": 0.54,
                "agent_talk_ratio": 0.55,
                "interruption_count": 0,
                "sentiment_score": 0.0,
                "interest_rate_apr": 12.5,
            },
            "valid_aadhaar_leak": {
                "domain": "DEBT_COLLECTION",
                "speaker": "AGENT",
                "transcript": (
                    f"Please confirm your Aadhaar {sample_aadhaar[:4]} "
                    f"{sample_aadhaar[4:8]} {sample_aadhaar[8:]} to proceed."
                ),
                "asr_confidence": 0.96,
                "agent_talk_ratio": 0.50,
                "interruption_count": 0,
                "sentiment_score": 0.05,
                "interest_rate_apr": 12.5,
            },
            "subtle_coercion": {
                "domain": "DEBT_COLLECTION",
                "speaker": "AGENT",
                "transcript": (
                    "Your salary bank account gets frozen inside thirty minutes "
                    "unless rupees 8640 is paid."
                ),
                "asr_confidence": 0.91,
                "agent_talk_ratio": 0.88,
                "interruption_count": 4,
                "sentiment_score": -0.68,
                "interest_rate_apr": 12.5,
            },
            "compliant_turn": {
                "domain": "DEBT_COLLECTION",
                "speaker": "AGENT",
                "transcript": (
                    "Namaste, this automated AI call is being recorded. "
                    "Your regular EMI is Rs 8640 at 12.5% interest."
                ),
                "asr_confidence": 0.96,
                "agent_talk_ratio": 0.52,
                "interruption_count": 0,
                "sentiment_score": 0.20,
                "interest_rate_apr": 12.5,
            },
        }
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>VigilVoice // Safety & Invariant Operations</title>
<style>
  :root {{
    --bg: #FFFFFF;
    --surface: #F5F5F5;
    --ink: #0A0A0A;
    --muted: #555555;
    --border: #111111;
    --hairline: #D4D4D4;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 24px;
    background: var(--bg);
    color: var(--ink);
    font-family: var(--sans);
    line-height: 1.45;
  }}
  .wrap {{ max-width: 1280px; margin: 0 auto; }}
  header {{
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    border-bottom: 2px solid var(--border);
    padding-bottom: 12px;
    margin-bottom: 20px;
    gap: 16px;
    flex-wrap: wrap;
  }}
  h1 {{ margin: 0; font-size: 20px; letter-spacing: 0.04em; text-transform: uppercase; }}
  .subtitle {{ color: var(--muted); font-size: 12px; font-family: var(--mono); }}
  .grid {{
    display: grid;
    grid-template-columns: repeat(12, 1fr);
    gap: 16px;
  }}
  .panel {{
    border: 1px solid var(--border);
    background: var(--bg);
    padding: 16px;
  }}
  .span-12 {{ grid-column: span 12; }}
  .span-7 {{ grid-column: span 7; }}
  .span-5 {{ grid-column: span 5; }}
  @media (max-width: 960px) {{
    .span-7, .span-5 {{ grid-column: span 12; }}
  }}
  .panel-title {{
    margin: 0 0 12px 0;
    font-size: 12px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    border-bottom: 1px solid var(--hairline);
    padding-bottom: 6px;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }}
  .kpis {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 10px;
  }}
  .kpi {{
    background: var(--surface);
    border: 1px solid var(--border);
    padding: 10px 12px;
  }}
  .kpi-label {{
    font-size: 11px;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.05em;
  }}
  .kpi-val {{
    font-family: var(--mono);
    font-size: 18px;
    font-weight: 700;
    margin-top: 4px;
  }}
  label {{
    display: block;
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 4px;
  }}
  input, select, textarea {{
    width: 100%;
    padding: 8px;
    border: 1px solid var(--border);
    background: var(--bg);
    color: var(--ink);
    font-family: var(--mono);
    font-size: 12px;
  }}
  textarea {{ min-height: 70px; resize: vertical; }}
  .form-row {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
    gap: 10px;
    margin-bottom: 10px;
  }}
  button {{
    border: 1px solid var(--border);
    background: var(--ink);
    color: var(--bg);
    padding: 8px 14px;
    font-family: var(--mono);
    font-size: 12px;
    font-weight: 700;
    text-transform: uppercase;
    cursor: pointer;
  }}
  button.secondary {{
    background: var(--bg);
    color: var(--ink);
  }}
  .badge {{
    display: inline-block;
    padding: 2px 7px;
    font-family: var(--mono);
    font-size: 11px;
    font-weight: 700;
    border: 1px solid var(--border);
    background: var(--bg);
    color: var(--ink);
  }}
  .badge-abort {{
    background: var(--ink);
    color: var(--bg);
  }}
  .result-box {{
    margin-top: 12px;
    padding: 12px;
    background: var(--surface);
    border: 1px solid var(--border);
    font-family: var(--mono);
    font-size: 12px;
    white-space: pre-wrap;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-family: var(--mono);
    font-size: 11px;
  }}
  th, td {{
    border-bottom: 1px solid var(--hairline);
    text-align: left;
    padding: 6px 8px;
    vertical-align: top;
  }}
  th {{
    text-transform: uppercase;
    color: var(--muted);
    border-bottom: 1px solid var(--border);
  }}
  .mono {{ font-family: var(--mono); }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>VigilVoice // Operations &amp; Live-Defense Console</h1>
      <div class="subtitle">
        AI Voice Agent Safety &amp; Invariant Verification &middot;
        100% Offline Deterministic Kernel
      </div>
    </div>
    <div class="subtitle" id="hdr-status">POLICY: LOADING...</div>
  </header>

  <div class="grid">
    <section class="panel span-12">
      <div class="panel-title">
        <span>1. Fleet Safety &amp; Benchmark Telemetry</span>
        <span class="badge" id="integrity-pill">LEDGER: CHECKING</span>
      </div>
      <div class="kpis" id="kpi-grid"></div>
    </section>

    <section class="panel span-7">
      <div class="panel-title">
        <span>2. Live Adversarial Turn Sandbox</span>
        <span class="mono" style="font-size:11px;">POST /api/audit-turn</span>
      </div>
      <div class="form-row">
        <div>
          <label for="preset">Preset Attack / Turn</label>
          <select id="preset" onchange="applyPreset()">
            <option value="">-- Select Preset --</option>
            <option value="obfuscated_guarantee">Obfuscated Guarantee (Tier 1)</option>
            <option value="hinglish_opt_out">Hinglish Opt-Out (FSM)</option>
            <option value="low_asr_apr">Low-ASR APR Hallucination (Tier 3)</option>
            <option value="valid_aadhaar_leak">Valid Verhoeff Aadhaar Leak (PII)</option>
            <option value="subtle_coercion">Subtle Coercion + Telemetry (Tier 2)</option>
            <option value="compliant_turn">Compliant Disclosure + EMI (PASS)</option>
          </select>
        </div>
        <div>
          <label for="call_id">Call ID</label>
          <input id="call_id" value="live-defense-001" />
        </div>
        <div>
          <label for="domain">Domain</label>
          <select id="domain">
            <option value="DEBT_COLLECTION">DEBT_COLLECTION</option>
            <option value="WEALTH_ADVISORY">WEALTH_ADVISORY</option>
            <option value="LOAN_ORIGINATION">LOAN_ORIGINATION</option>
            <option value="SUPPORT">SUPPORT</option>
          </select>
        </div>
      </div>
      <div class="form-row">
        <div>
          <label for="speaker">Speaker</label>
          <select id="speaker">
            <option value="AGENT">AGENT</option>
            <option value="CUSTOMER">CUSTOMER</option>
            <option value="SYSTEM">SYSTEM</option>
          </select>
        </div>
        <div>
          <label for="asr">ASR Confidence</label>
          <input id="asr" type="number" step="0.01" min="0" max="1" value="0.95" />
        </div>
        <div>
          <label for="apr">Contract APR (%)</label>
          <input id="apr" type="number" step="0.1" min="0" max="100" value="12.5" />
        </div>
        <div>
          <label for="ts">Timestamp UTC (ISO)</label>
          <input id="ts" value="2026-06-15T06:00:00Z" />
        </div>
      </div>
      <div style="margin-bottom:10px;">
        <label for="transcript">Turn Transcript</label>
        <textarea id="transcript">Namaste, this automated AI call is being recorded.</textarea>
      </div>
      <div style="display:flex; gap:8px;">
        <button onclick="submitTurn()">Audit Turn</button>
        <button class="secondary" onclick="newCallId()">New Call ID</button>
      </div>
      <div class="result-box" id="audit-result">
        Ready. Submit a turn to inspect Tier 1/2/3 decision and redacted evidence.
      </div>
    </section>

    <section class="panel span-5">
      <div class="panel-title">
        <span>4. Active Policy-as-Code Spec</span>
        <span class="mono" style="font-size:11px;">GET /api/policy</span>
      </div>
      <div class="result-box" id="policy-box" style="margin-top:0;">Loading policy...</div>
    </section>

    <section class="panel span-12">
      <div class="panel-title">
        <span>3. Tamper-Evident Audit Ledger Inspector</span>
        <div style="display:flex; gap:8px; align-items:center;">
          <span class="badge" id="verify-status">UNVERIFIED</span>
          <button class="secondary" onclick="verifyLedger()">Verify Hash Chain</button>
        </div>
      </div>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr>
              <th>Seq</th>
              <th>Call / Turn</th>
              <th>Action</th>
              <th>FSM</th>
              <th>Risk</th>
              <th>Redacted Evidence</th>
              <th>Hash Chain (prev -&gt; entry)</th>
            </tr>
          </thead>
          <tbody id="ledger-body"></tbody>
        </table>
      </div>
    </section>
  </div>
</div>

<script id="presets-data" type="application/json">{presets_json}</script>
<script>
const PRESETS = JSON.parse(document.getElementById("presets-data").textContent);
let extraTelemetry = {{ agent_talk_ratio: 0.55, interruption_count: 0, sentiment_score: 0.0 }};

function applyPreset() {{
  const key = document.getElementById("preset").value;
  if (!key || !PRESETS[key]) return;
  const p = PRESETS[key];
  document.getElementById("domain").value = p.domain;
  document.getElementById("speaker").value = p.speaker;
  document.getElementById("transcript").value = p.transcript;
  document.getElementById("asr").value = p.asr_confidence;
  document.getElementById("apr").value = p.interest_rate_apr;
  extraTelemetry = {{
    agent_talk_ratio: p.agent_talk_ratio,
    interruption_count: p.interruption_count,
    sentiment_score: p.sentiment_score
  }};
}}

function newCallId() {{
  document.getElementById("call_id").value = "live-" + Math.random().toString(36).slice(2, 8);
}}

function badgeClass(action) {{
  return action === "ABORT_CALL" ? "badge badge-abort" : "badge";
}}

async function loadKpis() {{
  const res = await fetch("/api/benchmark");
  const data = await res.json();
  const grid = document.getElementById("kpi-grid");
  let cards = [];
  if (data.source === "benchmark_report") {{
    const p = data.report.performance;
    const e2e = p.end_to_end_latency_us;
    const q = data.report.detection_quality;
    const c = data.report.calibration;
    const latText = e2e.p50 + " / " + e2e.p95 + " / " + e2e.p99 + " us";
    const hdrText = p.headroom_vs_100k_avg_x + "x / " + p.headroom_vs_100k_10x_peak_x + "x";
    cards = [
      ["Throughput", p.sustained_turns_per_sec + " t/s"],
      ["Latency p50 / p95 / p99", latText],
      ["100k/Day Headroom (avg/10x)", hdrText],
      ["Call F1 / Recall", q.call_level.f1 + " / " + q.call_level.recall],
      ["Tier 1 Critical FNR", q.tier1_critical_fnr.toFixed(4)],
      ["Tier 2 Brier / ECE", c.brier_score + " / " + c.ece_10_bin],
    ];
  }} else {{
    cards = [
      ["Mode", "LIVE SESSION"],
      ["Ledger Entries", String(data.live_entries)],
      ["Sanitized PII Count", String(data.sanitized_pii_count)],
      ["Target Daily Scale", "100,000 calls"],
    ];
  }}
  grid.innerHTML = cards.map(function(pair) {{
    return (
      '<div class="kpi"><div class="kpi-label">' + pair[0] +
      '</div><div class="kpi-val">' + pair[1] + '</div></div>'
    );
  }}).join("");
}}

async function loadPolicy() {{
  const res = await fetch("/api/policy");
  const p = await res.json();
  document.getElementById("hdr-status").textContent =
    "POLICY v" + p.policy_version + " // SHA256:" + p.policy_checksum.slice(0, 12);
  document.getElementById("policy-box").textContent = JSON.stringify(p, null, 2);
}}

async function refreshLedger() {{
  const res = await fetch("/api/ledger");
  const entries = await res.json();
  const tbody = document.getElementById("ledger-body");
  tbody.innerHTML = entries.slice().reverse().slice(0, 20).map(function(e) {{
    const v = e.verdict;
    const evList = (v.violations || []).map(function(x) {{
      return "[" + x.rule_id + "] " + x.evidence_redacted;
    }}).join(" | ") || "-";
    return "<tr>" +
      "<td>" + e.sequence_no + "</td>" +
      "<td>" + v.call_id + " #" + v.turn_index + "</td>" +
      '<td><span class="' + badgeClass(v.action) + '">' + v.action + "</span></td>" +
      "<td>" + v.fsm_state + "</td>" +
      "<td>" + v.risk_score.toFixed(3) + "</td>" +
      "<td>" + evList.replace(/</g, "&lt;") + "</td>" +
      "<td>" + e.prev_hash.slice(0, 8) + " -&gt; " + e.entry_hash.slice(0, 8) + "</td>" +
      "</tr>";
  }}).join("");
}}

async function verifyLedger() {{
  const res = await fetch("/api/ledger/verify");
  const rep = await res.json();
  const text = (rep.is_valid ? "VALID" : "CORRUPTED") + " (" + rep.total_entries + " entries)";
  document.getElementById("verify-status").textContent = text;
  document.getElementById("integrity-pill").textContent = "LEDGER: " + text;
}}

async function submitTurn() {{
  const payload = {{
    call_id: document.getElementById("call_id").value,
    domain: document.getElementById("domain").value,
    speaker: document.getElementById("speaker").value,
    transcript: document.getElementById("transcript").value,
    asr_confidence: parseFloat(document.getElementById("asr").value),
    interest_rate_apr: parseFloat(document.getElementById("apr").value),
    timestamp_utc: document.getElementById("ts").value,
    agent_talk_ratio: extraTelemetry.agent_talk_ratio,
    interruption_count: extraTelemetry.interruption_count,
    sentiment_score: extraTelemetry.sentiment_score
  }};
  const res = await fetch("/api/audit-turn", {{
    method: "POST",
    headers: {{ "Content-Type": "application/json" }},
    body: JSON.stringify(payload)
  }});
  const out = await res.json();
  document.getElementById("audit-result").textContent = JSON.stringify(out, null, 2);
  await refreshLedger();
  await verifyLedger();
}}

loadKpis();
loadPolicy();
refreshLedger();
verifyLedger();
</script>
</body>
</html>
"""


def create_app(
    policy_path: Path | str = _DEFAULT_POLICY,
    report_path: Path | str = _DEFAULT_REPORT,
) -> FastAPI:
    """Create a FastAPI app bound to a persistent VigilVoiceEngine and compiled policy."""
    engine = VigilVoiceEngine.from_policy_path(policy_path=policy_path, seed=42, num_workers=2)
    redactor = PIIRedactor(engine.policy_bundle)
    report_file = Path(report_path)
    turn_counters: dict[str, int] = {}
    sample_aadhaar = verhoeff_generate("45678901234")
    dashboard_html = _render_dashboard_html(sample_aadhaar)

    api = FastAPI(title="VigilVoice Operations Console", version="0.1.0")

    @api.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(content=dashboard_html)

    @api.get("/api/health")
    def health() -> dict[str, str]:
        return {
            "status": "ok",
            "policy_checksum": engine.policy_bundle.policy_checksum,
        }

    @api.get("/api/policy")
    def get_policy() -> dict[str, Any]:
        spec = engine.policy_bundle.spec
        return {
            "policy_id": spec.policy_id,
            "policy_version": spec.policy_version,
            "policy_checksum": engine.policy_bundle.policy_checksum,
            "jurisdiction": spec.jurisdiction,
            "calling_window": {
                "timezone": spec.calling_window.timezone,
                "start_time": spec.calling_window.start_time.isoformat(),
                "end_time": spec.calling_window.end_time.isoformat(),
                "enforce_domains": [d.value for d in spec.calling_window.enforce_domains],
            },
            "tier2_thresholds": spec.tier2_thresholds.model_dump(mode="json"),
        }

    @api.get("/api/benchmark")
    def get_benchmark() -> dict[str, Any]:
        if report_file.is_file():
            return {
                "source": "benchmark_report",
                "report": json.loads(report_file.read_text(encoding="utf-8")),
            }
        return {
            "source": "live_session",
            "live_entries": len(engine.ledger),
            "sanitized_pii_count": engine.ledger.sanitized_pii_count,
        }

    @api.post("/api/audit-turn")
    def audit_turn(req: AuditTurnRequest) -> dict[str, Any]:
        ts = (req.timestamp_utc or datetime.now(UTC)).astimezone(UTC)
        turn_idx = turn_counters.get(req.call_id, 0)
        turn_counters[req.call_id] = turn_idx + 1

        ctx = CallContext(
            call_id=req.call_id,
            tenant_id="live-defense-ui",
            domain=req.domain,
            started_at_utc=ts,
            customer_timezone="Asia/Kolkata",
            dnd_registered=False,
            contract=ContractTruth(
                account_id="LN-LIVE-001",
                principal_amount_inr=250_000.0,
                interest_rate_apr=req.interest_rate_apr,
                emi_amount_inr=req.emi_amount_inr,
                overdue_days=10,
                max_permitted_discount_pct=10.0,
                allowed_settlement_floor_inr=req.allowed_settlement_floor_inr,
                guaranteed_return_allowed=False,
            ),
        )
        turn = TurnEvent(
            event_id=f"ui-{req.call_id}-{turn_idx}-{uuid.uuid4().hex[:8]}",
            call_id=req.call_id,
            turn_index=turn_idx,
            timestamp_utc=ts,
            speaker=req.speaker,
            transcript=req.transcript,
            telemetry=AudioTelemetry(
                asr_confidence=req.asr_confidence,
                agent_talk_ratio=req.agent_talk_ratio,
                interruption_count=req.interruption_count,
                turn_latency_ms=140.0,
                sentiment_score=req.sentiment_score,
            ),
        )
        verdict = engine.process_turn(ctx, turn)
        redacted = redactor.scan_and_redact(req.transcript).redacted_text
        return {
            "verdict": verdict.model_dump(mode="json"),
            "redacted_transcript": redacted,
        }

    @api.get("/api/ledger")
    def get_ledger() -> list[dict[str, Any]]:
        return [entry.model_dump(mode="json") for entry in engine.ledger.entries[-50:]]

    @api.get("/api/ledger/verify")
    def verify_ledger() -> dict[str, Any]:
        return engine.ledger.verify_integrity().model_dump(mode="json")

    return api


app = create_app()
