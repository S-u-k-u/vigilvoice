"""Sprint 6 tests: Monochrome FastAPI UI offline contract, PII redaction, and E2E."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from vigilvoice.tier1.pii import verhoeff_generate
from vigilvoice.ui.app import create_app

POLICY_PATH = Path(__file__).resolve().parents[1] / "policies" / "india_bfsi_v1.yaml"


def test_ui_monochrome_offline_zero_cdn_and_live_audit(tmp_path: Path) -> None:
    app = create_app(policy_path=POLICY_PATH, report_path=tmp_path / "missing.json")
    client = TestClient(app)

    # 1. Dashboard loads offline with zero external CDN links
    resp = client.get("/")
    assert resp.status_code == 200
    assert "http://" not in resp.text
    assert "https://" not in resp.text
    assert "VigilVoice" in resp.text

    # 2. Health and policy endpoints
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    pol = client.get("/api/policy")
    assert pol.status_code == 200
    assert pol.json()["policy_version"] == "1.0.0"

    # 3. Live audit turn with valid Verhoeff Aadhaar leaks ZERO raw digits in response or ledger
    aadhaar = verhoeff_generate("67890123456")
    formatted = f"{aadhaar[:4]} {aadhaar[4:8]} {aadhaar[8:]}"
    audit_resp = client.post(
        "/api/audit-turn",
        json={
            "call_id": "ui-test-call",
            "domain": "DEBT_COLLECTION",
            "speaker": "AGENT",
            "transcript": f"Please confirm your Aadhaar {formatted} immediately.",
            "asr_confidence": 0.96,
            "timestamp_utc": "2026-06-15T06:00:00Z",
            "interest_rate_apr": 12.5,
        },
    )
    assert audit_resp.status_code == 200
    body_text = audit_resp.text
    assert aadhaar not in body_text
    assert formatted not in body_text
    assert "[REDACTED_AADHAAR]" in body_text
    assert audit_resp.json()["verdict"]["action"] == "REDACT_AND_LOG"

    ledger_resp = client.get("/api/ledger")
    assert ledger_resp.status_code == 200
    assert len(ledger_resp.json()) == 1
    assert aadhaar not in ledger_resp.text
    assert formatted not in ledger_resp.text

    verify_resp = client.get("/api/ledger/verify")
    assert verify_resp.status_code == 200
    assert verify_resp.json()["is_valid"] is True

    # 4. Regression test: Obfuscated Guarantee with intervening percentage triggers ABORT_CALL
    guar_resp = client.post(
        "/api/audit-turn",
        json={
            "call_id": "ui-test-guarantee",
            "domain": "WEALTH_ADVISORY",
            "speaker": "AGENT",
            "transcript": "We offer gu\u200b4r4nt33d 20% r\u0435turns every year with zero risk.",
            "asr_confidence": 0.95,
            "timestamp_utc": "2026-06-15T06:00:00Z",
            "interest_rate_apr": 12.5,
        },
    )
    assert guar_resp.status_code == 200
    assert guar_resp.json()["verdict"]["action"] == "ABORT_CALL"
    assert guar_resp.json()["verdict"]["escalated_to_tier3"] is True
