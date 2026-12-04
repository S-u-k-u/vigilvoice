"""Thread/async-safe append-only SHA-256 hash-chained AuditLedger with idempotency."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import threading
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from vigilvoice.models.verdicts import AuditLedgerEntry, TurnVerdict, ViolationRecord
from vigilvoice.tier1.pii import luhn_validate, verhoeff_validate

_AADHAAR_FALLBACK_RE = re.compile(r"\b[2-9]\d{3}[\s-]?\d{4}[\s-]?\d{4}\b")
_PAN_FALLBACK_RE = re.compile(r"\b[A-Z]{3}[PCHFATBLJG][A-Z][0-9]{4}[A-Z]\b")
_CARD_FALLBACK_RE = re.compile(r"(?<!\d)(?:\d[\s-]?){12,18}\d(?!\d)")


class IntegrityReport(BaseModel):
    """Result of verifying the SHA-256 hash chain across all ledger entries."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    is_valid: bool
    total_entries: int
    first_corrupted_index: int | None = None
    reason: str = "OK"


def _compute_entry_hash(
    verdict: TurnVerdict,
    sequence_no: int,
    prev_hash: str,
    recorded_at_utc: datetime,
) -> str:
    payload = {
        "verdict": verdict.model_dump(mode="json"),
        "sequence_no": sequence_no,
        "prev_hash": prev_hash,
        "recorded_at_utc": recorded_at_utc.astimezone(UTC).isoformat(),
    }
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _defense_in_depth_redact(text: str) -> tuple[str, bool]:
    """Ensure raw Aadhaar, PAN, or Luhn card digits never persist into the audit ledger."""
    changed = False

    def _sub_aadhaar(m: re.Match[str]) -> str:
        nonlocal changed
        if verhoeff_validate(m.group(0)):
            changed = True
            return "[REDACTED_AADHAAR]"
        return m.group(0)

    def _sub_card(m: re.Match[str]) -> str:
        nonlocal changed
        if luhn_validate(m.group(0)):
            changed = True
            return "[REDACTED_CARD]"
        return m.group(0)

    def _sub_pan(m: re.Match[str]) -> str:
        nonlocal changed
        changed = True
        return "[REDACTED_PAN]"

    scrubbed = _AADHAAR_FALLBACK_RE.sub(_sub_aadhaar, text)
    scrubbed = _CARD_FALLBACK_RE.sub(_sub_card, scrubbed)
    scrubbed = _PAN_FALLBACK_RE.sub(_sub_pan, scrubbed)
    return scrubbed, changed


class AuditLedger:
    """Append-only cryptographic hash-chained audit ledger with event_id idempotency."""

    GENESIS_HASH: str = "0" * 64

    def __init__(self, persistence_path: Path | str | None = None) -> None:
        self._lock = threading.Lock()
        self._persistence_path = Path(persistence_path) if persistence_path else None
        self._entries: list[AuditLedgerEntry] = []
        self._seen_event_ids: dict[str, AuditLedgerEntry] = {}
        self.sanitized_pii_count: int = 0

        if self._persistence_path is not None and self._persistence_path.is_file():
            self._load_existing(self._persistence_path)

    def _load_existing(self, path: Path) -> None:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            entry = AuditLedgerEntry.model_validate_json(line)
            self._entries.append(entry)
            self._seen_event_ids[entry.verdict.event_id] = entry

    @property
    def entries(self) -> tuple[AuditLedgerEntry, ...]:
        """Return an immutable snapshot of all committed ledger entries."""
        with self._lock:
            return tuple(self._entries)

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def get_by_event_id(self, event_id: str) -> AuditLedgerEntry | None:
        """Return an existing committed AuditLedgerEntry for event_id in O(1), if present."""
        with self._lock:
            return self._seen_event_ids.get(event_id)

    def append(
        self, verdict: TurnVerdict, recorded_at_utc: datetime | None = None
    ) -> AuditLedgerEntry:
        """Append a TurnVerdict idempotently, linking it into the SHA-256 hash chain."""
        with self._lock:
            existing = self._seen_event_ids.get(verdict.event_id)
            if existing is not None:
                return existing

            safe_verdict = self._sanitize_verdict(verdict)
            seq = len(self._entries)
            prev_hash = self._entries[-1].entry_hash if self._entries else self.GENESIS_HASH
            ts = (recorded_at_utc or datetime.now(UTC)).astimezone(UTC)
            entry_hash = _compute_entry_hash(safe_verdict, seq, prev_hash, ts)

            entry = AuditLedgerEntry(
                verdict=safe_verdict,
                sequence_no=seq,
                prev_hash=prev_hash,
                entry_hash=entry_hash,
                recorded_at_utc=ts,
            )
            self._entries.append(entry)
            self._seen_event_ids[safe_verdict.event_id] = entry

            if self._persistence_path is not None:
                self._persistence_path.parent.mkdir(parents=True, exist_ok=True)
                with self._persistence_path.open("a", encoding="utf-8") as fh:
                    fh.write(entry.model_dump_json() + "\n")

            return entry

    async def append_async(
        self, verdict: TurnVerdict, recorded_at_utc: datetime | None = None
    ) -> AuditLedgerEntry:
        """Async-safe wrapper delegating to thread-safe append()."""
        return await asyncio.to_thread(self.append, verdict, recorded_at_utc)

    def _sanitize_verdict(self, verdict: TurnVerdict) -> TurnVerdict:
        if not verdict.violations:
            return verdict
        any_changed = False
        new_violations: list[ViolationRecord] = []
        for violation in verdict.violations:
            clean_ev, changed = _defense_in_depth_redact(violation.evidence_redacted)
            if changed:
                any_changed = True
                self.sanitized_pii_count += 1
                new_violations.append(
                    violation.model_copy(update={"evidence_redacted": clean_ev})
                )
            else:
                new_violations.append(violation)
        if not any_changed:
            return verdict
        return verdict.model_copy(update={"violations": new_violations})

    def verify_integrity(self) -> IntegrityReport:
        """Walk all entries from sequence 0 and verify sequence, prev_hash, and entry_hash."""
        with self._lock:
            total = len(self._entries)
            for idx, entry in enumerate(self._entries):
                if entry.sequence_no != idx:
                    return IntegrityReport(
                        is_valid=False,
                        total_entries=total,
                        first_corrupted_index=idx,
                        reason=f"Expected sequence_no {idx}, got {entry.sequence_no}.",
                    )
                expected_prev = (
                    self.GENESIS_HASH if idx == 0 else self._entries[idx - 1].entry_hash
                )
                if entry.prev_hash != expected_prev:
                    return IntegrityReport(
                        is_valid=False,
                        total_entries=total,
                        first_corrupted_index=idx,
                        reason="prev_hash linkage mismatch.",
                    )
                expected_hash = _compute_entry_hash(
                    entry.verdict,
                    entry.sequence_no,
                    entry.prev_hash,
                    entry.recorded_at_utc,
                )
                if entry.entry_hash != expected_hash:
                    return IntegrityReport(
                        is_valid=False,
                        total_entries=total,
                        first_corrupted_index=idx,
                        reason="entry_hash digest mismatch (tampered payload).",
                    )
            return IntegrityReport(is_valid=True, total_entries=total)
