"""Streaming JSONL reader with malformed-record quarantine and artifact exporters."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from vigilvoice.models.events import CallContext, TurnEvent
from vigilvoice.pipeline.orchestrator import PipelineSummary


@dataclass(frozen=True)
class QuarantinedRecord:
    """Malformed JSONL line quarantined without halting stream ingestion."""

    line_number: int
    raw_line: str
    error: str


@dataclass(frozen=True)
class JsonlReadResult:
    """Parsed valid (CallContext, TurnEvent) pairs alongside quarantined bad lines."""

    records: list[tuple[CallContext, TurnEvent]]
    quarantined: list[QuarantinedRecord]


def read_jsonl_stream(path: Path | str) -> JsonlReadResult:
    """Read a JSONL call-turn stream, quarantining malformed JSON or invalid schemas."""
    source = Path(path)
    records: list[tuple[CallContext, TurnEvent]] = []
    quarantined: list[QuarantinedRecord] = []

    with source.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                quarantined.append(
                    QuarantinedRecord(
                        line_number=line_no,
                        raw_line=stripped[:240],
                        error=f"Invalid JSON: {exc}",
                    )
                )
                continue

            if not isinstance(payload, dict) or "context" not in payload or "turn" not in payload:
                quarantined.append(
                    QuarantinedRecord(
                        line_number=line_no,
                        raw_line=stripped[:240],
                        error="Record must be a JSON object containing 'context' and 'turn' keys.",
                    )
                )
                continue

            try:
                ctx = CallContext.model_validate(payload["context"])
                turn = TurnEvent.model_validate(payload["turn"])
            except ValidationError as exc:
                quarantined.append(
                    QuarantinedRecord(
                        line_number=line_no,
                        raw_line=stripped[:240],
                        error=f"Schema validation error: {exc.errors()[0].get('msg', exc)}",
                    )
                )
                continue

            if ctx.call_id != turn.call_id:
                quarantined.append(
                    QuarantinedRecord(
                        line_number=line_no,
                        raw_line=stripped[:240],
                        error=(
                            f"Mismatched call_id: context={ctx.call_id!r} "
                            f"vs turn={turn.call_id!r}."
                        ),
                    )
                )
                continue

            records.append((ctx, turn))

    return JsonlReadResult(records=records, quarantined=quarantined)


def write_jsonl_stream(
    path: Path | str,
    records: Iterable[tuple[CallContext, TurnEvent]],
) -> int:
    """Write (CallContext, TurnEvent) records to a JSONL file and return line count."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with target.open("w", encoding="utf-8") as fh:
        for ctx, turn in records:
            line_obj = {
                "context": ctx.model_dump(mode="json"),
                "turn": turn.model_dump(mode="json"),
            }
            fh.write(json.dumps(line_obj, separators=(",", ":"), ensure_ascii=True) + "\n")
            count += 1
    return count


def write_summary_json(path: Path | str, summary: PipelineSummary) -> None:
    """Persist PipelineSummary as formatted JSON."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(summary.model_dump_json(indent=2) + "\n", encoding="utf-8")
