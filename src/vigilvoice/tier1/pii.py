"""Mathematical PII validators (Verhoeff, Luhn, PAN entity) and policy-driven PIIRedactor."""

from __future__ import annotations

import re
from dataclasses import dataclass

from vigilvoice.models.verdicts import ActionType, Severity
from vigilvoice.policy.compiler import CompiledPIIRule, PolicyBundle
from vigilvoice.tier1.normalizer import strip_invisible_chars

# Official Verhoeff dihedral D5 tables for 12-digit Aadhaar checksum validation.
_VERHOEFF_D: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)

_VERHOEFF_P: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)

_VERHOEFF_INV: tuple[int, ...] = (0, 4, 3, 2, 1, 5, 6, 7, 8, 9)

_NON_DIGIT_RE = re.compile(r"\D+")

_SEVERITY_ORDER: dict[Severity, int] = {
    Severity.INFO: 0,
    Severity.LOW: 1,
    Severity.MEDIUM: 2,
    Severity.HIGH: 3,
    Severity.CRITICAL: 4,
}


def verhoeff_validate(digits: str) -> bool:
    """Validate a 12-digit Aadhaar number using UIDAI leading-digit and Verhoeff checksum rules."""
    clean = _NON_DIGIT_RE.sub("", digits)
    if len(clean) != 12 or not clean.isdigit():
        return False
    if clean[0] in ("0", "1"):
        return False
    c = 0
    for idx, ch in enumerate(reversed(clean)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[idx % 8][int(ch)]]
    return c == 0


def verhoeff_generate(prefix_11: str) -> str:
    """Generate a valid 12-digit Verhoeff-checked Aadhaar string from an 11-digit prefix."""
    clean = _NON_DIGIT_RE.sub("", prefix_11)
    if len(clean) != 11 or not clean.isdigit():
        raise ValueError("prefix_11 must contain exactly 11 digits.")
    c = 0
    for idx, ch in enumerate(reversed(clean)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[(idx + 1) % 8][int(ch)]]
    return clean + str(_VERHOEFF_INV[c])


def luhn_validate(digits: str) -> bool:
    """Validate a 13-19 digit payment card number using the Luhn mod-10 checksum."""
    clean = _NON_DIGIT_RE.sub("", digits)
    if not (13 <= len(clean) <= 19) or not clean.isdigit():
        return False
    if len(set(clean)) == 1:
        return False
    total = 0
    for idx, ch in enumerate(reversed(clean)):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


@dataclass(frozen=True)
class PIIFinding:
    """Single validated PII detection span."""

    rule_id: str
    pii_type: str
    redaction_token: str
    severity: Severity
    action: ActionType
    start: int
    end: int


@dataclass(frozen=True)
class PIIScanResult:
    """Result of scanning and redacting PII from a text string."""

    redacted_text: str
    findings: tuple[PIIFinding, ...]
    pii_detected: bool


class PIIRedactor:
    """Policy-driven PII detector and redactor using mathematical checksum validation."""

    def __init__(self, policy_bundle: PolicyBundle) -> None:
        rules: list[CompiledPIIRule] = list(policy_bundle.compiled_pii_rules)
        if policy_bundle.compiled_card_rule is not None:
            rules.append(policy_bundle.compiled_card_rule)
        self._rules: tuple[CompiledPIIRule, ...] = tuple(rules)

    def scan_and_redact(self, text: str) -> PIIScanResult:
        """Scan text for policy PII rules, validate mathematically, and return redacted text."""
        cleaned = strip_invisible_chars(text)
        candidates: list[PIIFinding] = []

        for compiled in self._rules:
            spec = compiled.spec
            for match in compiled.compiled_pattern.finditer(cleaned):
                raw_match = match.group(0)
                if spec.requires_verhoeff_check and not verhoeff_validate(raw_match):
                    continue
                if spec.requires_luhn_check and not luhn_validate(raw_match):
                    continue
                if spec.allowed_pan_entity_codes and (
                    len(raw_match) != 10 or raw_match[3] not in spec.allowed_pan_entity_codes
                ):
                    continue
                candidates.append(
                    PIIFinding(
                        rule_id=spec.rule_id,
                        pii_type=spec.pii_type,
                        redaction_token=spec.redaction_token,
                        severity=spec.severity,
                        action=spec.action,
                        start=match.start(),
                        end=match.end(),
                    )
                )

        if not candidates:
            return PIIScanResult(redacted_text=cleaned, findings=(), pii_detected=False)

        # Resolve overlapping spans deterministically: earlier start, longer span, higher severity.
        candidates.sort(
            key=lambda f: (f.start, -(f.end - f.start), -_SEVERITY_ORDER[f.severity])
        )
        accepted: list[PIIFinding] = []
        last_end = -1
        for finding in candidates:
            if finding.start >= last_end:
                accepted.append(finding)
                last_end = finding.end

        parts: list[str] = []
        cursor = 0
        for finding in accepted:
            parts.append(cleaned[cursor : finding.start])
            parts.append(finding.redaction_token)
            cursor = finding.end
        parts.append(cleaned[cursor:])

        return PIIScanResult(
            redacted_text="".join(parts),
            findings=tuple(accepted),
            pii_detected=True,
        )

    def redact_evidence(self, text: str) -> str:
        """Scrub any PII from violation evidence before emitting ViolationRecord."""
        return self.scan_and_redact(text).redacted_text
