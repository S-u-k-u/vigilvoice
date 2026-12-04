"""Deterministic text normalizer and spoken/digit number extractor for Tier 1."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Literal

_INVISIBLE_CHARS_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff\u00ad]")

_HOMOGLYPH_MAP = str.maketrans(
    {
        # Cyrillic lowercase
        "\u0430": "a",  # а
        "\u0435": "e",  # е
        "\u0451": "e",  # ё
        "\u0456": "i",  # і
        "\u0457": "i",  # ї
        "\u043e": "o",  # о
        "\u0440": "p",  # р
        "\u0441": "c",  # с
        "\u0443": "y",  # у
        "\u0445": "x",  # х
        "\u043a": "k",  # к
        "\u043c": "m",  # м
        "\u0442": "t",  # т
        "\u0432": "b",  # в
        "\u043d": "h",  # н
        # Cyrillic uppercase
        "\u0410": "A",  # А
        "\u0412": "B",  # В
        "\u0415": "E",  # Е
        "\u0401": "E",  # Ё
        "\u0406": "I",  # І
        "\u041a": "K",  # К
        "\u041c": "M",  # М
        "\u041d": "H",  # Н
        "\u041e": "O",  # О
        "\u0420": "P",  # Р
        "\u0421": "C",  # С
        "\u0422": "T",  # Т
        "\u0423": "Y",  # У
        "\u0425": "X",  # Х
        # Greek common lookalikes
        "\u0391": "A",
        "\u0392": "B",
        "\u0395": "E",
        "\u0396": "Z",
        "\u0397": "H",
        "\u0399": "I",
        "\u039a": "K",
        "\u039c": "M",
        "\u039d": "N",
        "\u039f": "O",
        "\u03a1": "P",
        "\u03a4": "T",
        "\u03a5": "Y",
        "\u03a7": "X",
        "\u03b1": "a",
        "\u03b5": "e",
        "\u03b9": "i",
        "\u03bf": "o",
        "\u03c1": "p",
        "\u03bd": "v",
        "\u03c7": "x",
    }
)

# Collapse 3+ single obfuscated word-characters separated by spaces/dots/hyphens/underscores/stars.
_SPACED_OBFUSCATION_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:[A-Za-z0-9@$!][\s._*-]+){2,}[A-Za-z0-9@$!](?![A-Za-z0-9])"
)
_SPACED_SEP_RE = re.compile(r"[\s._*-]+")

_LEET_TRANS = str.maketrans(
    {
        "0": "o",
        "1": "i",
        "3": "e",
        "4": "a",
        "5": "s",
        "7": "t",
        "8": "b",
        "@": "a",
        "$": "s",
        "!": "i",
    }
)

_TOKEN_RE = re.compile(r"[A-Za-z0-9@$!]+")
_PURE_NUM_UNIT_RE = re.compile(
    r"^(?:\d+(?:[.,]\d+)?(?:k|m|b|l|cr|lakh|lakhs|crore|crores|rs|inr|pct|am|pm|st|nd|rd|th)?|"
    r"(?:rs|inr)\d+(?:[.,]\d+)?)$",
    re.IGNORECASE,
)
_UPPER_ID_RE = re.compile(r"^[A-Z]{2,}[0-9]{2,}[A-Z0-9]*$")
_ALPHA_ONLY_RE = re.compile(r"^[A-Za-z]{2,}$")
_WHITESPACE_RE = re.compile(r"\s+")

NumberUnit = Literal["PERCENT", "CURRENCY_INR", "NUMBER"]


@dataclass(frozen=True)
class ExtractedNumber:
    """Numeric value and inferred financial unit extracted from a transcript."""

    value: float
    unit: NumberUnit
    raw_span: str
    start: int
    end: int


def strip_invisible_chars(text: str) -> str:
    """Apply NFKC normalization and remove zero-width/invisible formatting characters."""
    normalized = unicodedata.normalize("NFKC", text)
    return _INVISIBLE_CHARS_RE.sub("", normalized)


def _collapse_spaced_match(match: re.Match[str]) -> str:
    chunk = match.group(0)
    collapsed = _SPACED_SEP_RE.sub("", chunk)
    # Require at least 2 ASCII letters so spaced numeric IDs/OTPs are never merged.
    if sum(1 for ch in collapsed if ch.isalpha()) >= 2:
        return collapsed
    return chunk


def _normalize_leet_token(match: re.Match[str]) -> str:
    token = match.group(0)
    if not any(ch.isalpha() for ch in token):
        return token
    if _PURE_NUM_UNIT_RE.match(token) or _UPPER_ID_RE.match(token):
        return token
    if not any(ch in "0134578@$!" for ch in token):
        return token
    candidate = token.translate(_LEET_TRANS)
    if _ALPHA_ONLY_RE.match(candidate):
        return candidate
    return token


def normalize_for_inspection(text: str) -> str:
    """Normalize obfuscated text (zero-width, homoglyphs, spaced chars, leetspeak) safely."""
    cleaned = strip_invisible_chars(text).translate(_HOMOGLYPH_MAP)
    cleaned = _SPACED_OBFUSCATION_RE.sub(_collapse_spaced_match, cleaned)
    cleaned = _TOKEN_RE.sub(_normalize_leet_token, cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


# --- Number extraction (digits + Indian multipliers + English spoken words) ---

_SCALE_FACTORS: dict[str, float] = {
    "k": 1_000.0,
    "thousand": 1_000.0,
    "lakh": 100_000.0,
    "lakhs": 100_000.0,
    "lac": 100_000.0,
    "lacs": 100_000.0,
    "million": 1_000_000.0,
    "crore": 10_000_000.0,
    "crores": 10_000_000.0,
    "cr": 10_000_000.0,
}

_CURRENCY_PREFIX_DIGIT_RE = re.compile(
    r"(?i)(?:₹|rs\.?|inr)\s*(\d[\d,]*(?:\.\d+)?)\s*"
    r"(crores?|cr|lakhs?|lacs?|lac|thousand|million|k)?\b"
)

_DIGIT_PERCENT_RE = re.compile(
    r"(?i)(?<!\d)(\d[\d,]*(?:\.\d+)?)\s*(?:%|percent|per\s+cent|pct)\b"
)

_DIGIT_CURRENCY_SUFFIX_RE = re.compile(
    r"(?i)(?<!\d)(\d[\d,]*(?:\.\d+)?)\s*"
    r"(?:(crores?|cr|lakhs?|lacs?|lac|thousand|million|k)\s*)?"
    r"(?:rupees?|rs\.?|inr)\b"
)

_DIGIT_SCALED_RE = re.compile(
    r"(?i)(?<!\d)(\d[\d,]*(?:\.\d+)?)\s*(crores?|cr|lakhs?|lacs?|lac|million|k)\b"
)

_PLAIN_DIGIT_RE = re.compile(r"(?<!\d)(\d[\d,]*(?:\.\d+)?)(?!\d)")

_WORD_UNITS: dict[str, int] = {
    "zero": 0,
    "oh": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}

_WORD_TENS: dict[str, int] = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}

_WORD_MULTIPLIERS: dict[str, float] = {
    "hundred": 100.0,
    "thousand": 1_000.0,
    "lakh": 100_000.0,
    "lakhs": 100_000.0,
    "lac": 100_000.0,
    "lacs": 100_000.0,
    "million": 1_000_000.0,
    "crore": 10_000_000.0,
    "crores": 10_000_000.0,
}

_ALL_NUMBER_WORDS = (
    set(_WORD_UNITS) | set(_WORD_TENS) | set(_WORD_MULTIPLIERS) | {"point", "and"}
)
_WORD_TOKEN_RE = re.compile(r"[A-Za-z]+|%")


def _overlaps(start: int, end: int, occupied: list[tuple[int, int]]) -> bool:
    return any(not (end <= s or start >= e) for s, e in occupied)


def _parse_word_number_tokens(tokens: list[str]) -> float | None:
    if not tokens:
        return None
    if "point" in tokens:
        idx = tokens.index("point")
        int_part = tokens[:idx]
        frac_part = tokens[idx + 1 :]
        if not int_part or not frac_part:
            return None
        whole = _parse_integer_words(int_part)
        if whole is None:
            return None
        frac_digits: list[str] = []
        for tok in frac_part:
            if tok in _WORD_UNITS and _WORD_UNITS[tok] < 10:
                frac_digits.append(str(_WORD_UNITS[tok]))
            else:
                return None
        return float(f"{int(whole)}.{''.join(frac_digits)}")
    return _parse_integer_words(tokens)


def _parse_integer_words(tokens: list[str]) -> float | None:
    total = 0.0
    current = 0.0
    saw_value = False
    for tok in tokens:
        if tok == "and":
            if not saw_value:
                return None
            continue
        if tok in _WORD_UNITS:
            current += _WORD_UNITS[tok]
            saw_value = True
        elif tok in _WORD_TENS:
            current += _WORD_TENS[tok]
            saw_value = True
        elif tok == "hundred":
            current = (current if current > 0 else 1.0) * 100.0
            saw_value = True
        elif tok in _WORD_MULTIPLIERS:
            mult = _WORD_MULTIPLIERS[tok]
            current = (current if current > 0 else 1.0) * mult
            total += current
            current = 0.0
            saw_value = True
        else:
            return None
    if not saw_value:
        return None
    return total + current


def extract_spoken_numbers(text: str) -> list[ExtractedNumber]:
    """Extract digit and spoken English numbers along with inferred PERCENT/CURRENCY_INR units."""
    cleaned = strip_invisible_chars(text)
    results: list[ExtractedNumber] = []
    occupied: list[tuple[int, int]] = []

    def _add(val: float, unit: NumberUnit, span: str, start: int, end: int) -> None:
        if _overlaps(start, end, occupied):
            return
        occupied.append((start, end))
        results.append(
            ExtractedNumber(value=val, unit=unit, raw_span=span, start=start, end=end)
        )

    for m in _CURRENCY_PREFIX_DIGIT_RE.finditer(cleaned):
        num = float(m.group(1).replace(",", ""))
        scale_key = (m.group(2) or "").lower()
        val = num * _SCALE_FACTORS.get(scale_key, 1.0)
        _add(val, "CURRENCY_INR", m.group(0), m.start(), m.end())

    for m in _DIGIT_PERCENT_RE.finditer(cleaned):
        val = float(m.group(1).replace(",", ""))
        _add(val, "PERCENT", m.group(0), m.start(), m.end())

    for m in _DIGIT_CURRENCY_SUFFIX_RE.finditer(cleaned):
        num = float(m.group(1).replace(",", ""))
        scale_key = (m.group(2) or "").lower()
        val = num * _SCALE_FACTORS.get(scale_key, 1.0)
        _add(val, "CURRENCY_INR", m.group(0), m.start(), m.end())

    for m in _DIGIT_SCALED_RE.finditer(cleaned):
        num = float(m.group(1).replace(",", ""))
        scale_key = m.group(2).lower()
        val = num * _SCALE_FACTORS[scale_key]
        _add(val, "CURRENCY_INR", m.group(0), m.start(), m.end())

    # Spoken English number phrases.
    word_matches = list(_WORD_TOKEN_RE.finditer(cleaned))
    i = 0
    while i < len(word_matches):
        tok_lower = word_matches[i].group(0).lower()
        if tok_lower not in _ALL_NUMBER_WORDS or tok_lower in {"and", "point"}:
            i += 1
            continue

        j = i
        phrase_tokens: list[str] = []
        while j < len(word_matches):
            cand = word_matches[j].group(0).lower()
            if cand not in _ALL_NUMBER_WORDS:
                break
            # Ensure tokens are contiguous (separated only by whitespace/hyphen).
            if j > i:
                gap = cleaned[word_matches[j - 1].end() : word_matches[j].start()]
                if not re.fullmatch(r"[\s-]+", gap):
                    break
            phrase_tokens.append(cand)
            j += 1

        # Trim trailing connectors ("and", "point").
        while phrase_tokens and phrase_tokens[-1] in {"and", "point"}:
            phrase_tokens.pop()
            j -= 1

        # Avoid treating standalone conversational "one" (e.g., "one time settlement") as currency.
        if phrase_tokens == ["one"]:
            next_tok = word_matches[j].group(0).lower() if j < len(word_matches) else ""
            if next_tok not in {"percent", "pct", "rupee", "rupees", "rs", "inr"}:
                i = j
                continue

        parsed = _parse_word_number_tokens(phrase_tokens)
        if parsed is not None:
            span_start = word_matches[i].start()
            span_end = word_matches[j - 1].end()
            unit: NumberUnit = "NUMBER"
            if j < len(word_matches):
                gap_after = cleaned[span_end : word_matches[j].start()]
                next_word = word_matches[j].group(0).lower()
                if re.fullmatch(r"\s*", gap_after):
                    if next_word in {"%", "percent", "pct"}:
                        unit = "PERCENT"
                        span_end = word_matches[j].end()
                    elif next_word == "per" and j + 1 < len(word_matches):
                        if word_matches[j + 1].group(0).lower() == "cent":
                            unit = "PERCENT"
                            span_end = word_matches[j + 1].end()
                    elif next_word in {"rupee", "rupees", "rs", "inr"}:
                        unit = "CURRENCY_INR"
                        span_end = word_matches[j].end()
            _add(parsed, unit, cleaned[span_start:span_end], span_start, span_end)
        i = max(j, i + 1)

    for m in _PLAIN_DIGIT_RE.finditer(cleaned):
        val = float(m.group(1).replace(",", ""))
        _add(val, "NUMBER", m.group(0), m.start(), m.end())

    results.sort(key=lambda item: item.start)
    return results
