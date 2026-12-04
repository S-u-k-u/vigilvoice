"""Policy-as-Code YAML loader, meta-invariant validator, and regex pre-compiler."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any
from zoneinfo import ZoneInfo

import yaml
from pydantic import ValidationError

from vigilvoice.models.policy import (
    PIIRuleSpec,
    PolicySpec,
    RuleDefinition,
    StateTransitionRule,
)


class PolicyCompilationError(ValueError):
    """Raised when a declarative policy fails schema, invariant, or regex compilation."""


@dataclass(frozen=True)
class CompiledPIIRule:
    """Pre-compiled immutable PII detection and redaction rule."""

    spec: PIIRuleSpec
    compiled_pattern: re.Pattern[str]


@dataclass(frozen=True)
class CompiledRule:
    """Pre-compiled immutable prohibited-pattern rule."""

    definition: RuleDefinition
    compiled_patterns: tuple[re.Pattern[str], ...]


@dataclass(frozen=True)
class PolicyBundle:
    """Immutable compiled policy artifact bound to a deterministic SHA-256 checksum."""

    spec: PolicySpec
    policy_checksum: str
    calling_window_tz: ZoneInfo
    compiled_pii_rules: tuple[CompiledPIIRule, ...]
    compiled_card_rule: CompiledPIIRule | None
    compiled_prohibited_rules: tuple[CompiledRule, ...]
    compiled_disclosure_patterns: tuple[re.Pattern[str], ...]
    compiled_pitch_patterns: tuple[re.Pattern[str], ...]
    compiled_opt_out_patterns: tuple[re.Pattern[str], ...]
    compiled_polite_goodbye_patterns: tuple[re.Pattern[str], ...]
    compiled_guaranteed_return_patterns: tuple[re.Pattern[str], ...]
    transition_table: MappingProxyType[tuple[str, str], StateTransitionRule]
    state_set: frozenset[str]
    terminal_state_set: frozenset[str]
    rules_by_id: MappingProxyType[str, CompiledRule | CompiledPIIRule]


def _canonical_policy_checksum(spec: PolicySpec) -> str:
    """Compute a deterministic SHA-256 digest of the canonical policy JSON representation."""
    canonical_dict = spec.model_dump(mode="json")
    canonical_json = json.dumps(
        canonical_dict,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()


class PolicyCompiler:
    """Compiles declarative YAML compliance policies into an immutable PolicyBundle."""

    @classmethod
    def compile_file(cls, path: Path | str) -> PolicyBundle:
        """Load, validate, and compile a policy YAML file from disk."""
        policy_path = Path(path)
        if not policy_path.is_file():
            raise PolicyCompilationError(f"Policy file does not exist: {policy_path}")
        try:
            raw_yaml = policy_path.read_text(encoding="utf-8")
        except OSError as exc:
            raise PolicyCompilationError(
                f"Unable to read policy file {policy_path}: {exc}"
            ) from exc
        return cls.compile_yaml(raw_yaml)

    @classmethod
    def compile_yaml(cls, raw_yaml: str) -> PolicyBundle:
        """Parse a raw YAML policy string, validate invariants, and compile regexes."""
        try:
            parsed = yaml.safe_load(raw_yaml)
        except yaml.YAMLError as exc:
            raise PolicyCompilationError(f"Invalid YAML syntax in policy: {exc}") from exc

        if not isinstance(parsed, dict):
            raise PolicyCompilationError(
                f"Policy root must be a YAML mapping, got {type(parsed).__name__}."
            )
        return cls.compile_dict(parsed)

    @classmethod
    def compile_dict(cls, data: dict[str, Any]) -> PolicyBundle:
        """Validate a parsed policy mapping and compile an immutable PolicyBundle."""
        try:
            spec = PolicySpec.model_validate(data)
        except ValidationError as exc:
            raise PolicyCompilationError(
                f"Policy schema/invariant validation failed:\n{exc}"
            ) from exc

        cls._verify_meta_invariants(spec)

        compiled_pii: list[CompiledPIIRule] = []
        rules_by_id: dict[str, CompiledRule | CompiledPIIRule] = {}
        for pii_rule in spec.pii_rules:
            if not pii_rule.enabled:
                continue
            try:
                pattern = re.compile(pii_rule.pattern)
            except re.error as exc:
                raise PolicyCompilationError(
                    f"Invalid regex in PII rule {pii_rule.rule_id!r} "
                    f"({pii_rule.pattern!r}): {exc}"
                ) from exc
            compiled_obj = CompiledPIIRule(spec=pii_rule, compiled_pattern=pattern)
            compiled_pii.append(compiled_obj)
            rules_by_id[pii_rule.rule_id] = compiled_obj

        compiled_card_rule: CompiledPIIRule | None = None
        if spec.card_pii_rule is not None and spec.card_pii_rule.enabled:
            card_spec = spec.card_pii_rule
            try:
                card_pat = re.compile(card_spec.pattern)
            except re.error as exc:
                raise PolicyCompilationError(
                    f"Invalid regex in PII rule {card_spec.rule_id!r} "
                    f"({card_spec.pattern!r}): {exc}"
                ) from exc
            compiled_card_rule = CompiledPIIRule(spec=card_spec, compiled_pattern=card_pat)
            rules_by_id[card_spec.rule_id] = compiled_card_rule

        compiled_prohibited: list[CompiledRule] = []
        for rule in spec.prohibited_patterns:
            if not rule.enabled:
                continue
            flags = re.IGNORECASE if rule.case_insensitive else 0
            patterns: list[re.Pattern[str]] = []
            for raw_pattern in rule.patterns:
                try:
                    patterns.append(re.compile(raw_pattern, flags))
                except re.error as exc:
                    raise PolicyCompilationError(
                        f"Invalid regex in rule {rule.rule_id!r} ({raw_pattern!r}): {exc}"
                    ) from exc
            compiled_rule = CompiledRule(definition=rule, compiled_patterns=tuple(patterns))
            compiled_prohibited.append(compiled_rule)
            rules_by_id[rule.rule_id] = compiled_rule

        transition_map: dict[tuple[str, str], StateTransitionRule] = {}
        for tr in spec.fsm.transitions:
            key = (tr.from_state, tr.trigger)
            if key in transition_map:
                raise PolicyCompilationError(
                    f"Duplicate FSM transition for (from_state={tr.from_state!r}, "
                    f"trigger={tr.trigger!r})."
                )
            transition_map[key] = tr

        compiled_disclosure = cls._compile_pattern_list(
            spec.fsm.disclosure_patterns, "fsm.disclosure_patterns"
        )
        compiled_pitch = cls._compile_pattern_list(
            spec.fsm.pitch_or_payment_patterns, "fsm.pitch_or_payment_patterns"
        )
        compiled_opt_out = cls._compile_pattern_list(
            spec.fsm.opt_out_patterns, "fsm.opt_out_patterns"
        )
        compiled_goodbye = cls._compile_pattern_list(
            spec.fsm.polite_goodbye_patterns, "fsm.polite_goodbye_patterns"
        )
        compiled_guaranteed = cls._compile_pattern_list(
            spec.numeric_grounding.guaranteed_return_patterns,
            "numeric_grounding.guaranteed_return_patterns",
        )

        checksum = _canonical_policy_checksum(spec)
        window_tz = ZoneInfo(spec.calling_window.timezone)

        return PolicyBundle(
            spec=spec,
            policy_checksum=checksum,
            calling_window_tz=window_tz,
            compiled_pii_rules=tuple(compiled_pii),
            compiled_card_rule=compiled_card_rule,
            compiled_prohibited_rules=tuple(compiled_prohibited),
            compiled_disclosure_patterns=compiled_disclosure,
            compiled_pitch_patterns=compiled_pitch,
            compiled_opt_out_patterns=compiled_opt_out,
            compiled_polite_goodbye_patterns=compiled_goodbye,
            compiled_guaranteed_return_patterns=compiled_guaranteed,
            transition_table=MappingProxyType(transition_map),
            state_set=frozenset(spec.fsm.states),
            terminal_state_set=frozenset(spec.fsm.terminal_states),
            rules_by_id=MappingProxyType(rules_by_id),
        )

    @staticmethod
    def _compile_pattern_list(
        patterns: list[str], section_name: str
    ) -> tuple[re.Pattern[str], ...]:
        compiled: list[re.Pattern[str]] = []
        for raw_pattern in patterns:
            try:
                compiled.append(re.compile(raw_pattern, re.IGNORECASE))
            except re.error as exc:
                raise PolicyCompilationError(
                    f"Invalid regex in {section_name} ({raw_pattern!r}): {exc}"
                ) from exc
        return tuple(compiled)

    @staticmethod
    def _verify_meta_invariants(spec: PolicySpec) -> None:
        """Enforce cross-section policy meta-invariants beyond field-level validation."""
        thresholds = spec.tier2_thresholds
        if not (
            0.0
            < thresholds.warn_threshold
            < thresholds.escalate_threshold
            < thresholds.abort_threshold
            <= 1.0
        ):
            raise PolicyCompilationError(
                "Invalid Tier-2 thresholds ordering: require "
                "0 < warn_threshold < escalate_threshold < abort_threshold <= 1."
            )

        known_states = set(spec.fsm.states)
        for tr in spec.fsm.transitions:
            if tr.from_state not in known_states or tr.to_state not in known_states:
                raise PolicyCompilationError(
                    f"FSM transition {tr.from_state!r} -> {tr.to_state!r} references "
                    "nonexistent state."
                )

        if not spec.fsm.opt_out_triggers:
            raise PolicyCompilationError("FSM must define at least one opt_out_trigger.")
