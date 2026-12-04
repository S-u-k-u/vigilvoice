"""Immutable runtime configuration for VigilVoice."""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator


class RuntimeSettings(BaseModel):
    """Immutable runtime parameters governing engine determinism, parallelism, and SLA budgets."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    environment: str = Field(default="production", min_length=1)
    deterministic_seed: int = Field(default=42, ge=0)
    worker_count: int = Field(default=4, ge=1, le=256)
    daily_call_scale_target: int = Field(default=100_000, ge=1)
    tier1_sla_budget_ms: float = Field(default=5.0, gt=0.0, allow_inf_nan=False)
    tier2_sla_budget_ms: float = Field(default=25.0, gt=0.0, allow_inf_nan=False)
    total_turn_sla_budget_ms: float = Field(default=50.0, gt=0.0, allow_inf_nan=False)
    max_queue_depth: int = Field(default=10_000, ge=1)
    policy_path: Path = Field(default=Path("policies/india_bfsi_v1.yaml"))
    audit_hash_algorithm: str = Field(default="sha256", pattern=r"^sha256$")

    @model_validator(mode="after")
    def _validate_sla_budgets(self) -> RuntimeSettings:
        if self.tier1_sla_budget_ms + self.tier2_sla_budget_ms > self.total_turn_sla_budget_ms:
            raise ValueError(
                "tier1_sla_budget_ms + tier2_sla_budget_ms must not exceed "
                "total_turn_sla_budget_ms"
            )
        return self

    @classmethod
    def from_env(cls) -> RuntimeSettings:
        """Build RuntimeSettings from VIGILVOICE_* environment variables with safe defaults."""
        env_map: dict[str, object] = {}
        if val := os.getenv("VIGILVOICE_ENV"):
            env_map["environment"] = val
        if val := os.getenv("VIGILVOICE_SEED"):
            env_map["deterministic_seed"] = int(val)
        if val := os.getenv("VIGILVOICE_WORKERS"):
            env_map["worker_count"] = int(val)
        if val := os.getenv("VIGILVOICE_DAILY_CALL_TARGET"):
            env_map["daily_call_scale_target"] = int(val)
        if val := os.getenv("VIGILVOICE_TIER1_SLA_MS"):
            env_map["tier1_sla_budget_ms"] = float(val)
        if val := os.getenv("VIGILVOICE_TIER2_SLA_MS"):
            env_map["tier2_sla_budget_ms"] = float(val)
        if val := os.getenv("VIGILVOICE_TOTAL_SLA_MS"):
            env_map["total_turn_sla_budget_ms"] = float(val)
        if val := os.getenv("VIGILVOICE_MAX_QUEUE_DEPTH"):
            env_map["max_queue_depth"] = int(val)
        if val := os.getenv("VIGILVOICE_POLICY_PATH"):
            env_map["policy_path"] = Path(val)
        return cls(**env_map)
