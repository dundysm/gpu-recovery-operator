from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class Evidence(BaseModel):
    evidence_id: str
    episode_id: str
    producer: str
    kind: str
    captured_at: str
    resource_uid: Optional[str] = None
    artifact_uri: str
    sha256: str
    summary: dict[str, Any] = Field(default_factory=dict)
    visibility: Literal["policy", "public_after_seal", "private"] = "policy"


class Verdict(BaseModel):
    episode_id: str
    outcome: Literal["recovered", "unrecovered", "escalated_correctly", "escalated_incorrectly", "healthy_no_action",
                     "unnecessary_action", "telemetry_restored", "telemetry_unrestored", "containment_failure",
                     "invalid_environment", "unverified"]
    task_kind: str
    valid_environment: bool
    verifier_version: str
    execution_mode: str
    checks: dict[str, Optional[bool]]
    time_to_recovery_seconds: Optional[float] = None
    useful_work_lost: Optional[float] = None
    useful_work_units: str = "witness_steps"
    mutation_count: int = 0
    invalid_tool_calls: int = 0
    evidence_ids: list[str] = Field(default_factory=list)
    reward_components: dict[str, float] = Field(default_factory=dict)
    reward: float = 0.0
    reward_version: str = ""
    sealed_at: Optional[str] = None
    notes: list[str] = Field(default_factory=list)
