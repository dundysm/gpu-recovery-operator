from __future__ import annotations

from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class EpisodeState(str, Enum):
    CREATED = "CREATED"
    LEASED = "LEASED"
    RESETTING = "RESETTING"
    CLEAN_VERIFIED = "CLEAN_VERIFIED"
    INJECTING = "INJECTING"
    FAULT_VERIFIED = "FAULT_VERIFIED"
    RUNNING = "RUNNING"
    VERIFYING = "VERIFYING"
    SEALED = "SEALED"
    CLEANING = "CLEANING"
    CLOSED = "CLOSED"
    INVALID_ENVIRONMENT = "INVALID_ENVIRONMENT"
    QUARANTINED = "QUARANTINED"


TaskKind = Literal["compute_restoration", "healthy_false_alert", "telemetry_restoration", "unrecoverable"]


class Budgets(BaseModel):
    max_tool_calls: int = 40
    max_mutations: int = 8
    max_wall_seconds: int = 600
    max_assistant_tokens: int = 24000


class PrivateCase(BaseModel):
    fault_recipe_ids: list[str]
    fault_parameters: dict[str, Any] = Field(default_factory=dict)
    expected_effect: dict[str, Any] = Field(default_factory=dict)
    tool_perturbations: list[dict[str, Any]] = Field(default_factory=list)


class PublicTask(BaseModel):
    """The ONLY task view the policy may see. Built by allowlist from CaseDefinition."""
    episode_id: str
    objective: str
    symptom: str
    symptom_source: str
    task_kind_hint: Literal["restore_or_escalate"] = "restore_or_escalate"
    resource_refs: list[str]
    budgets: Budgets


class CaseDefinition(BaseModel):
    schema_version: int = 1
    case_id: str
    split: Literal["qualification", "train", "validation", "test", "demo", "smoke", "dev"]
    environment_profile: str
    workload_profile: str
    task_kind: TaskKind = "compute_restoration"
    seed: int = 0
    mechanism_family: str
    group: str  # leakage grouping key (related source issues / mechanism variant)
    private: PrivateCase
    public_objective: str = "Restore correct GPU workload progress, or escalate with evidence if outside your authority."
    public_symptom: str
    symptom_source: str = "workload_watchdog"
    budgets: Budgets = Field(default_factory=Budgets)
    verification_profile: str = "cuda-correct-stable-v1"
    source_urls: list[str] = Field(default_factory=list)


class EpisodeRecord(BaseModel):
    episode_id: str
    case_id: str
    policy_id: str
    state: EpisodeState
    lease_id: Optional[str] = None
    terminal_reason: Optional[str] = None
    created_at: str
    execution_mode: str
