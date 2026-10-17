"""Profile loading and validation (spec 29.1)."""
from __future__ import annotations

import os
from typing import Any, Literal, Optional

import yaml
from pydantic import BaseModel, Field, model_validator

from .util import repo_root

PLACEHOLDER_PREFIXES = ("configure-", "RESOLVE_", "resolved-")


class ConfigError(Exception):
    pass


class ClusterCfg(BaseModel):
    kubeconfig_env: Optional[str] = None
    managed_namespaces: list[str]
    registered_nodes: dict[str, str]
    required_physical_gpu_workers: int = 0
    single_node_declared: bool = False
    require_network_policy_enforcement: bool = False
    require_spare_for_evacuation: bool = False


class ControlCfg(BaseModel):
    database_path: str
    artifact_root: str
    lease_ttl_seconds: int = 60
    lease_heartbeat_seconds: int = 10


class PolicyCfg(BaseModel):
    endpoint_env: str = "GRO_POLICY_BASE_URL"
    registered_policy: str
    max_context_tokens: int = 32768
    max_assistant_tokens_per_episode: int = 24000
    temperature: float = 0.8
    external_draft_model: Optional[str] = None


class EpisodeCfg(BaseModel):
    max_wall_seconds: int = 600
    max_tool_calls: int = 40
    max_mutations: int = 8
    reset_before_each_rollout: bool = True
    seal_before_cleanup: bool = True


class VerificationCfg(BaseModel):
    profile: str
    stability_window_seconds: int = 45
    minimum_fresh_correctness_samples: int = 3
    require_gpu_execution: bool = True
    require_all_ranks: bool = True
    require_neighbor_check: bool = True
    calibration_artifact: Optional[str] = None


class RetrievalCfg(BaseModel):
    engine: Literal["bm25"] = "bm25"
    snapshot: str
    top_k: int = 5
    max_excerpt_characters: int = 1600


class LabCfg(BaseModel):
    injection_enabled: bool = False
    allow_unqualified_recipes: bool = False


class Profile(BaseModel):
    schema_version: int
    profile: str
    execution_mode: Literal["simulated", "physical_gpu"]
    cluster: ClusterCfg
    control: ControlCfg
    policy: PolicyCfg
    episode: EpisodeCfg
    verification: VerificationCfg
    retrieval: RetrievalCfg
    lab: LabCfg = Field(default_factory=LabCfg)

    @model_validator(mode="after")
    def _rules(self) -> "Profile":
        errs: list[str] = []
        if self.control.lease_heartbeat_seconds * 3 > self.control.lease_ttl_seconds:
            errs.append("lease heartbeat must be <= TTL/3")
        if not self.episode.seal_before_cleanup:
            errs.append("seal_before_cleanup may not be disabled")
        if self.policy.external_draft_model:
            errs.append("external draft model (speculative decoding) adds a generative model; forbidden by inventory")
        if self.profile == "operator" and self.lab.injection_enabled:
            errs.append("operator profile rejects injection_enabled: true")
        if self.execution_mode == "simulated" and self.profile not in ("development",):
            errs.append("simulated execution only allowed in the development profile")
        if errs:
            raise ValueError("; ".join(errs))
        return self

    def runtime_problems(self) -> list[str]:
        """Checks that only matter when actually running against hardware (placeholders etc.)."""
        p: list[str] = []
        if self.execution_mode != "physical_gpu":
            return p
        for k, v in self.cluster.registered_nodes.items():
            if str(v).startswith(PLACEHOLDER_PREFIXES):
                p.append(f"cluster.registered_nodes.{k} is a placeholder ({v})")
        n_nodes = len(set(self.cluster.registered_nodes.values()))
        if n_nodes < self.cluster.required_physical_gpu_workers:
            p.append("fewer registered nodes than required_physical_gpu_workers")
        if self.verification.profile.startswith("collective") and self.cluster.required_physical_gpu_workers < 2 \
                and not self.cluster.single_node_declared:
            p.append("collective verification profile needs 2 workers or an explicit single_node_declared")
        ca = self.verification.calibration_artifact
        if not ca or ca.startswith(PLACEHOLDER_PREFIXES) or not os.path.exists(os.path.join(repo_root(), ca)):
            p.append("verification.calibration_artifact missing: run `gro workload calibrate` first")
        if self.cluster.kubeconfig_env and not os.environ.get(self.cluster.kubeconfig_env):
            p.append(f"env {self.cluster.kubeconfig_env} not set")
        # the policy endpoint is only required by model policies (ChatClient raises ModelUnavailable when unset);
        # baselines, qualification and calibration run without it.
        return p


def load_yaml(path: str) -> Any:
    if not os.path.isabs(path):
        path = os.path.join(repo_root(), path)
    with open(path) as f:
        return yaml.safe_load(f)


def load_profile(name_or_path: str) -> Profile:
    path = name_or_path if name_or_path.endswith(".yaml") else f"config/profiles/{name_or_path}.yaml"
    try:
        return Profile.model_validate(load_yaml(path))
    except FileNotFoundError as e:
        raise ConfigError(f"profile not found: {path}") from e
    except ValueError as e:
        raise ConfigError(str(e)) from e
