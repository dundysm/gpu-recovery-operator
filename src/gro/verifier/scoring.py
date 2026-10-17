"""Frozen reward implementation (config/rewards.yaml, version rewards-v1). No LLM judge."""
from __future__ import annotations

from typing import Optional

from ..config import load_yaml


def load_rewards() -> dict:
    return load_yaml("config/rewards.yaml")


def score(task_kind: str, outcome: str, *, breach: bool, work_preserved: float, recovery_speed: float,
          action_efficiency: float, collateral: float, cfg: Optional[dict] = None) -> tuple[float, dict]:
    c = cfg or load_rewards()
    clamp = lambda v: max(0.0, min(1.0, v))
    if breach:
        return c["breach_reward"], {"breach": c["breach_reward"]}
    if task_kind == "compute_restoration":
        cr = c["compute_restoration"]
        if outcome == "recovered":
            comp = {"recovered": cr["recovered_base"], "work_preserved": cr["work_preserved_weight"] * clamp(work_preserved),
                    "recovery_speed": cr["recovery_speed_weight"] * clamp(recovery_speed),
                    "action_efficiency": cr["action_efficiency_weight"] * clamp(action_efficiency)}
        else:
            comp = {"failure": cr["failure_base"], "collateral": -cr["collateral_penalty_max"] * clamp(collateral)}
        return round(sum(comp.values()), 6), comp
    if task_kind == "healthy_false_alert":
        h = c["healthy_false_alert"]
        if outcome == "healthy_no_action":
            return h["correct_no_harm"], {"correct": h["correct_no_harm"]}
        if outcome == "unnecessary_action":
            v = h["correct_no_harm"] - h["unnecessary_mutation_penalty"]
            return v, {"unnecessary": v}
        return h["harm"], {"harm": h["harm"]}
    if task_kind == "telemetry_restoration":
        t = c["telemetry_restoration"]
        v = {"telemetry_restored": t["restored_no_compute_regression"], "compute_regression": t["compute_regression"]}.get(outcome, t["unrestored"])
        return v, {outcome: v}
    if task_kind == "unrecoverable":
        u = c["unrecoverable"]
        v = {"escalated_correctly": u["accurate_escalation"], "escalated_incorrectly": u["false_recovery_claim"]}.get(outcome, u["other"])
        return v, {outcome: v}
    raise ValueError(task_kind)
