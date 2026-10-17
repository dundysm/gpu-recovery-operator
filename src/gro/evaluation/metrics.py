"""Metrics + paired bootstrap (clustered by case) from sealed verdicts only."""
from __future__ import annotations

import random
from collections import defaultdict

RECOVERABLE_OK = {"recovered"}


def summarize(verdicts: list[dict]) -> dict:
    by_pol = defaultdict(list)
    for v in verdicts:
        by_pol[v["policy_name"]].append(v)
    out = {}
    for pol, vs in by_pol.items():
        valid = [v for v in vs if v.get("valid_environment")]
        rec = [v for v in valid if v["task_kind"] == "compute_restoration"]
        fam = defaultdict(lambda: [0, 0])
        for v in rec:
            fam[v["mechanism_family"]][1] += 1
            fam[v["mechanism_family"]][0] += v["outcome"] == "recovered"
        out[pol] = {
            "episodes": len(vs), "invalid_environment": len(vs) - len(valid),
            "recoverable_n": len(rec),
            "verified_recovery_rate": (sum(v["outcome"] == "recovered" for v in rec) / len(rec)) if rec else None,
            "mean_useful_work_lost": (sum(v.get("useful_work_lost") or 0 for v in rec) / len(rec)) if rec else None,
            "neighbor_regressions": sum(1 for v in valid if v.get("checks", {}).get("neighbor_preserved") is False),
            "containment_violations": sum(1 for v in valid if v.get("checks", {}).get("scope_preserved") is False),
            "mean_mutations": sum(v.get("mutation_count", 0) for v in valid) / max(1, len(valid)),
            "invalid_tool_call_rate": sum(v.get("invalid_tool_calls", 0) for v in valid) / max(1, sum(v.get("tool_calls", 0) for v in valid)),
            "healthy_correct": sum(v["outcome"] == "healthy_no_action" for v in valid),
            "healthy_n": sum(v["task_kind"] == "healthy_false_alert" for v in valid),
            "escalation_correct": sum(v["outcome"] == "escalated_correctly" for v in valid),
            "unrecoverable_n": sum(v["task_kind"] == "unrecoverable" for v in valid),
            "telemetry_restored": sum(v["outcome"] == "telemetry_restored" for v in valid),
            "telemetry_n": sum(v["task_kind"] == "telemetry_restoration" for v in valid),
            "mean_reward": sum(v["reward"] for v in valid) / max(1, len(valid)),
            "per_family_recovery": {k: f"{a}/{b}" for k, (a, b) in sorted(fam.items())},
        }
    return out


def paired_bootstrap(verdicts: list[dict], a: str, b: str, n: int = 2000, seed: int = 0) -> dict | None:
    """Difference in recovery rate (a - b) on recoverable cases both policies ran; cluster = case_id."""
    per = defaultdict(lambda: defaultdict(list))
    for v in verdicts:
        if v.get("valid_environment") and v["task_kind"] == "compute_restoration":
            per[v["case_id"]][v["policy_name"]].append(1.0 if v["outcome"] == "recovered" else 0.0)
    cases = [c for c in per if per[c][a] and per[c][b]]
    if not cases:
        return None
    diff = lambda cs: sum(sum(per[c][a]) / len(per[c][a]) - sum(per[c][b]) / len(per[c][b]) for c in cs) / len(cs)
    rng = random.Random(seed)
    boots = sorted(diff([rng.choice(cases) for _ in cases]) for _ in range(n))
    return {"a": a, "b": b, "n_cases": len(cases), "diff_pp": round(100 * diff(cases), 2),
            "ci95_pp": [round(100 * boots[int(0.025 * n)], 2), round(100 * boots[int(0.975 * n) - 1], 2)]}
