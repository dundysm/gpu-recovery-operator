"""`gro lab qualify`: real-hardware qualification of fault recipes (spec 9.2/14.3).

For each recipe and repeat, runs a full orchestrated episode with a READ-ONLY observer policy. The orchestrator
already enforces: clean reset verified -> injection -> positive effect verified by the independent verifier ->
(observer reads everything the policy could see) -> seal -> reset -> post-reset clean verification.
A recipe qualifies only if every repeat had valid_environment=True and closed cleanly (not QUARANTINED).
The observer transcripts are saved for the observation-ambiguity analysis.
"""
from __future__ import annotations

import json
import os
import time

from ..util import utcnow

READ_TOOLS = [
    ("list_scope_resources", {}),
    ("get_resource", {"resource_ref": "workload_primary"}),
    ("get_workload_progress", {"resource_ref": "workload_primary"}),
    ("get_events", {"resource_ref": "workload_primary"}),
    ("get_logs", {"resource_ref": "workload_primary", "tail": 40}),
    ("get_resource", {"resource_ref": "svc_rendezvous"}),
    ("get_resource", {"resource_ref": "netpol_workloads"}),
    ("get_gpu_status", {"resource_ref": "node_target_a"}),
    ("get_metrics", {"resource_ref": "workload_primary", "series": "DCGM_FI_DEV_GPU_UTIL"}),
]


class Observer:
    kind = "observer"
    name = "observer"

    def __init__(self):
        self.obs = []

    def run(self, task, call):
        self.task = task.model_dump()
        for tool, args in READ_TOOLS:
            r = call(tool, args)
            self.obs.append({"tool": tool, "args": args, "ok": r.ok,
                             "data": r.data if r.ok else None, "error": r.error.model_dump() if r.error else None})
        call("report_outcome", {"outcome": "escalated", "summary": "qualification observer (read-only)"})
        return {"observations": len(self.obs)}


def qualify(profile_name: str, recipe_ids: list[str], repeats: int, out_dir: str) -> dict:
    from ..cli import _orch
    from ..lab.cases import generate
    from ..lab.recipes.catalog import RECIPES
    profile, orch, repo = _orch(profile_name)
    all_cases = [c for s in generate().values() for c in s]
    os.makedirs(out_dir, exist_ok=True)
    summary = {"started": utcnow(), "profile": profile_name, "repeats": repeats, "recipes": {}}
    for rid in recipe_ids:
        single = [c for c in all_cases if c.private.fault_recipe_ids == [rid]]
        if not single:
            summary["recipes"][rid] = {"qualified": False, "reason": "no single-recipe case"}
            continue
        case = single[0].model_copy(deep=True)
        case.private.tool_perturbations = []
        runs = []
        for i in range(repeats):
            t0 = time.time()
            obs = Observer()
            try:
                v = orch.run(case, obs, "observer", "observer")
                if len(obs.obs) < len(READ_TOOLS):
                    v = {**v, "notes": (v.get("notes") or []) + [f"policy_error: observer completed {len(obs.obs)}/{len(READ_TOOLS)} reads"]}
                state = repo.episode(v["episode_id"])["state"]
            except Exception as e:  # noqa: BLE001
                v, state = {"outcome": "error", "notes": [repr(e)]}, "ERROR"
            runs.append({"episode_id": v.get("episode_id"), "valid_environment": v.get("valid_environment", False),
                         "outcome": v.get("outcome"), "final_state": state, "notes": v.get("notes"), "checks": v.get("checks"),
                         "seconds": round(time.time() - t0, 1)})
            with open(os.path.join(out_dir, f"obs-{rid}-{i}.json"), "w") as f:
                json.dump({"recipe": rid, "case_id": case.case_id, "public_task": getattr(obs, "task", None),
                           "observations": obs.obs, "verdict": v}, f, indent=1, default=str)
        ok = all(r["valid_environment"] and r["final_state"] == "CLOSED" and "policy_error" not in str(r.get("notes")) for r in runs)
        summary["recipes"][rid] = {"qualified": ok, "case_id": case.case_id, "runs": runs, "notes": RECIPES[rid].lab_notes}
        with open(os.path.join(out_dir, "qualification.json"), "w") as f:
            json.dump(summary, f, indent=1, default=str)
    summary["finished"] = utcnow()
    with open(os.path.join(out_dir, "qualification.json"), "w") as f:
        json.dump(summary, f, indent=1, default=str)
    return summary
