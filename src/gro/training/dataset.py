"""Build SFT data ONLY from independently verified episodes (spec 15.5)."""
from __future__ import annotations

import json
import os

from ..storage.artifacts import ArtifactStore
from ..storage.db import Repo

GOOD = {"recovered", "healthy_no_action", "telemetry_restored", "escalated_correctly"}


def build_sft(repo: Repo, store: ArtifactStore, split: str, out: str, require_model_policy: bool = True) -> dict:
    rows, skipped = [], {}
    for ep in repo.q("SELECT episode_id, split, policy_name FROM episodes WHERE split=?", (split,)):
        v = repo.verdict(ep["episode_id"])
        why = None
        if not v or not v.get("valid_environment"):
            why = "invalid_or_unsealed"
        elif v["outcome"] not in GOOD:
            why = f"outcome:{v['outcome']}"
        elif v.get("notes") and any("unknown evidence" in n for n in v["notes"]):
            why = "invented_evidence"
        traj = store.get_json(v["trajectory_ref"]["uri"]) if v and v.get("trajectory_ref") else None
        msgs = (traj or {}).get("trajectory", {}).get("messages")
        if not why and not msgs:
            why = "no_model_messages (baseline/simulated policy)" if require_model_policy else None
        if why:
            skipped[why] = skipped.get(why, 0) + 1
            continue
        rows.append({"messages": msgs, "episode_id": ep["episode_id"], "outcome": v["outcome"], "reward": v["reward"],
                     "execution_mode": v["execution_mode"], "loss_mask": "assistant_only"})
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return {"rows": len(rows), "skipped": skipped, "output": out,
            "warning": "rows from execution_mode=simulated are NOT valid training evidence for hardware claims"
            if any(r["execution_mode"] == "simulated" for r in rows) else None}
