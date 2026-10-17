"""`gro evaluate`: paired, interleaved runs of every policy on every case (spec 17.4)."""
from __future__ import annotations

import json
import os
import random

from ..config import load_profile, load_yaml
from ..control.environment import build_environment
from ..control.orchestrator import Orchestrator
from ..lab.cases import load
from ..retrieval.index import load as load_index
from ..storage.artifacts import ArtifactStore
from ..storage.db import Repo
from ..util import new_id, sha256_file, sha256_obj, utcnow
from .baselines import BASELINES


def make_policy(name: str, profile):
    if name in BASELINES:
        return BASELINES[name](), "baseline"
    from ..agent.loop import ModelPolicy
    from ..agent.model_client import ChatClient
    from ..policy_registry import Registry
    man = Registry(profile).get(name)
    return ModelPolicy(ChatClient(model=man["served_model_name"]), temperature=profile.policy.temperature), "model"


def evaluate(manifest_path: str, sealed: bool = False) -> dict:
    m = load_yaml(manifest_path)
    if sealed and m.get("status") != "frozen":
        raise SystemExit("refusing --sealed on an unfrozen manifest")
    if "test" in m["case_set"] and not sealed and m.get("status") == "frozen":
        raise SystemExit("frozen test manifests must be run with --sealed")
    profile = load_profile(m["profile"])
    run_id = new_id("eval")
    env = build_environment(profile)
    root = os.path.join(profile.control.artifact_root, "evaluations", run_id)
    repo = Repo(os.path.join(root, "episodes.sqlite"))
    store = ArtifactStore(os.path.join(root, "artifacts"))
    idx = load_index(profile.retrieval.snapshot)
    orch = Orchestrator(profile, env, repo, store, retrieval=idx.search if idx else None)
    cases = load(m["case_set"])
    rng = random.Random(m.get("randomization_seed", 0))
    rows = []
    for case in cases:
        for trial in range(m.get("trials_per_case", 1)):
            order = list(m["policies"])
            rng.shuffle(order)          # randomized within case
            for pname in order:
                pol, kind = make_policy(pname, profile)
                v = orch.run(case, pol, pname, pname)
                v = dict(v, policy_name=pname, trial=trial)
                rows.append(v)
    with open(os.path.join(root, "episodes.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")
    meta = {"run_id": run_id, "manifest": m, "manifest_sha256": sha256_file(manifest_path) if os.path.exists(manifest_path) else None,
            "case_set_sha256": sha256_file(m["case_set"]), "execution_mode": env.execution_mode, "sealed": sealed,
            "finished": utcnow(), "episodes": len(rows), "corpus_present": idx is not None}
    with open(os.path.join(root, "manifest.json"), "w") as f:
        json.dump(meta, f, indent=2, default=str)
    return {"run_id": run_id, "dir": root, "episodes": len(rows)}
