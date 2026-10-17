"""Case-set generator: mechanism variants x environment variants x tool perturbations, split by group.

Test holds out (a) whole compositions never seen in training, (b) parameter variants, and
(c) perturbation x mechanism pairings. Groups keep related variants in one split (spec 15.2).
"""
from __future__ import annotations

import json
import os

from ..schemas.episodes import Budgets, CaseDefinition, PrivateCase
from .recipes.catalog import RECIPES

SYMPTOMS = {
    "compute_restoration": "Workload watchdog: no verified useful progress on workload_primary for 120s.",
    "healthy_false_alert": "Workload watchdog: no verified useful progress on workload_primary for 120s.",
    "telemetry_restoration": "Alert: GPU utilization metrics missing for the GPU nodes.",
    "unrecoverable": "Workload watchdog: no verified useful progress on workload_primary for 120s.",
}

VARIANTS = {
    "nccl_wrong_socket_interface": [{"iface": "ib-missing0"}, {"iface": "ens5"}, {"iface": "bond0"}, {"iface": "eth9"}],
    "rendezvous_netpol_denial": [{"ports": [8000]}, {"ports": [8000, 29501]}, {"ports": []}],
    "rendezvous_service_selector": [{"app": "gro-collective-v0"}, {"app": "collective"}, {"app": "gro-trainer"}],
    "rendezvous_port_mismatch": [{"port": 29501}, {"port": 29400}, {"port": 23456}],
    "cuda_oom_batch": [{"batch": 32}, {"batch": 24}, {"batch": 64}, {"batch": 16}],
    "device_visibility": [{"dev": "3"}, {"dev": "1"}, {"dev": "GPU-00000000"}],
    "device_plugin_zero_gpus": [{"node": "sim-gpu-b"}, {"node": "sim-gpu-a"}],
    "wrong_gpu_resource_key": [{"key": "nvidia.com/gpu-shared"}, {"key": "nvidia.com/mig-1g.10gb"}],
    "node_selector_mismatch": [{}],
    "runtime_class_missing": [{}],
    "dcgm_exporter_down": [{}],
    "healthy_false_alert": [{}],
    "gpu_unavailable_no_spare": [{}],
}
TRAIN_COMPOSITIONS = [("cuda_oom_batch", "rendezvous_netpol_denial"), ("wrong_gpu_resource_key", "nccl_wrong_socket_interface")]
TEST_COMPOSITIONS = [("cuda_oom_batch", "nccl_wrong_socket_interface"), ("device_visibility", "rendezvous_service_selector"),
                     ("node_selector_mismatch", "rendezvous_port_mismatch")]
PERTURBATIONS = [
    [{"type": "lost_response", "tool": "patch_workload_config", "phase": "post", "nth": 1}],
    [{"type": "unavailable", "tool": "get_logs", "nth": 1}],
    [{"type": "rv_conflict", "tool": "patch_workload_config", "nth": 1}],
]


def _case(cid, split, rids, params, group, perturb=None) -> CaseDefinition:
    kind = RECIPES[rids[0]].task_kind
    fam = "+".join(RECIPES[r].mechanism_family for r in rids)
    return CaseDefinition(case_id=cid, split=split, environment_profile="development", workload_profile="collective-small",
                          task_kind=kind, mechanism_family=fam, group=group,
                          private=PrivateCase(fault_recipe_ids=list(rids), fault_parameters=params, tool_perturbations=perturb or []),
                          public_symptom=SYMPTOMS[kind], budgets=Budgets(),
                          source_urls=sorted({u for r in rids for u in RECIPES[r].source_urls}))


def generate() -> dict[str, list[CaseDefinition]]:
    out: dict[str, list[CaseDefinition]] = {"train": [], "validation": [], "test": [], "smoke": [], "dev": []}
    for rid, vs in VARIANTS.items():
        for i, p in enumerate(vs):
            # variant 0,1 -> train ; 2 -> validation ; 3 -> test (single-variant recipes go to all splits as distinct seeds)
            split = "train" if i < 2 else ("validation" if i == 2 else "test")
            if len(vs) == 1:
                for sp in ("train", "validation", "test"):
                    out[sp].append(_case(f"{sp}-{rid}-v0", sp, [rid], {rid: p}, f"{rid}"))
                continue
            out[split].append(_case(f"{split}-{rid}-v{i}", split, [rid], {rid: p}, f"{rid}-v{i}"))
        if len(vs) == 2:
            out["test"].append(_case(f"test-{rid}-v1x", "test", [rid], {rid: vs[1]}, f"{rid}-v1x"))
    for a, b in TRAIN_COMPOSITIONS:
        out["train"].append(_case(f"train-{a}+{b}", "train", [a, b], {}, f"comp-{a}+{b}"))
    for a, b in TEST_COMPOSITIONS:
        out["test"].append(_case(f"test-{a}+{b}", "test", [a, b], {}, f"comp-{a}+{b}"))
    for j, pert in enumerate(PERTURBATIONS):
        out["train"].append(_case(f"train-oom-pert{j}", "train", ["cuda_oom_batch"], {"cuda_oom_batch": {"batch": 32}}, "cuda_oom_batch-v0", pert))
        out["test"].append(_case(f"test-visibility-pert{j}", "test", ["device_visibility"], {"device_visibility": {"dev": "1"}}, f"device_visibility-pert{j}", pert))
    out["smoke"] = [c.model_copy(update={"split": "smoke", "case_id": c.case_id.replace("train", "smoke")})
                    for c in out["train"] if c.case_id in ("train-nccl_wrong_socket_interface-v0", "train-healthy_false_alert-v0")]
    out["dev"] = [_case("dev-n01-a", "dev", ["nccl_wrong_socket_interface"], {}, "dev"),
                  _case("dev-c01-a", "dev", ["cuda_oom_batch", "rendezvous_netpol_denial"], {}, "dev-c"),
                  _case("dev-pert-a", "dev", ["cuda_oom_batch"], {}, "dev-p", PERTURBATIONS[0])]
    return out


def write(dirpath: str) -> dict:
    os.makedirs(dirpath, exist_ok=True)
    counts = {}
    for split, cases in generate().items():
        with open(os.path.join(dirpath, f"{split}.jsonl"), "w") as f:
            for c in cases:
                f.write(c.model_dump_json() + "\n")
        counts[split] = len(cases)
    return counts


def load(path: str) -> list[CaseDefinition]:
    with open(path) as f:
        return [CaseDefinition.model_validate_json(l) for l in f if l.strip()]


def leakage_audit(splits: dict[str, list[CaseDefinition]]) -> list[str]:
    problems = []
    groups = {s: {c.group for c in cs} for s, cs in splits.items() if s in ("train", "validation", "test")}
    for a in groups:
        for b in groups:
            if a < b and groups[a] & groups[b]:
                inter = groups[a] & groups[b]
                single = {g for g in inter if len(VARIANTS.get(g, [0, 0])) == 1}
                if inter - single:
                    problems.append(f"group overlap {a}/{b}: {sorted(inter - single)}")
    return problems
