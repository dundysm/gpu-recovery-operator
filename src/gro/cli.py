"""`gro` project CLI (spec 21). Every command writes a machine-readable report and exits nonzero on a failed gate."""
from __future__ import annotations

import argparse
import json
import os
import sys

from .util import repo_root, utcnow


def _out(obj, path: str | None = None, ok: bool = True) -> int:
    if path:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        json.dump(obj, open(path, "w"), indent=2, default=str)
        obj = dict(obj, report_path=path) if isinstance(obj, dict) else obj
    print(json.dumps(obj, indent=2, default=str))
    return 0 if ok else 1


def cmd_config_validate(a):
    from .config import ConfigError, load_profile
    try:
        p = load_profile(a.profile)
    except ConfigError as e:
        return _out({"pass": False, "error": str(e)}, ok=False)
    probs = p.runtime_problems()
    return _out({"pass": not probs, "profile": p.profile, "execution_mode": p.execution_mode, "runtime_problems": probs},
                f"artifacts/reports/config-{p.profile}.json", ok=not probs)


def cmd_provenance(a):
    sys.path.insert(0, os.path.join(repo_root(), "scripts"))
    from audit_provenance import audit
    r = audit(a.lock, a.release)
    return _out(r, "artifacts/reports/provenance.json", r["pass"])


def cmd_inventory(a):
    from .config import load_yaml
    inv = load_yaml("config/model_inventory.yaml")
    total = sum(m["published_total_params_b"] for m in inv["generative_models"])
    adapters = sum((x.get("trainable_params") or 0) for x in inv.get("adapters", [])) / 1e9
    ok = total + adapters <= inv["parameter_cap_total_b"] and inv["excluded_features"]["speculative_decoding"] == "disabled"
    rows = [f"| {m['id']} | {m['official_name']} | {m['published_total_params_b']}B total / {m['published_active_params_b']}B active | {m['role']} |" for m in inv["generative_models"]]
    table = "| id | model | params | role |\n|---|---|---|---|\n" + "\n".join(rows)
    os.makedirs("artifacts/reports", exist_ok=True)
    open("artifacts/reports/model_inventory.md", "w").write(table + f"\n\nTotal generative: {total + adapters:.3f}B (cap {inv['parameter_cap_total_b']}B). "
                                                            f"Replica accounting: {inv['serving_replicas']['organizer_interpretation']}.\n")
    return _out({"pass": ok, "total_generative_b": total, "adapter_b": adapters, "cap_b": inv["parameter_cap_total_b"],
                 "replica_interpretation": inv["serving_replicas"]["organizer_interpretation"],
                 "adapter_param_count_status": "unknown until a real adapter exists" if not adapters else "recorded"},
                "artifacts/reports/model_inventory.json", ok)


def cmd_model_probe(a):
    from .training.compatibility_probe import run_probe
    base = a.base_url or os.environ.get("GRO_POLICY_BASE_URL")
    if not base:
        return _out({"pass": False, "error": "set GRO_POLICY_BASE_URL (e.g. http://<policy-box>:8000/v1) or --base-url"}, ok=False)
    r = run_probe(base, a.model, a.out, a.adapter)
    return _out({"overall": r["overall"], "report_path": r["report_path"], "steps": {k: v.get("pass") for k, v in r["steps"].items()}},
                ok=r["overall"] != "fail")


def cmd_lab_qualify(a):
    from .lab.qualify import qualify
    from .lab.recipes.catalog import RECIPES
    ids = a.recipes.split(",") if a.recipes else [r for r in RECIPES if r != "gpu_unavailable_no_spare"]
    s = qualify(a.profile, ids, a.repeats, a.out)
    return _out({k: {"qualified": v["qualified"], "outcomes": [r["outcome"] for r in v.get("runs", [])]} for k, v in s["recipes"].items()})


def cmd_workload_calibrate(a):
    from .lab.calibrate import calibrate
    r = calibrate(a.profile, a.seconds, a.out)
    return _out(r, ok=r["pass"])


def cmd_verifier_selftest(a):
    from .lab.calibrate import self_test
    r = self_test(a.profile, a.out)
    return _out(r, ok=r["pass"])


def cmd_lab_preflight(a):
    from .lab.preflight import run
    r = run(a.out)
    return _out(r, ok=r["pass"])


def _orch(profile_name: str, db: str | None = None):
    from .config import load_profile
    from .control.environment import build_environment
    from .control.orchestrator import Orchestrator
    from .retrieval.index import load as load_index
    from .storage.artifacts import ArtifactStore
    from .storage.db import Repo
    p = load_profile(profile_name)
    env = build_environment(p)
    repo = Repo(db or p.control.database_path)
    idx = load_index(p.retrieval.snapshot)
    return p, Orchestrator(p, env, repo, ArtifactStore(p.control.artifact_root), retrieval=idx.search if idx else None), repo


def cmd_episode_run(a):
    from .evaluation.runner import make_policy
    from .lab.cases import generate, load
    p, orch, repo = _orch(a.profile)
    cases = {c.case_id: c for split in generate().values() for c in split}
    if a.case_set:
        cases.update({c.case_id: c for c in load(a.case_set)})
    if a.case not in cases:
        return _out({"pass": False, "error": f"unknown case {a.case}"}, ok=False)
    name = "fixed_runbook" if a.policy == "scripted-dev" else a.policy
    pol, _ = make_policy(name, p)
    v = orch.run(cases[a.case], pol, name, name)
    return _out({"episode_id": v["episode_id"], "outcome": v["outcome"], "reward": v["reward"], "execution_mode": v["execution_mode"],
                 "checks": v["checks"], "notes": v.get("notes")}, f"{p.control.artifact_root}/episodes/{v['episode_id']}/verdict.json")


def cmd_episode_inspect(a):
    from .config import load_profile
    from .storage.db import Repo
    p = load_profile(a.profile)
    repo = Repo(p.control.database_path)
    return _out({"episode": repo.episode(a.episode_id), "verdict": repo.verdict(a.episode_id), "events": repo.events(a.episode_id)})


def cmd_evaluate(a):
    from .evaluation.runner import evaluate
    from .evaluation.report import report
    r = evaluate(a.manifest, a.sealed)
    r["report"] = report(r["dir"])
    return _out(r)


def cmd_report(a):
    from .evaluation.report import report
    return _out({"report": report(a.run, a.output)})


def cmd_data_ingest(a):
    from .retrieval.ingest import ingest
    r = ingest(a.manifest)
    return _out(r, "artifacts/reports/ingest.json", not r["errors"] or r["documents"] > 0)


def cmd_data_search(a):
    from .retrieval.index import load
    idx = load()
    if not idx:
        return _out({"error": "no snapshot; run gro data ingest"}, ok=False)
    return _out({"results": [{k: h[k] for k in ("doc_id", "score", "title", "url")} for h in idx.search(a.query, a.component, a.limit)]})


def cmd_cases(a):
    from .lab.cases import generate, leakage_audit, write
    c = write(a.out)
    leaks = leakage_audit(generate())
    return _out({"counts": c, "leakage_problems": leaks}, "artifacts/reports/cases.json", not leaks)


def cmd_gym_export(a):
    from .gym.task_adapter import export
    n = export(f"scenarios/splits/{a.split}.jsonl", a.out)
    return _out({"rows": n, "out": a.out})


def cmd_gym_validate(a):
    rep = {"python": sys.version.split()[0]}
    try:
        import nemo_gym  # type: ignore
        from nemo_gym.base_resources_server import ReverifyMode  # type: ignore # noqa
        rep["nemo_gym"] = getattr(nemo_gym, "__version__", "unknown")
        from .gym.resource_server import GroResourcesServerConfig
        rep["reverify_mode"] = GroResourcesServerConfig.REVERIFY_MODE.value
        rep["pass"] = rep["reverify_mode"] == "unsupported"
    except Exception as e:  # noqa: BLE001
        rep.update(pass_=False, error=repr(e), hint="install nemo_gym from git tag v0.6.0 (python>=3.13.14) or use NeMo RL v0.7.0's vendored copy")
        rep["pass"] = False
    return _out(rep, "artifacts/reports/gym-validate.json", rep["pass"])


def cmd_dataset_build(a):
    from .config import load_profile
    from .storage.artifacts import ArtifactStore
    from .storage.db import Repo
    from .training.dataset import build_sft
    p = load_profile(a.profile)
    return _out(build_sft(Repo(a.db or p.control.database_path), ArtifactStore(a.artifacts or p.control.artifact_root), a.split, a.output))


def cmd_policy(a):
    from .policy_registry import Registry
    r = Registry()
    if a.action == "register":
        return _out(r.register_adapter(a.name, a.adapter_dir, a.algorithm, a.training_run))
    if a.action == "promote":
        try:
            return _out(r.promote(a.name))
        except PermissionError as e:
            return _out({"pass": False, "error": str(e)}, ok=False)
    if a.action == "rollback":
        return _out(r.rollback(a.name))
    return _out(r.get(a.name))


def cmd_serve(a):
    import uvicorn
    from .control.api import build_app
    uvicorn.run(build_app(a.profile), host=a.host, port=a.port)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="gro")
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("config"); c.add_argument("action", choices=["validate"]); c.add_argument("--profile", required=True); c.set_defaults(f=cmd_config_validate)
    c = sp.add_parser("provenance"); c.add_argument("action", choices=["audit"]); c.add_argument("--lock", default="config/dependencies.lock.yaml"); c.add_argument("--release", action="store_true"); c.set_defaults(f=cmd_provenance)
    m = sp.add_parser("model"); msp = m.add_subparsers(dest="sub", required=True)
    c = msp.add_parser("inventory"); c.add_argument("--check-cap", action="store_true"); c.set_defaults(f=cmd_inventory)
    c = msp.add_parser("probe"); c.add_argument("--profile", default="lab"); c.add_argument("--base-url"); c.add_argument("--model", default="lightning-base")
    c.add_argument("--adapter"); c.add_argument("--out", default="artifacts/probe"); c.add_argument("--include-training", action="store_true"); c.add_argument("--include-adapter-reload", action="store_true"); c.set_defaults(f=cmd_model_probe)
    l = sp.add_parser("lab"); lsp = l.add_subparsers(dest="sub", required=True)
    c = lsp.add_parser("preflight"); c.add_argument("--profile", default="lab-single"); c.add_argument("--out", default="artifacts/reports/preflight.json"); c.set_defaults(f=cmd_lab_preflight)
    c = lsp.add_parser("qualify"); c.add_argument("--profile", default="lab-single"); c.add_argument("--recipes"); c.add_argument("--repeats", type=int, default=2); c.add_argument("--out", default="artifacts/lab/qualification"); c.set_defaults(f=cmd_lab_qualify)
    c = lsp.add_parser("cases"); c.add_argument("--out", default="scenarios/splits"); c.set_defaults(f=cmd_cases)
    w = sp.add_parser("workload"); wsp = w.add_subparsers(dest="sub", required=True)
    c = wsp.add_parser("calibrate"); c.add_argument("--profile", default="lab-single"); c.add_argument("--seconds", type=float, default=30); c.add_argument("--out", default="artifacts/lab/calibration.json"); c.set_defaults(f=cmd_workload_calibrate)
    vf = sp.add_parser("verifier"); vsp = vf.add_subparsers(dest="sub", required=True)
    c = vsp.add_parser("self-test"); c.add_argument("--profile", default="lab-single"); c.add_argument("--out", default="artifacts/lab/verifier_selftest.json"); c.set_defaults(f=cmd_verifier_selftest)
    e = sp.add_parser("episode"); esp = e.add_subparsers(dest="sub", required=True)
    c = esp.add_parser("run"); c.add_argument("--case", required=True); c.add_argument("--policy", required=True); c.add_argument("--profile", required=True); c.add_argument("--case-set"); c.set_defaults(f=cmd_episode_run)
    c = esp.add_parser("inspect"); c.add_argument("episode_id"); c.add_argument("--profile", default="development"); c.set_defaults(f=cmd_episode_inspect)
    c = sp.add_parser("evaluate"); c.add_argument("--manifest", required=True); c.add_argument("--sealed", action="store_true"); c.set_defaults(f=cmd_evaluate)
    c = sp.add_parser("report"); c.add_argument("--run", required=True); c.add_argument("--output"); c.set_defaults(f=cmd_report)
    d = sp.add_parser("data"); dsp = d.add_subparsers(dest="sub", required=True)
    c = dsp.add_parser("ingest"); c.add_argument("--manifest", default="config/retrieval.yaml"); c.set_defaults(f=cmd_data_ingest)
    c = dsp.add_parser("search"); c.add_argument("query"); c.add_argument("--component"); c.add_argument("--limit", type=int, default=5); c.set_defaults(f=cmd_data_search)
    g = sp.add_parser("gym"); gsp = g.add_subparsers(dest="sub", required=True)
    c = gsp.add_parser("export"); c.add_argument("--split", required=True); c.add_argument("--out", required=True); c.set_defaults(f=cmd_gym_export)
    c = gsp.add_parser("validate-config"); c.add_argument("--config"); c.set_defaults(f=cmd_gym_validate)
    ds = sp.add_parser("dataset"); dssp = ds.add_subparsers(dest="sub", required=True)
    c = dssp.add_parser("build"); c.add_argument("--split", required=True); c.add_argument("--output", required=True); c.add_argument("--profile", default="lab-single"); c.add_argument("--db"); c.add_argument("--artifacts"); c.set_defaults(f=cmd_dataset_build)
    c = sp.add_parser("policy"); c.add_argument("action", choices=["show", "register", "promote", "rollback"]); c.add_argument("name")
    c.add_argument("--adapter-dir"); c.add_argument("--algorithm", default="sft"); c.add_argument("--training-run", default=""); c.set_defaults(f=cmd_policy)
    c = sp.add_parser("serve"); c.add_argument("--profile", default="development"); c.add_argument("--host", default="127.0.0.1"); c.add_argument("--port", type=int, default=8080); c.set_defaults(f=cmd_serve)
    a = ap.parse_args(argv)
    return a.f(a)


if __name__ == "__main__":
    sys.exit(main())
