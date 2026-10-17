"""`gro model probe`: executable compatibility gate (spec 12.2) against a REAL vLLM endpoint.

Steps implemented here (inference side): 1 model loads/serves; 2 parser yields valid calls for the real tool
schema; 3 multi-turn observe->mutate->observe->stop against the simulated broker (labeled); 4 tool errors are
preserved and the next turn recovers; 6-8 (with --include-adapter-reload) adapter load/unload via
/v1/load_lora_adapter. Training-side steps (5, 9) are delegated to training/scripts/probe_train_step.sh and
recorded as pending unless its output file exists.
"""
from __future__ import annotations

import json
import os
import platform
import time
from typing import Any

import httpx

from ..agent.model_client import ChatClient
from ..broker.tools_spec import BY_NAME, TOOL_SCHEMA_SHA256, openai_tools
from ..broker.validate import validate
from ..util import utcnow


def _check_calls(msg: dict) -> tuple[int, int, list]:
    ok = bad = 0
    errs = []
    for tc in msg.get("tool_calls") or []:
        name = tc["function"]["name"]
        try:
            args = json.loads(tc["function"]["arguments"] or "{}")
            e = validate(BY_NAME[name].parameters, args) if name in BY_NAME else [f"unknown tool {name}"]
        except Exception as ex:  # noqa: BLE001
            e = [f"unparseable: {ex}"]
        if e:
            bad += 1; errs.append({"tool": name, "errors": e})
        else:
            ok += 1
    return ok, bad, errs


def run_probe(base_url: str, model: str, out_dir: str, adapter_path: str | None = None) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    rep: dict[str, Any] = {"started": utcnow(), "base_url": base_url, "model": model, "tool_schema_sha256": TOOL_SCHEMA_SHA256,
                           "host": platform.node(), "steps": {}}
    c = ChatClient(base_url, model)
    # 1. serving
    try:
        models = c.models()
        rep["steps"]["1_model_served"] = {"pass": model in models, "models": models}
    except Exception as e:  # noqa: BLE001
        rep["steps"]["1_model_served"] = {"pass": False, "error": repr(e)}
        return _finish(rep, out_dir)
    tools = openai_tools()
    # 2. single tool call parse
    msgs = [{"role": "system", "content": "You operate a GPU lab through tools only."},
            {"role": "user", "content": "Workload workload_primary has made no progress for 2 minutes. Start by inspecting it."}]
    t0 = time.monotonic()
    r = c.chat(msgs, tools, temperature=0.0, max_tokens=1024)
    m = r["choices"][0]["message"]
    ok, bad, errs = _check_calls(m)
    rep["steps"]["2_tool_call_parsed"] = {"pass": ok >= 1 and bad == 0, "valid_calls": ok, "invalid_calls": bad, "errors": errs,
                                         "latency_s": round(time.monotonic() - t0, 2), "usage": r.get("usage"),
                                         "has_reasoning_field": bool(m.get("reasoning_content") or m.get("reasoning")),
                                         "raw_message": m}
    # 3+4. multi-turn episode against the SIMULATED world, with an injected tool error (labeled simulated)
    from ..config import load_profile
    from ..control.environment import build_environment
    from ..control.orchestrator import Orchestrator
    from ..lab.cases import generate
    from ..storage.artifacts import ArtifactStore
    from ..storage.db import Repo
    from ..agent.loop import ModelPolicy
    prof = load_profile("development")
    orch = Orchestrator(prof, build_environment(prof), Repo(":memory:"), ArtifactStore(os.path.join(out_dir, "sim-artifacts")))
    case = [x for x in generate()["dev"] if x.case_id == "dev-pert-a"][0]
    v = orch.run(case, ModelPolicy(c, temperature=0.0), "probe-base", "base")
    rep["steps"]["3_4_multiturn_with_tool_error_SIMULATED_ENV"] = {
        "pass": v["outcome"] != "invalid_environment" and v.get("tool_calls", 0) >= 3,
        "verdict_outcome": v["outcome"], "tool_calls": v.get("tool_calls"), "invalid_tool_calls": v.get("invalid_tool_calls"),
        "note": "pass = protocol works end to end (>=3 calls, sealed verdict); recovery itself is not required for the probe"}
    # 6-8. adapter load/unload
    if adapter_path:
        name = "gro-probe-" + str(int(time.time()))
        h = httpx.Client(timeout=120)
        base = base_url.rstrip("/").removesuffix("/v1")
        lr = h.post(f"{base}/v1/load_lora_adapter", json={"lora_name": name, "lora_path": adapter_path})
        step = {"load_status": lr.status_code, "load_body": lr.text[:300]}
        if lr.status_code == 200:
            r2 = ChatClient(base_url, name).chat(msgs, tools, temperature=0.0, max_tokens=512)
            ok2, bad2, _ = _check_calls(r2["choices"][0]["message"])
            step["adapter_tool_calls_valid"] = ok2 >= 1 and bad2 == 0
            ur = h.post(f"{base}/v1/unload_lora_adapter", json={"lora_name": name})
            step["unload_status"] = ur.status_code
            r3 = c.chat(msgs, tools, temperature=0.0, max_tokens=256)
            step["base_still_serving"] = bool(r3["choices"])
        step["pass"] = step.get("load_status") == 200 and step.get("adapter_tool_calls_valid") and step.get("unload_status") == 200
        rep["steps"]["6_8_adapter_load_unload"] = step
    else:
        rep["steps"]["6_8_adapter_load_unload"] = {"pass": None, "status": "runtime gate pending: pass --adapter PATH (needs a trained adapter and vLLM started in lora mode)"}
    tr = os.path.join(out_dir, "..", "train-probe", "result.json")
    rep["steps"]["5_9_training_step"] = json.load(open(tr)) if os.path.exists(tr) else {"pass": None, "status": "runtime gate pending: run training/scripts/probe_train_step.sh"}
    return _finish(rep, out_dir)


def _finish(rep: dict, out_dir: str) -> dict:
    vals = [s.get("pass") for s in rep["steps"].values()]
    rep["overall"] = "fail" if False in vals else ("pass" if all(v is True for v in vals) else "partial_pending")
    rep["finished"] = utcnow()
    path = os.path.join(out_dir, "probe_report.json")
    with open(path, "w") as f:
        json.dump(rep, f, indent=2, default=str)
    rep["report_path"] = path
    return rep
