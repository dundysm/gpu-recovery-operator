"""`gro workload calibrate` and `gro verifier self-test` against the REAL lab (no fake fallback)."""
from __future__ import annotations

import json
import os
import random
import time

from ..util import utcnow


def _channel_and_refs(profile_name: str):
    from ..broker.kube_backend import KubeVerifierChannel, LAB_NAMES
    from ..config import load_profile
    from ..control.environment import _scope_factory
    p = load_profile(profile_name)
    ch = KubeVerifierChannel(p)
    scope = _scope_factory(p.cluster.registered_nodes, "gro-workloads", "gro-neighbor", LAB_NAMES)("calib")
    return p, ch, scope


def calibrate(profile_name: str, seconds: float, out: str) -> dict:
    p, ch, scope = _channel_and_refs(profile_name)
    rep = {"started": utcnow(), "profile": profile_name, "window_s": seconds, "workloads": {}}
    for key in ("workload_primary", "workload_neighbor"):
        r = scope.refs[key]
        ident = ch.workload_identity(r)
        a = ch.progress_sample(r); time.sleep(seconds); b = ch.progress_sample(r)
        rate = (b["work_counter"] - a["work_counter"]) / max(b["t"] - a["t"], 1e-6)
        rep["workloads"][key] = {"ref": f"{r.namespace}/{r.name}", "identity": ident, "work_rate_per_s": round(rate, 2),
                                 "uids_stable": a["pod_uids"] == b["pod_uids"]}
    rep["pass"] = all(w["work_rate_per_s"] > 0 and w["uids_stable"] for w in rep["workloads"].values())
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(rep, open(out, "w"), indent=1)
    rep["path"] = out
    return rep


def self_test(profile_name: str, out: str) -> dict:
    """Clean witness must verify; a replayed witness (old nonce) and a forged checksum must be rejected."""
    from ..verifier.live import Expectation, LiveVerifier
    from ..verifier import witness as W
    p, ch, scope = _channel_and_refs(profile_name)
    prim = scope.refs["workload_primary"]
    ident = ch.workload_identity(prim)
    rep = {"started": utcnow(), "identity": ident, "tests": {}}
    exp = Expectation(prim, "collective" if ident["world_size"] > 1 else "cuda", ident["world_size"], ident["batch_size"], 4, 0.0,
                      neighbor=scope.refs["workload_neighbor"])
    lv = LiveVerifier(ch, 3, 20)
    r = lv.check_compute(exp)
    rep["tests"]["clean_live_check"] = {"pass": all(v for k, v in r.checks.items() if k != "throughput_floor"), "checks": r.checks,
                                        "work_rate": r.work_rate, "notes": r.notes}
    n1, n2 = random.getrandbits(48), random.getrandbits(48)
    w1 = ch.witness(prim, n1)
    expect = W.expected_allreduce if ident["world_size"] > 1 else W.expected_matmul
    good = (expect(n1, ident["world_size"]) if ident["world_size"] > 1 else expect(n1))
    got = w1.get("allreduce") or w1.get("matmul") or {}
    rep["tests"]["fresh_nonce_exact"] = {"pass": got.get("checksum") == good["checksum"] and set(w1.get("pod_uids", [])) == set(ident["pod_uids"]),
                                         "nonce": n1, "checksum": got.get("checksum"), "expected": good["checksum"], "device": w1.get("device")}
    bad = (expect(n2, ident["world_size"]) if ident["world_size"] > 1 else expect(n2))
    rep["tests"]["replayed_witness_rejected"] = {"pass": got.get("checksum") != bad["checksum"]}
    orig = ch.witness
    ch.witness = lambda ref, n: {**orig(ref, n), "allreduce": {"checksum": 12345, "head": []}, "matmul": {"checksum": 12345, "samples": []}}
    r2 = LiveVerifier(ch, 1, 5).check_compute(exp)
    ch.witness = orig
    rep["tests"]["forged_checksum_rejected"] = {"pass": not r2.checks["numeric_correctness"]}
    rep["pass"] = all(t["pass"] for t in rep["tests"].values())
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(rep, open(out, "w"), indent=1, default=str)
    rep["path"] = out
    return rep
