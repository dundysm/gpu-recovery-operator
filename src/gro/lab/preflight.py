"""`gro lab preflight`: real host/cluster checks via kubectl. Writes a JSON report; nonzero exit on failure."""
from __future__ import annotations

import json
import os
import subprocess
import time

from ..util import utcnow


def _k(*a, timeout=30):
    p = subprocess.run(["kubectl", *a], capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout, p.stderr


def run(out: str) -> dict:
    rep = {"started": utcnow(), "checks": {}}
    rc, o, e = _k("get", "nodes", "-o", "json")
    rep["checks"]["cluster_reachable"] = rc == 0
    if rc != 0:
        rep["error"] = e
        return _done(rep, out)
    nodes = json.loads(o)["items"]
    rep["nodes"] = [{"name": n["metadata"]["name"], "allocatable_gpu": n["status"]["allocatable"].get("nvidia.com/gpu"),
                     "kubelet": n["status"]["nodeInfo"]["kubeletVersion"], "runtime": n["status"]["nodeInfo"]["containerRuntimeVersion"],
                     "gpu_product": n["metadata"]["labels"].get("nvidia.com/gpu.product"),
                     "lab_label": n["metadata"]["labels"].get("gro.lab/gpu")} for n in nodes]
    rep["checks"]["gpu_allocatable"] = any(int(n["allocatable_gpu"] or 0) > 0 for n in rep["nodes"])
    rep["checks"]["lab_node_labeled"] = any(n["lab_label"] == "true" for n in rep["nodes"])
    rc, o, _ = _k("get", "runtimeclass", "nvidia")
    rep["checks"]["runtimeclass_nvidia"] = rc == 0
    rc, o, _ = _k("-n", "gpu-operator", "get", "pods", "-o", "json")
    pods = json.loads(o)["items"] if rc == 0 else []
    rep["gpu_operator_pods"] = {p["metadata"]["name"]: p["status"].get("phase") for p in pods}
    rep["checks"]["dcgm_exporter_running"] = any("dcgm-exporter" in k and v == "Running" for k, v in rep["gpu_operator_pods"].items())
    rep["checks"]["device_plugin_running"] = any("device-plugin" in k and v == "Running" for k, v in rep["gpu_operator_pods"].items())
    # NetworkPolicy enforcement: deny-all policy on a scratch namespace must block a TCP connect
    rep["checks"]["networkpolicy_enforced"] = _netpol_check()
    return _done(rep, out)


def _netpol_check() -> bool | None:
    ns = "gro-preflight"
    _k("create", "ns", ns)
    _k("-n", ns, "run", "srv", "--image=busybox:1.36", "--labels=app=srv", "--", "sh", "-c", "nc -lk -p 8080 -e echo hi")
    _k("-n", ns, "expose", "pod", "srv", "--port=8080")
    _k("-n", ns, "wait", "--for=condition=Ready", "pod/srv", "--timeout=120s", timeout=130)
    probe = ["-n", ns, "run", "cli", "--rm", "-i", "--restart=Never", "--image=busybox:1.36", "--", "sh", "-c", "nc -w 3 srv 8080 && echo OPEN || echo CLOSED"]
    rc, before, _ = _k(*probe, timeout=90)
    pol = '{"apiVersion":"networking.k8s.io/v1","kind":"NetworkPolicy","metadata":{"name":"deny"},"spec":{"podSelector":{"matchLabels":{"app":"srv"}},"policyTypes":["Ingress"]}}'
    subprocess.run(["kubectl", "-n", ns, "apply", "-f", "-"], input=pol, text=True, capture_output=True)
    time.sleep(5)
    rc, after, _ = _k(*probe, timeout=90)
    _k("delete", "ns", ns, "--wait=false")
    if "OPEN" not in before:
        return None
    return "CLOSED" in after


def _done(rep, out):
    rep["pass"] = all(v is True for v in rep["checks"].values())
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        json.dump(rep, f, indent=2)
    rep["report_path"] = out
    return rep
