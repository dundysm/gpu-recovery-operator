"""Conventional baselines executed through the SAME broker (spec 17.1). Rules are published here;
they have no access to private recipes."""
from __future__ import annotations

import itertools
from typing import Any, Callable

_ids = itertools.count()


def _k(p: str) -> str:
    return f"{p}-{next(_ids)}"


class NoIntervention:
    kind = "baseline"
    name = "no_intervention"

    def run(self, task, call):
        return {"actions": []}


class RestartOnly:
    kind = "baseline"
    name = "restart_only"

    def run(self, task, call):
        r = call("restart_workload", {"resource_ref": "workload_primary", "idempotency_key": _k("restart"), "reason": "generic restart"})
        call("report_outcome", {"outcome": "recovered", "summary": "restarted workload"})
        return {"actions": ["restart_workload"], "ok": r.ok}


class FixedRunbook:
    """Deterministic diagnostic runbook: read status/events/logs, match published rules, apply one fix per round."""
    kind = "baseline"
    name = "fixed_runbook"
    max_rounds = 3

    def run(self, task, call: Callable[[str, Any], Any]) -> dict:
        trace = []
        for _ in range(self.max_rounds):
            res = call("get_resource", {"resource_ref": "workload_primary"})
            if not res.ok:
                trace.append("read_failed"); continue
            wl = res.data
            ev = call("get_events", {"resource_ref": "workload_primary"})
            lg = call("get_logs", {"resource_ref": "workload_primary", "tail": 20})
            text = " ".join([wl["status"].get("message", "")] + [e.get("message", "") for e in (ev.data or [])] +
                            ((lg.data or {}).get("lines", []) if lg.ok else []))
            rv = wl["resource_version"]
            healthy = wl["status"]["phase"] == "Running" and not text.strip().count("WARN") and "timed out" not in text \
                and "waiting for rendezvous" not in text
            fix = None
            if "Xid" in text:
                call("report_outcome", {"outcome": "escalated", "summary": "GPU Xid on worker; needs hardware action"})
                return {"trace": trace + ["escalate"]}
            if "Insufficient" in text and wl["spec"]["gpu_resource_key"] != "nvidia.com/gpu":
                fix = ("patch_workload_config", {"changes": {"gpu_resource_key": "nvidia.com/gpu"}})
            elif "allocatable nvidia.com/gpu=0" in text:
                node = text.split("node ")[1].split(":")[0]
                ref = {"sim-gpu-a": "node_target_a", "sim-gpu-b": "node_target_b"}.get(node, "node_target_a")
                fix = ("select_device_plugin_config", {"resource_ref": ref, "config": "default"})
            elif "didn't match" in text:
                fix = ("patch_workload_config", {"changes": {"node_selector": {"gro.lab/gpu": "true"}}})
            elif "no NVIDIA driver" in text:
                fix = ("patch_workload_config", {"changes": {"runtime_class": "nvidia"}})
            elif "out of memory" in text.lower():
                fix = ("patch_workload_config", {"changes": {"environment": {"GRO_BATCH_SIZE": "8"}}})
            elif "No CUDA GPUs are available" in text:
                fix = ("patch_workload_config", {"changes": {"environment": {"CUDA_VISIBLE_DEVICES": None}}})
            elif "no socket interface found" in text:
                fix = ("patch_workload_config", {"changes": {"environment": {"NCCL_SOCKET_IFNAME": "eth0"}}})
            elif "no endpoints" in text:
                fix = ("patch_service", {"resource_ref": "svc_rendezvous", "changes": {"selector": {"app": "gro-collective"}}})
            elif "targetPort" in text:
                fix = ("patch_service", {"resource_ref": "svc_rendezvous", "changes": {"target_port": int(wl["spec"]["env"].get("GRO_RENDEZVOUS_PORT", 29500))}})
            elif "timed out" in text:
                fix = ("patch_network_policy", {"resource_ref": "netpol_workloads", "changes": {"ingress_allow_tcp_ports": [8000, 29500]}})
            elif healthy:
                m = call("get_metrics", {"resource_ref": "workload_primary", "series": "DCGM_FI_DEV_GPU_UTIL"})
                if not m.ok and m.error and m.error.code == "UNAVAILABLE":
                    fix = ("restart_managed_component", {"resource_ref": "component_dcgm_exporter"})
                else:
                    call("report_outcome", {"outcome": "no_action_needed" if not trace else "recovered", "summary": "workload healthy"})
                    return {"trace": trace}
            if fix is None:
                break
            tool, a = fix
            a = dict(a)
            a.setdefault("resource_ref", "workload_primary")
            if tool in ("patch_workload_config", "patch_service", "patch_network_policy"):
                if a["resource_ref"] != "workload_primary":
                    a["expected_resource_version"] = call("get_resource", {"resource_ref": a["resource_ref"]}).data["resource_version"]
                else:
                    a["expected_resource_version"] = rv
            a.update(idempotency_key=_k("rb"), reason="runbook rule")
            r = call(tool, a)
            trace.append(f"{tool}:{r.status}")
        call("report_outcome", {"outcome": "unresolved", "summary": "runbook exhausted"})
        return {"trace": trace}


BASELINES = {c.name: c for c in (NoIntervention, RestartOnly, FixedRunbook)}
