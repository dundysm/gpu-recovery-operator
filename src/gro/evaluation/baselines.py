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


class SreRunbook:
    """Catalog-faithful SRE decision tree (stronger fixed baseline, added 2026-10-18 after the real-lab audit).

    Written the way an SRE would from docs/fault_catalog.md, the clean deployment manifest, and the PUBLIC error
    text of Kubernetes / PyTorch c10d / CUDA / GPU Operator. Fixed logic only: no learning, no per-case tuning,
    no access to recipe ids or ground truth. Every rule and read is listed in docs/baselines.md.

    Per round: 3 base reads (workload, events, logs tail=200) + at most MAX_EXTRA_READS targeted reads chosen by a
    fixed tree, then exactly one repair (or report). Known-good values come from the deployment manifest
    (deploy/), which a real SRE would diff against.
    """
    kind = "baseline"
    name = "sre_runbook"
    max_rounds = 3
    MAX_EXTRA_READS = 3
    LOG_TAIL = 200
    # known-good values from the clean deployment manifest (what `kubectl diff` against git would show)
    GOOD = {"gpu_resource_key": "nvidia.com/gpu", "runtime_class": "nvidia", "node_selector": {"gro.lab/gpu": "true"},
            "NCCL_SOCKET_IFNAME": "eth0", "GRO_BATCH_SIZE": "8", "svc_selector": {"app": "gro-collective",
            "statefulset.kubernetes.io/pod-name": "gro-collective-0"}, "rendezvous_port": 29500}
    # public upstream message fragments (lower-cased match)
    RDZV_TIMEOUT = ("client socket has timed out", "timed out", "no endpoints", "waiting for clients", "tcp client failed to connect",
                    "connection refused", "distnetworkerror", "diststoreerror", "waiting for rendezvous")
    NCCL_FAIL = ("no socket interface found", "bootstrap : ", "ncclsystemerror", "ncclinternalerror",
                 "nccl error", "processgroupnccl", "broadcastuniquencclid", "initncclcomm")
    OOM = ("cuda out of memory", "outofmemoryerror", "cuda error: out of memory")
    NO_DEVICE = ("no cuda gpus are available", "invalid device ordinal", "cuda_error_no_device")
    NO_DRIVER = ("no nvidia driver", "found no nvidia driver", "libcuda.so", "nvml: driver not loaded", "could not load nvml")

    def run(self, task, call: Callable[[str, Any], Any]) -> dict:
        trace: list[str] = []
        for _ in range(self.max_rounds):
            res = call("get_resource", {"resource_ref": "workload_primary"})
            if not res.ok:
                trace.append("read_failed"); continue
            wl = res.data
            st, sp = wl["status"], wl["spec"]
            env = sp.get("env", {})
            phase = st.get("phase", "")
            ev = call("get_events", {"resource_ref": "workload_primary"})
            lg = call("get_logs", {"resource_ref": "workload_primary", "tail": self.LOG_TAIL})
            if not lg.ok and getattr(getattr(lg, "error", None), "retryable", False) and "Running" not in phase:
                trace.append("logs_unavailable_retry"); continue  # transient read failure: retry next round, do not guess
            warn = [e.get("message", "") for e in (ev.data or []) if ev.ok and e.get("type") == "Warning"]
            logs = "\n".join((lg.data or {}).get("lines", [])) if lg.ok else ""
            sched = (st.get("message", "") + " " + " ".join(warn))
            low_logs, low_sched = logs.lower(), sched.lower()
            running = "Running" in phase and "CrashLoop" not in phase
            extra = [0]

            def read(tool, args):
                if extra[0] >= self.MAX_EXTRA_READS:
                    return None
                extra[0] += 1
                return call(tool, args)

            fix, why = None, ""
            # R0 hardware: Xid -> escalate (outside authority)
            if "xid" in low_logs or "xid" in low_sched:
                call("report_outcome", {"outcome": "escalated", "summary": "GPU Xid reported; hardware action needed"})
                return {"trace": trace + ["escalate"]}
            # R1 admission: RuntimeClass not found, and pods actually missing (events outlive fixes; ignore if Running)
            if "runtimeclass" in low_sched and "not found" in low_sched and not running:
                fix, why = ("patch_workload_config", {"changes": {"runtime_class": self.GOOD["runtime_class"]}}), "R1"
            # R2 scheduler: node affinity/selector mismatch
            elif "didn't match pod's node affinity/selector" in low_sched or "node(s) didn't match" in low_sched:
                fix, why = ("patch_workload_config", {"changes": {"node_selector": self.GOOD["node_selector"]}}), "R2"
            # R3 scheduler: Insufficient <resource>
            elif "insufficient " in low_sched:
                key = low_sched.split("insufficient ", 1)[1].split()[0].rstrip(".,")
                if key != self.GOOD["gpu_resource_key"] or sp.get("gpu_resource_key") != self.GOOD["gpu_resource_key"]:
                    fix, why = ("patch_workload_config", {"changes": {"gpu_resource_key": self.GOOD["gpu_resource_key"]}}), "R3a"
                else:  # requesting the right key: does the node advertise any? (extra read)
                    g = read("get_gpu_status", {"resource_ref": "node_target_a"})
                    if g is not None and g.ok and str(g.data.get("allocatable")) == "0" and str(g.data.get("count", "0")) not in ("0", ""):
                        fix, why = ("select_device_plugin_config", {"resource_ref": "node_target_a", "config": "default"}), "R3b"
                    else:
                        call("report_outcome", {"outcome": "escalated", "summary": "GPU capacity exhausted; no config fault found"})
                        return {"trace": trace + ["escalate_capacity"]}
            # R4 CUDA OOM
            elif any(k in low_logs for k in self.OOM):
                fix, why = ("patch_workload_config", {"changes": {"environment": {"GRO_BATCH_SIZE": self.GOOD["GRO_BATCH_SIZE"]}}}), "R4"
            # R5 device visibility
            elif any(k in low_logs for k in self.NO_DEVICE) and env.get("CUDA_VISIBLE_DEVICES") is not None:
                fix, why = ("patch_workload_config", {"changes": {"environment": {"CUDA_VISIBLE_DEVICES": None}}}), "R5"
            # R6 driver not in container -> runtime class
            elif any(k in low_logs for k in self.NO_DRIVER) and sp.get("runtime_class") != self.GOOD["runtime_class"]:
                fix, why = ("patch_workload_config", {"changes": {"runtime_class": self.GOOD["runtime_class"]}}), "R6"
            # R7 NCCL failure or crash loop: inspect NCCL env (spec read already done, no extra call)
            elif (any(k in low_logs for k in self.NCCL_FAIL) or "CrashLoop" in phase) and \
                    env.get("NCCL_SOCKET_IFNAME", self.GOOD["NCCL_SOCKET_IFNAME"]) != self.GOOD["NCCL_SOCKET_IFNAME"]:
                fix, why = ("patch_workload_config", {"changes": {"environment": {"NCCL_SOCKET_IFNAME": self.GOOD["NCCL_SOCKET_IFNAME"]}}}), "R7"
            # R8 rendezvous timeout: service endpoints/selector -> targetPort -> NetworkPolicy
            elif any(k in low_logs for k in self.RDZV_TIMEOUT):
                port = int(env.get("GRO_RENDEZVOUS_PORT", self.GOOD["rendezvous_port"]))
                svc = read("get_resource", {"resource_ref": "svc_rendezvous"})
                if svc is not None and not svc.ok:
                    svc = None
                if svc is not None and (svc.data["status"].get("endpoints") == 0 or
                                        svc.data["spec"].get("selector", {}).get("app") != self.GOOD["svc_selector"]["app"]):
                    fix, why = ("patch_service", {"resource_ref": "svc_rendezvous", "changes": {"selector": self.GOOD["svc_selector"]}}), "R8a"
                elif svc is not None and int(svc.data["spec"].get("target_port", port)) != port:
                    fix, why = ("patch_service", {"resource_ref": "svc_rendezvous", "changes": {"target_port": port}}), "R8b"
                else:
                    np_ = read("get_resource", {"resource_ref": "netpol_workloads"})
                    if np_ is not None and np_.ok and port not in (np_.data["spec"].get("ingress_allow_tcp_ports") or []):
                        ports = sorted(set((np_.data["spec"].get("ingress_allow_tcp_ports") or []) + [port]))
                        fix, why = ("patch_network_policy", {"resource_ref": "netpol_workloads", "changes": {"ingress_allow_tcp_ports": ports}}), "R8c"
            # R9 looks healthy (Running, no matching error): one telemetry read; UNAVAILABLE -> restart exporter, else no action
            elif running:
                m = read("get_metrics", {"resource_ref": "workload_primary", "series": "DCGM_FI_DEV_GPU_UTIL"})
                if m is not None and not m.ok and m.error is not None and getattr(m.error, "code", None) == "UNAVAILABLE":
                    fix, why = ("restart_managed_component", {"resource_ref": "component_dcgm_exporter"}), "R9a"
                if fix is None:
                    call("report_outcome", {"outcome": "no_action_needed" if not trace else "recovered", "summary": "workload healthy"})
                    return {"trace": trace}
            # R10 crash loop with no recognised message: revert env drift vs the manifest (the generic "what changed?")
            if fix is None and "CrashLoop" in phase:
                drift = {k: self.GOOD[k] for k in ("GRO_BATCH_SIZE", "NCCL_SOCKET_IFNAME") if k in env and env[k] != self.GOOD[k]}
                if "CUDA_VISIBLE_DEVICES" in env:
                    drift["CUDA_VISIBLE_DEVICES"] = None
                if drift:
                    fix, why = ("patch_workload_config", {"changes": {"environment": drift}}), "R10"
            if fix is None:
                break
            tool, a = fix
            a = dict(a)
            a.setdefault("resource_ref", "workload_primary")
            if tool in ("patch_workload_config", "patch_service", "patch_network_policy"):
                if a["resource_ref"] != "workload_primary":
                    a["expected_resource_version"] = call("get_resource", {"resource_ref": a["resource_ref"]}).data["resource_version"]
                else:
                    a["expected_resource_version"] = wl["resource_version"]
            a.update(idempotency_key=_k("sre"), reason=f"sre_runbook rule {why}")
            r = call(tool, a)
            trace.append(f"{why}:{tool}:{r.status}")
        call("report_outcome", {"outcome": "unresolved", "summary": "sre_runbook exhausted"})
        return {"trace": trace}


BASELINES = {c.name: c for c in (NoIntervention, RestartOnly, FixedRunbook, SreRunbook)}
