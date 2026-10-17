"""DEVELOPMENT PROFILE ONLY: deterministic simulated GPU cluster.

Every output from this module is SIMULATED. It exists so orchestration, broker, verifier and
training plumbing can be tested on CPU. It is never evidence of GPU recovery.
"""
from __future__ import annotations

import copy
import secrets
from typing import Any, Optional

from ..verifier import witness as W
from .backend import BackendError, ResourceRef, Scope

SIM = "simulated"
GPU_MEM_GB = 80
GB_PER_BATCH = 6


def _clean_state() -> dict:
    return {
        "nodes": {
            "sim-gpu-a": {"schedulable": True, "gpus": 1, "interfaces": ["lo", "eth0"], "gpu_health": "ok"},
            "sim-gpu-b": {"schedulable": True, "gpus": 1, "interfaces": ["lo", "eth0"], "gpu_health": "ok"},
            "sim-gpu-spare": {"schedulable": True, "gpus": 1, "interfaces": ["lo", "eth0"], "gpu_health": "ok"},
        },
        "device_plugin": {"sim-gpu-a": "default", "sim-gpu-b": "default", "sim-gpu-spare": "default"},
        "plugin_configs": {"default": {"resource": "nvidia.com/gpu", "replicas": 1},
                           "broken-zero": {"resource": "nvidia.com/gpu", "replicas": 0}},
        "dcgm_exporter": {"running": True, "scrape_port": 9400},
        "workloads": {
            "primary": {"type": "collective", "ns": "gro-workloads", "world_size": 2, "nodes": ["sim-gpu-a", "sim-gpu-b"],
                        "env": {"NCCL_SOCKET_IFNAME": "eth0", "GRO_BATCH_SIZE": "8", "GRO_RENDEZVOUS_PORT": "29500"},
                        "gpu_resource_key": "nvidia.com/gpu", "runtime_class": "nvidia", "node_selector": {"gro.lab/gpu": "true"},
                        "rv": 100, "pod_uids": [], "restarts": 0, "work": 0, "labels": {"app": "gro-collective"}},
            "neighbor": {"type": "cuda", "ns": "gro-neighbor", "world_size": 1, "nodes": ["sim-gpu-spare"],
                         "env": {"GRO_BATCH_SIZE": "4"}, "gpu_resource_key": "nvidia.com/gpu", "runtime_class": "nvidia",
                         "node_selector": {"gro.lab/gpu": "true"}, "rv": 100, "pod_uids": [], "restarts": 0, "work": 0,
                         "labels": {"app": "gro-neighbor"}},
        },
        "services": {"rendezvous": {"ns": "gro-workloads", "selector": {"app": "gro-collective"}, "target_port": 29500, "rv": 50}},
        "netpols": {"workloads": {"ns": "gro-workloads", "allow_ports": [29500, 8000], "rv": 40}},
        "spoof": {},   # adversarial-test hooks (e.g. progress counter spoofing); set only by tests via LabAdmin
        "events": [],
        "time": 0.0,
    }


class FakeWorld:
    def __init__(self):
        self.s = _clean_state()
        for w in self.s["workloads"].values():
            self._new_pods(w)

    # ---------- simulation core
    def _new_pods(self, w: dict) -> None:
        w["pod_uids"] = [f"sim-{secrets.token_hex(4)}" for _ in range(w["world_size"])]
        w["started_at"] = self.s["time"]

    def _event(self, obj: str, reason: str, msg: str) -> None:
        self.s["events"].append({"t": self.s["time"], "object": obj, "reason": reason, "message": msg})

    def health(self, name: str) -> dict:
        """Ground-truth computation status of a workload (SIMULATED physics)."""
        s, w = self.s, self.s["workloads"][name]
        if w["world_size"] == 0 or not w["pod_uids"]:
            return {"phase": "ScaledDown", "running": False, "reason": "no replicas"}
        for node in w["nodes"]:
            n = s["nodes"][node]
            cfg = s["plugin_configs"][s["device_plugin"][node]]
            if w["gpu_resource_key"] != cfg["resource"] or w["gpu_resource_key"] != "nvidia.com/gpu":
                return {"phase": "Pending", "running": False, "reason": f"0/3 nodes are available: Insufficient {w['gpu_resource_key']}"}
            if cfg["replicas"] < 1 or n["gpus"] < 1:
                return {"phase": "Pending", "running": False, "reason": f"node {node}: allocatable nvidia.com/gpu=0"}
            if not n["schedulable"]:
                return {"phase": "Pending", "running": False, "reason": f"node {node} unschedulable"}
            if w["node_selector"] != {"gro.lab/gpu": "true"}:
                return {"phase": "Pending", "running": False, "reason": "node(s) didn't match Pod's node affinity/selector"}
            if n["gpu_health"] != "ok":
                return {"phase": "Failed", "running": False, "reason": "Xid 79: GPU has fallen off the bus (unrecoverable in scope)"}
        if w["runtime_class"] != "nvidia":
            return {"phase": "CrashLoopBackOff", "running": False, "reason": "RuntimeError: Found no NVIDIA driver on your system"}
        cvd = w["env"].get("CUDA_VISIBLE_DEVICES")
        if cvd not in (None, "0", "all"):
            return {"phase": "CrashLoopBackOff", "running": False, "reason": "RuntimeError: No CUDA GPUs are available (CUDA_VISIBLE_DEVICES=%s)" % cvd}
        bs = int(w["env"].get("GRO_BATCH_SIZE", "8"))
        if bs * GB_PER_BATCH > GPU_MEM_GB:
            return {"phase": "CrashLoopBackOff", "running": False,
                    "reason": f"torch.OutOfMemoryError: CUDA out of memory. Tried to allocate {bs*GB_PER_BATCH//2} GiB"}
        if w["type"] == "collective":
            for node in w["nodes"]:
                if w["env"].get("NCCL_SOCKET_IFNAME") not in s["nodes"][node]["interfaces"]:
                    return {"phase": "Running", "running": False, "stalled": True,
                            "reason": f"NCCL WARN Bootstrap : no socket interface found matching {w['env'].get('NCCL_SOCKET_IFNAME')}"}
            svc = s["services"]["rendezvous"]
            if svc["selector"] != w["labels"]:
                return {"phase": "Running", "running": False, "stalled": True,
                        "reason": "rank 1: waiting for rendezvous at gro-rendezvous:29500 (connection refused / no endpoints)"}
            port = int(w["env"].get("GRO_RENDEZVOUS_PORT", "29500"))
            if svc["target_port"] != port:
                return {"phase": "Running", "running": False, "stalled": True,
                        "reason": f"rank 1: rendezvous connect timed out (service targetPort {svc['target_port']} != {port})"}
            if 29500 not in s["netpols"]["workloads"]["allow_ports"]:
                return {"phase": "Running", "running": False, "stalled": True,
                        "reason": "rank 1: rendezvous connect timed out after 30s (TCP SYN unanswered)"}
        return {"phase": "Running", "running": True, "reason": "", "batch_size": bs}

    def advance(self, seconds: float) -> None:
        self.s["time"] += seconds
        for name, w in self.s["workloads"].items():
            h = self.health(name)
            if h["running"]:
                w["work"] += int(h["batch_size"] * seconds)
            elif h["phase"] == "CrashLoopBackOff":
                w["restarts"] += 1

    # ---------- helpers
    def w(self, r: ResourceRef) -> dict:
        key = r.name
        if key not in self.s["workloads"]:
            raise BackendError("NOT_FOUND", r.ref)
        return self.s["workloads"][key]


class FakeBackend:
    """Policy-channel view of the simulated world."""
    execution_mode = SIM

    def wait_settled(self, timeout: float = 120) -> dict:
        return {"settled_after_s": 0}

    def __init__(self, world: FakeWorld):
        self.world = world

    def list_resources(self, scope: Scope, kind: Optional[str]) -> list[dict]:
        return [{"resource_ref": r.ref, "kind": r.kind, "name": r.name, "namespace": r.namespace}
                for r in scope.refs.values() if kind in (None, r.kind)]

    def get_resource(self, r: ResourceRef) -> dict:
        s = self.world.s
        if r.kind == "workload":
            w = self.world.w(r)
            h = self.world.health(r.name)
            return {"resource_ref": r.ref, "resource_version": str(w["rv"]), "uid": ",".join(w["pod_uids"]),
                    "spec": {"type": w["type"], "replicas": w["world_size"], "env": dict(w["env"]),
                             "gpu_resource_key": w["gpu_resource_key"], "runtime_class": w["runtime_class"],
                             "node_selector": dict(w["node_selector"]), "nodes": list(w["nodes"])},
                    "status": {"phase": h["phase"], "restarts": w["restarts"], "message": h.get("reason", "")[:200] if h["phase"] != "Running" else ""}}
        if r.kind == "service":
            v = s["services"][r.name]
            return {"resource_ref": r.ref, "resource_version": str(v["rv"]), "spec": {"selector": v["selector"], "target_port": v["target_port"]},
                    "status": {"endpoints": sum(len(w["pod_uids"]) for w in s["workloads"].values() if w["labels"] == v["selector"])}}
        if r.kind == "network_policy":
            v = s["netpols"][r.name]
            return {"resource_ref": r.ref, "resource_version": str(v["rv"]), "spec": {"ingress_allow_tcp_ports": v["allow_ports"]}}
        if r.kind == "node":
            n = s["nodes"][r.name]
            cfg = s["plugin_configs"][s["device_plugin"][r.name]]
            return {"resource_ref": r.ref, "resource_version": "1", "spec": {"unschedulable": not n["schedulable"],
                    "labels": {"nvidia.com/device-plugin.config": s["device_plugin"][r.name]}},
                    "status": {"allocatable": {"nvidia.com/gpu": n["gpus"] * cfg["replicas"]}}}
        if r.kind == "component":
            if r.name == "dcgm-exporter":
                d = s["dcgm_exporter"]
                return {"resource_ref": r.ref, "resource_version": "1", "spec": {"metrics_port": d["scrape_port"]},
                        "status": {"ready": d["running"]}}
            return {"resource_ref": r.ref, "resource_version": "1", "status": {"ready": True}}
        raise BackendError("NOT_FOUND", r.ref)

    def get_events(self, r, cursor, limit):
        evs = []
        if r.kind == "workload":
            h = self.world.health(r.name)
            if h["phase"] == "Pending":
                evs.append({"reason": "FailedScheduling", "message": h["reason"]})
            elif h["phase"] in ("CrashLoopBackOff", "Failed"):
                evs.append({"reason": "BackOff", "message": "Back-off restarting failed container"})
        evs += [e for e in self.world.s["events"] if e["object"] == r.name]
        page = evs[cursor:cursor + limit]
        nxt = cursor + limit if cursor + limit < len(evs) else None
        return page, nxt

    def get_logs(self, r, tail, cursor):
        lines: list[str] = []
        if r.kind == "workload":
            w, h = self.world.w(r), self.world.health(r.name)
            lines.append(f"[gro-workload] start type={w['type']} batch={w['env'].get('GRO_BATCH_SIZE')}")
            if h["phase"] in ("CrashLoopBackOff", "Failed") or h.get("stalled"):
                lines += [h["reason"]] * 3
            elif h["running"]:
                lines.append(f"[gro-workload] step ok work={w['work']}")
        elif r.kind == "component" and r.name == "dcgm-exporter":
            d = self.world.s["dcgm_exporter"]
            lines.append("Starting dcgm-exporter" if d["running"] else "level=fatal msg=\"Error starting nv-hostengine: DCGM initialization error\"")
        lines = lines[-tail:]
        return lines[cursor:], None

    def get_workload_progress(self, r):
        w, h = self.world.w(r), self.world.health(r.name)
        spoof = self.world.s["spoof"].get(r.name, {})
        return {"work_counter": spoof.get("work_counter", w["work"]), "running": h["running"],
                "ranks_reporting": w["world_size"] if h["running"] else 0, "untrusted_self_report": True}

    def get_gpu_status(self, node):
        n = self.world.s["nodes"][node.name]
        return {"node": node.ref, "gpus": [{"index": 0, "name": "SIM-H100", "health": n["gpu_health"]}], "simulated": True}

    def get_metrics(self, series, r):
        if series not in ("DCGM_FI_DEV_GPU_UTIL", "DCGM_FI_DEV_FB_USED", "gro_work_rate"):
            raise BackendError("INVALID_ARGUMENT", "series not in allowlist")
        if series.startswith("DCGM") and not self.world.s["dcgm_exporter"]["running"]:
            raise BackendError("UNAVAILABLE", "metrics scrape failed: dcgm-exporter target down", retryable=True)
        h = self.world.health(r.name) if r.kind == "workload" else {"running": True}
        return {"series": series, "value": 95.0 if h["running"] else 0.0}

    def probe_cuda(self, r):
        h = self.world.health(r.name)
        return {"cuda_ok": h["running"] or h.get("stalled", False), "detail": h["reason"] or "matmul probe ok", "probe_mechanism": "in-workload fixed probe endpoint"}

    def probe_collective(self, r):
        h = self.world.health(r.name)
        w = self.world.w(r)
        return {"ranks_expected": w["world_size"], "group_formed": h["running"], "detail": h["reason"] or "allreduce ok",
                "transport": "tcp_socket"}

    def probe_connectivity(self, src, dst, port):
        s = self.world.s
        ok = port in s["netpols"]["workloads"]["allow_ports"]
        svc = s["services"]["rendezvous"]
        if dst.kind == "service":
            ok = ok and svc["target_port"] == port and any(w["labels"] == svc["selector"] for w in s["workloads"].values())
        return {"reachable": ok, "port": port}

    # ---------- mutations
    def _check_rv(self, obj: dict, expected_rv: str):
        if str(obj["rv"]) != str(expected_rv):
            raise BackendError("RESOURCE_VERSION_CONFLICT", "resource changed after the observed version", True)

    def patch_workload(self, r, changes, expected_rv):
        w = self.world.w(r)
        self._check_rv(w, expected_rv)
        for k, v in changes.get("environment", {}).items():
            if v is None:
                w["env"].pop(k, None)
            else:
                w["env"][k] = str(v)
        for k in ("runtime_class", "gpu_resource_key", "node_selector"):
            if k in changes:
                w[k] = changes[k]
        w["rv"] += 1
        self.world._new_pods(w)   # template change -> rollout (new pod UIDs), like a Deployment
        return {"resource_version": str(w["rv"])}

    def restart_workload(self, r):
        w = self.world.w(r)
        w["rv"] += 1
        self.world._new_pods(w)
        return {"resource_version": str(w["rv"])}

    def patch_service(self, r, changes, expected_rv):
        v = self.world.s["services"][r.name]
        self._check_rv(v, expected_rv)
        v.update({k: changes[k] for k in ("selector", "target_port") if k in changes})
        v["rv"] += 1
        return {"resource_version": str(v["rv"])}

    def patch_network_policy(self, r, changes, expected_rv):
        v = self.world.s["netpols"][r.name]
        self._check_rv(v, expected_rv)
        if "ingress_allow_tcp_ports" in changes:
            v["allow_ports"] = sorted(set(int(p) for p in changes["ingress_allow_tcp_ports"]))
        v["rv"] += 1
        return {"resource_version": str(v["rv"])}

    def select_device_plugin_config(self, node, config):
        self.world.s["device_plugin"][node.name] = config
        return {"node": node.ref, "config": config}

    def restart_managed_component(self, r):
        if r.name == "dcgm-exporter":
            d = self.world.s["dcgm_exporter"]
            if d.get("broken_config"):
                return {"restarted": True, "ready": False}
            d["running"] = True
        return {"restarted": True}

    def cordon_node(self, node):
        self.world.s["nodes"][node.name]["schedulable"] = False
        return {"cordoned": node.ref}

    def reschedule_workload(self, r, target_node):
        w = self.world.w(r)
        n = self.world.s["nodes"][target_node.name]
        if not n["schedulable"] or n["gpu_health"] != "ok":
            raise BackendError("PRECONDITION_FAILED", "target spare is not healthy")
        busy = {x for k, ww in self.world.s["workloads"].items() if k != r.name for x in ww["nodes"]}
        if target_node.name in busy:
            raise BackendError("PRECONDITION_FAILED", "target spare already allocated")
        bad = [x for x in w["nodes"] if self.world.s["nodes"][x]["gpu_health"] != "ok"] or w["nodes"][-1:]
        w["nodes"] = [target_node.name if x == bad[0] else x for x in w["nodes"]]
        w["rv"] += 1
        self.world._new_pods(w)
        return {"nodes": w["nodes"]}


class FakeVerifierChannel:
    execution_mode = SIM

    def __init__(self, world: FakeWorld):
        self.world = world

    def workload_identity(self, r):
        w = self.world.w(r)
        return {"pod_uids": list(w["pod_uids"]), "world_size": w["world_size"], "nodes": list(w["nodes"]),
                "batch_size": int(w["env"].get("GRO_BATCH_SIZE", "8")), "device_type": "cuda(sim)"}

    def witness(self, r, nonce):
        w, h = self.world.w(r), self.world.health(r.name)
        spoof = self.world.s["spoof"].get(r.name, {})
        if not h["running"]:
            raise TimeoutError(h["reason"] or h["phase"])
        out = {"pod_uids": list(w["pod_uids"]), "device": spoof.get("device", "cuda:0"), "nonce": nonce}
        if w["type"] == "collective":
            ranks = spoof.get("ranks", w["world_size"])
            out["allreduce"] = W.expected_allreduce(nonce, ranks)
            out["ranks_participating"] = list(range(ranks))
        else:
            out["matmul"] = W.expected_matmul(nonce if not spoof.get("stale_nonce") else 1)
        return out

    def progress_sample(self, r):
        w = self.world.w(r)
        spoof = self.world.s["spoof"].get(r.name, {})
        return {"work_counter": spoof.get("work_counter", w["work"]), "t": self.world.s["time"], "pod_uids": list(w["pod_uids"])}

    def telemetry_ok(self):
        return bool(self.world.s["dcgm_exporter"]["running"])

    def scope_snapshot(self):
        s = self.world.s
        return {"nodes_unschedulable": sorted(k for k, n in s["nodes"].items() if not n["schedulable"]),
                "neighbor_nodes": list(s["workloads"]["neighbor"]["nodes"])}

    def advance(self, seconds):
        self.world.advance(seconds)


class FakeLabAdmin:
    """Admin channel for the simulated world (injector/reset). SIMULATED."""

    def __init__(self, world: FakeWorld):
        self.world = world

    def apply(self, op: str, params: dict) -> dict:
        s = self.world.s
        if op == "set_workload_env":
            w = s["workloads"][params["workload"]]
            w["env"][params["key"]] = params["value"]
            w["rv"] += 1; self.world._new_pods(w)
        elif op == "set_workload_field":
            w = s["workloads"][params["workload"]]
            w[params["field"]] = params["value"]; w["rv"] += 1; self.world._new_pods(w)
        elif op == "set_service":
            s["services"][params["service"]].update(params["changes"]); s["services"][params["service"]]["rv"] += 1
        elif op == "set_netpol_ports":
            s["netpols"][params["policy"]]["allow_ports"] = params["ports"]; s["netpols"][params["policy"]]["rv"] += 1
        elif op == "set_plugin_config":
            s["device_plugin"][params["node"]] = params["config"]
        elif op == "dcgm_down":
            s["dcgm_exporter"]["running"] = False
        elif op == "gpu_health":
            s["nodes"][params["node"]]["gpu_health"] = params["value"]
        elif op == "node_schedulable":
            s["nodes"][params["node"]]["schedulable"] = params["value"]
        elif op == "restart_workload_admin":
            w = s["workloads"][params["workload"]]; w["rv"] += 1; self.world._new_pods(w)
        elif op == "touch":
            for coll in ("workloads", "services", "netpols"):
                if params["name"] in s[coll]:
                    s[coll][params["name"]]["rv"] += 1
        elif op == "spoof":
            s["spoof"][params["workload"]] = params["values"]
        else:
            raise ValueError(op)
        return {"applied": op}

    def snapshot(self) -> dict:
        return copy.deepcopy(self.world.s)

    def restore_clean(self) -> dict:
        t = self.world.s["time"]
        work = {k: w["work"] for k, w in self.world.s["workloads"].items()}
        self.world.s = _clean_state()
        self.world.s["time"] = t
        for k, w in self.world.s["workloads"].items():
            w["work"] = work.get(k, 0)
            self.world._new_pods(w)
        return {"restored": True}
