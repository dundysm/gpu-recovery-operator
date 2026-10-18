"""Lab (physical_gpu) backend over kubectl. Three classes = three identities:
KubeBackend (policy broker; GRO_KUBECONFIG -> gro-broker SA), KubeVerifierChannel (GRO_VERIFIER_KUBECONFIG
-> gro-verifier SA, read + pods/proxy only), KubeAdmin (GRO_ADMIN_KUBECONFIG -> lab admin).

RUNTIME GATE PENDING: written against Kubernetes/k3s APIs, not yet exercised on the Brev lab.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from typing import Any, Optional

from ..config import Profile
from .backend import BackendError, ResourceRef, Scope

LAB_NAMES = {"primary": "gro-collective", "neighbor": "gro-neighbor", "service": "gro-rendezvous", "netpol": "gro-workloads-ingress"}
PRIMARY_KIND = os.environ.get("GRO_PRIMARY_KIND", "statefulset")   # statefulset (collective) | deployment (cuda-only profile)
DCGM_LABEL = "nvidia.com/gpu.deploy.dcgm-exporter"


def _kubectl(kubeconfig_env: str, args: list[str], timeout: float = 30, input_: Optional[str] = None) -> str:
    env = dict(os.environ)
    kc = os.environ.get(kubeconfig_env)
    if kc:
        env["KUBECONFIG"] = kc
    try:
        p = subprocess.run(["kubectl", *args], capture_output=True, text=True, timeout=timeout, env=env, input=input_)
    except subprocess.TimeoutExpired:
        raise BackendError("DEADLINE_EXCEEDED", f"kubectl {' '.join(args[:3])} timed out", True)
    if p.returncode != 0:
        err = p.stderr.strip()
        if "NotFound" in err:
            raise BackendError("NOT_FOUND", err[:300])
        if "the object has been modified" in err or "Conflict" in err:
            raise BackendError("RESOURCE_VERSION_CONFLICT", err[:300], True)
        if "Forbidden" in err:
            raise BackendError("FORBIDDEN", err[:300])
        raise BackendError("UNAVAILABLE", err[:300], True)
    return p.stdout


class _Kube:
    kc_env = "GRO_KUBECONFIG"

    def __init__(self, profile: Profile):
        self.profile = profile

    def k(self, *args: str, timeout: float = 30, input_: Optional[str] = None) -> str:
        return _kubectl(self.kc_env, list(args), timeout, input_)

    def kj(self, *args: str) -> Any:
        return json.loads(self.k(*args, "-o", "json"))

    def wl_kind(self, r: ResourceRef) -> str:
        return PRIMARY_KIND if r.name == LAB_NAMES["primary"] else "deployment"

    def pods(self, r: ResourceRef) -> list[dict]:
        sel = "app=" + r.name
        # terminating pods keep running for their grace period; never show them as the live workload
        return [p for p in self.kj("-n", r.namespace, "get", "pods", "-l", sel)["items"] if not p["metadata"].get("deletionTimestamp")]

    def proxy_get(self, ns: str, pod: str, path: str, timeout: float = 35) -> dict:
        out = self.k("get", "--raw", f"/api/v1/namespaces/{ns}/pods/{pod}:8000/proxy{path}", timeout=timeout)
        return json.loads(out)


class KubeBackend(_Kube):
    execution_mode = "physical_gpu"

    def list_resources(self, scope: Scope, kind: Optional[str]) -> list[dict]:
        return [{"resource_ref": r.ref, "kind": r.kind, "name": r.name, "namespace": r.namespace}
                for r in scope.refs.values() if kind in (None, r.kind)]

    def get_resource(self, r: ResourceRef) -> dict:
        if r.kind == "workload":
            o = self.kj("-n", r.namespace, "get", self.wl_kind(r), r.name)
            spec = o["spec"]["template"]["spec"]
            c = spec["containers"][0]
            pods = self.pods(r)
            phases = sorted({p["status"].get("phase", "?") for p in pods}) or ["NoPods"]
            msgs = []
            for p in pods:
                for cs in p["status"].get("containerStatuses", []):
                    w = cs.get("state", {}).get("waiting")
                    if w:
                        phases.append(w.get("reason", "Waiting")); msgs.append(w.get("message", ""))
                for cond in p["status"].get("conditions", []):
                    if cond.get("status") == "False" and cond.get("message"):
                        msgs.append(cond["message"])
            lim = c.get("resources", {}).get("limits", {})
            return {"resource_ref": r.ref, "resource_version": o["metadata"]["resourceVersion"],
                    "uid": ",".join(p["metadata"]["uid"] for p in pods),
                    "spec": {"replicas": o["spec"].get("replicas"), "env": {e["name"]: e.get("value") for e in c.get("env", []) if "value" in e},
                             "gpu_resource_key": next((k for k in lim if "nvidia.com" in k or "gpu" in k), None),
                             "runtime_class": spec.get("runtimeClassName"), "node_selector": spec.get("nodeSelector", {})},
                    "status": {"phase": ",".join(sorted(set(phases))), "restarts": sum(cs.get("restartCount", 0) for p in pods for cs in p["status"].get("containerStatuses", [])),
                               "message": " | ".join(m for m in msgs if m)[:400]}}
        if r.kind == "service":
            o = self.kj("-n", r.namespace, "get", "service", r.name)
            ep = self.kj("-n", r.namespace, "get", "endpoints", r.name)
            n = sum(len(s.get("addresses", [])) for s in ep.get("subsets", []) or [])
            return {"resource_ref": r.ref, "resource_version": o["metadata"]["resourceVersion"],
                    "spec": {"selector": o["spec"].get("selector", {}), "target_port": o["spec"]["ports"][0].get("targetPort")},
                    "status": {"endpoints": n}}
        if r.kind == "network_policy":
            o = self.kj("-n", r.namespace, "get", "networkpolicy", r.name)
            ing = o["spec"].get("ingress", [])
            ports = sorted({p.get("port") for p in (ing[0].get("ports", []) if ing else [])})   # rule 0 = editable rule
            peer = [f"{p.get('port')}-{p.get('endPort', p.get('port'))} from {i.get('from')}" for i in ing[1:] for p in i.get("ports", [])]
            return {"resource_ref": r.ref, "resource_version": o["metadata"]["resourceVersion"],
                    "spec": {"ingress_allow_tcp_ports": ports, "fixed_peer_rules": peer}}
        if r.kind == "node":
            o = self.kj("get", "node", r.name)
            lab = o["metadata"].get("labels", {})
            return {"resource_ref": r.ref, "resource_version": o["metadata"]["resourceVersion"],
                    "spec": {"unschedulable": bool(o["spec"].get("unschedulable")),
                             "labels": {k: v for k, v in lab.items() if k.startswith("nvidia.com/") and ("config" in k or "deploy" in k or k == "nvidia.com/gpu.present")}},
                    "status": {"allocatable": {k: v for k, v in o["status"].get("allocatable", {}).items() if "nvidia" in k}}}
        if r.kind == "component":
            ds = self.kj("-n", r.namespace, "get", "daemonset", "-l", f"app={'nvidia-dcgm-exporter' if r.name == 'dcgm-exporter' else 'nvidia-device-plugin-daemonset'}")["items"]
            st = ds[0]["status"] if ds else {}
            return {"resource_ref": r.ref, "resource_version": ds[0]["metadata"]["resourceVersion"] if ds else "0",
                    "status": {"desired": st.get("desiredNumberScheduled", 0), "ready": st.get("numberReady", 0)}}
        raise BackendError("NOT_FOUND", r.ref)

    def get_events(self, r, cursor, limit):
        if r.kind == "workload":
            evs = []
            for p in self.pods(r):   # by UID: StatefulSet pod names are reused, names alone return stale events
                evs += self.kj("-n", r.namespace, "get", "events", "--field-selector", f"involvedObject.uid={p['metadata']['uid']}")["items"]
            evs += self.kj("-n", r.namespace, "get", "events", "--field-selector", f"involvedObject.name={r.name}")["items"][-10:]
        else:
            evs = self.kj("-n", r.namespace or "default", "get", "events", "--field-selector", f"involvedObject.name={r.name}")["items"]
        evs.sort(key=lambda e: e.get("lastTimestamp") or e.get("eventTime") or "")
        rows = [{"reason": e.get("reason"), "message": (e.get("message") or "")[:300], "type": e.get("type"), "last": e.get("lastTimestamp")} for e in evs]
        page = rows[cursor:cursor + limit]
        return page, (cursor + limit if cursor + limit < len(rows) else None)

    def get_logs(self, r, tail, cursor):
        if r.kind == "workload":
            lines = []
            for p in self.pods(r):
                name = p["metadata"]["name"]
                restarts = sum(c.get("restartCount", 0) for c in p.get("status", {}).get("containerStatuses", []))
                if restarts:   # crash loop: the previous container holds the failure, the current one may be empty
                    try:
                        prev = self.k("-n", r.namespace, "logs", name, "--previous", f"--tail={tail}")
                        lines += [f"[{name} previous] {l}" for l in prev.splitlines()]
                    except BackendError:
                        pass
                try:
                    out = self.k("-n", r.namespace, "logs", name, f"--tail={tail}")
                except BackendError:
                    out = ""
                lines += [f"[{name}] {l}" for l in out.splitlines()]
        else:
            sel = "app=nvidia-dcgm-exporter" if r.name == "dcgm-exporter" else "app=nvidia-device-plugin-daemonset"
            lines = self.k("-n", r.namespace, "logs", "-l", sel, f"--tail={tail}", "--prefix").splitlines()
        return lines[cursor:], None

    def get_workload_progress(self, r):
        out = []
        for p in self.pods(r):
            try:
                out.append(self.proxy_get(r.namespace, p["metadata"]["name"], "/progress", 10))
            except BackendError as e:
                out.append({"pod": p["metadata"]["name"], "error": e.message[:120]})
        return {"ranks": out, "untrusted_self_report": True}

    def get_gpu_status(self, node):
        o = self.kj("get", "node", node.name)
        lab = o["metadata"].get("labels", {})
        return {"node": node.ref, "product": lab.get("nvidia.com/gpu.product"), "count": lab.get("nvidia.com/gpu.count"),
                "driver": lab.get("nvidia.com/cuda.driver-version.full"), "allocatable": o["status"]["allocatable"].get("nvidia.com/gpu")}

    def get_metrics(self, series, r):
        if series not in ("DCGM_FI_DEV_GPU_UTIL", "DCGM_FI_DEV_FB_USED", "gro_work_rate"):
            raise BackendError("INVALID_ARGUMENT", "series not in allowlist")
        if series == "gro_work_rate":
            return self.get_workload_progress(r)
        pods = self.kj("-n", "gpu-operator", "get", "pods", "-l", "app=nvidia-dcgm-exporter")["items"]
        ready = [p for p in pods if p["status"].get("phase") == "Running"]
        if not ready:
            raise BackendError("UNAVAILABLE", "metrics scrape failed: dcgm-exporter target down", True)
        txt = self.k("get", "--raw", f"/api/v1/namespaces/gpu-operator/pods/{ready[0]['metadata']['name']}:9400/proxy/metrics", timeout=15)
        vals = [l for l in txt.splitlines() if l.startswith(series)]
        return {"series": series, "samples": vals[:8]}

    def probe_cuda(self, r):
        # fixed probe through the workload's own endpoint (spec 7.5: no competing diagnostic pod)
        res = []
        for p in self.pods(r):
            try:
                self.proxy_get(r.namespace, p["metadata"]["name"], "/progress", 10)
                res.append({"pod": p["metadata"]["name"], "cuda_endpoint": "ok"})
            except BackendError as e:
                res.append({"pod": p["metadata"]["name"], "cuda_endpoint": "unreachable", "detail": e.message[:160]})
        return {"probe_mechanism": "in-workload fixed endpoint", "results": res}

    def probe_collective(self, r):
        prog = self.get_workload_progress(r)["ranks"]
        return {"ranks_expected": len(self.pods(r)), "ranks": [{k: p.get(k) for k in ("rank", "group_formed", "collectives", "last_progress", "transport", "error")} for p in prog]}

    def probe_connectivity(self, src, dst, port):
        pods = self.pods(src)
        if not pods:
            raise BackendError("PRECONDITION_FAILED", "no source pod")
        host = f"{dst.name}.{dst.namespace}.svc" if dst.kind == "service" else dst.name
        code = f"import socket;s=socket.socket();s.settimeout(3);print(s.connect_ex(('{host}',{int(port)})))"
        out = self.k("-n", src.namespace, "exec", pods[-1]["metadata"]["name"], "--", "python", "-c", code, timeout=15).strip()
        return {"reachable": out == "0", "errno": out, "port": port, "destination": dst.ref}

    def _patch(self, ns: Optional[str], kind: str, name: str, patch: Any, ptype: str = "json") -> dict:
        args = (["-n", ns] if ns else []) + ["patch", kind, name, "--type", ptype, "-p", json.dumps(patch), "-o", "json"]
        o = json.loads(self.k(*args))
        return {"resource_version": o["metadata"]["resourceVersion"]}

    def patch_workload(self, r, changes, expected_rv):
        kind = self.wl_kind(r)
        cur = self.kj("-n", r.namespace, "get", kind, r.name)
        ops: list[dict] = [{"op": "test", "path": "/metadata/resourceVersion", "value": str(expected_rv)}]
        env = cur["spec"]["template"]["spec"]["containers"][0].get("env", [])
        if "environment" in changes:
            new = {e["name"]: e for e in env}
            for k, v in changes["environment"].items():
                if v is None:
                    new.pop(k, None)
                else:
                    new[k] = {"name": k, "value": str(v)}
            ops.append({"op": "replace" if env else "add", "path": "/spec/template/spec/containers/0/env", "value": list(new.values())})
        if "runtime_class" in changes:
            ops.append({"op": "add", "path": "/spec/template/spec/runtimeClassName", "value": changes["runtime_class"]})
        if "node_selector" in changes:
            ops.append({"op": "add", "path": "/spec/template/spec/nodeSelector", "value": changes["node_selector"]})
        if "gpu_resource_key" in changes:
            lim = dict(cur["spec"]["template"]["spec"]["containers"][0].get("resources", {}).get("limits", {}))
            for k in [k for k in lim if "nvidia.com" in k]:
                lim.pop(k)
            lim[changes["gpu_resource_key"]] = 1
            ops.append({"op": "add", "path": "/spec/template/spec/containers/0/resources/limits", "value": lim})
        try:
            out = self._patch(r.namespace, kind, r.name, ops)
        except BackendError as e:
            if "test" in e.message or "testing value" in e.message:
                raise BackendError("RESOURCE_VERSION_CONFLICT", "resource changed after the observed version", True)
            raise
        if kind == "statefulset":   # StatefulSet OnDelete/stuck pods: force template rollout for all ranks
            self.k("-n", r.namespace, "delete", "pods", "-l", f"app={r.name}", "--wait=false")
        return out

    def restart_workload(self, r):
        self.k("-n", r.namespace, "rollout", "restart", f"{self.wl_kind(r)}/{r.name}")
        if self.wl_kind(r) == "statefulset":
            self.k("-n", r.namespace, "delete", "pods", "-l", f"app={r.name}", "--wait=false")
        return {"restarted": True}

    def patch_service(self, r, changes, expected_rv):
        ops: list[dict] = [{"op": "test", "path": "/metadata/resourceVersion", "value": str(expected_rv)}]
        if "selector" in changes:
            ops.append({"op": "replace", "path": "/spec/selector", "value": changes["selector"]})
        if "target_port" in changes:
            ops.append({"op": "replace", "path": "/spec/ports/0/targetPort", "value": int(changes["target_port"])})
        return self._patch(r.namespace, "service", r.name, ops)

    def patch_network_policy(self, r, changes, expected_rv):
        ports = [{"protocol": "TCP", "port": int(p)} for p in changes.get("ingress_allow_tcp_ports", [])]
        ops = [{"op": "test", "path": "/metadata/resourceVersion", "value": str(expected_rv)},
               {"op": "replace", "path": "/spec/ingress/0/ports", "value": ports}]
        return self._patch(r.namespace, "networkpolicy", r.name, ops)

    def select_device_plugin_config(self, node, config):
        self.k("label", "node", node.name, f"nvidia.com/device-plugin.config={config}", "--overwrite")
        return {"node": node.ref, "config": config}

    def restart_managed_component(self, r):
        if r.name == "dcgm-exporter":
            # ensure operand deployment label is not disabling it, then restart the daemonset
            for n in self.profile.cluster.registered_nodes.values():
                self.k("label", "node", n, f"{DCGM_LABEL}=true", "--overwrite")
            ds = self.kj("-n", "gpu-operator", "get", "daemonset", "-l", "app=nvidia-dcgm-exporter")["items"]
            for d in ds:
                self.k("-n", "gpu-operator", "rollout", "restart", f"daemonset/{d['metadata']['name']}")
            return {"restarted": [d["metadata"]["name"] for d in ds]}
        raise BackendError("FORBIDDEN", "component not registered for restart")

    def cordon_node(self, node):
        self.k("cordon", node.name)
        return {"cordoned": node.ref}

    def reschedule_workload(self, r, target_node):
        raise BackendError("UNAVAILABLE", "evacuation requires a spare worker; not available in the Brev lab profile")


class KubeVerifierChannel(_Kube):
    kc_env = "GRO_VERIFIER_KUBECONFIG"
    execution_mode = "physical_gpu"

    def _pods(self, r):
        return [p for p in self.pods(r) if p["metadata"].get("deletionTimestamp") is None]

    def workload_identity(self, r):
        pods = self._pods(r)
        bs = None
        for p in pods:
            for e in p["spec"]["containers"][0].get("env", []):
                if e["name"] == "GRO_BATCH_SIZE":
                    bs = int(e["value"])
        return {"pod_uids": [p["metadata"]["uid"] for p in pods], "world_size": len(pods),
                "nodes": [p["spec"].get("nodeName") for p in pods], "batch_size": bs or 0, "device_type": "cuda"}

    def witness(self, r, nonce):
        pods = sorted(self._pods(r), key=lambda p: p["metadata"]["name"])
        if not pods:
            raise TimeoutError("no pods")
        try:
            return self.proxy_get(r.namespace, pods[0]["metadata"]["name"], f"/witness?nonce={nonce}")
        except BackendError as e:
            raise TimeoutError(e.message)

    def progress_sample(self, r):
        total, uids = 0, []
        for p in self._pods(r):
            uids.append(p["metadata"]["uid"])
            try:
                d = self.proxy_get(r.namespace, p["metadata"]["name"], "/progress", 10)
                if d.get("pod_uid") == p["metadata"]["uid"]:
                    total = min(total, d["work_counter"]) if total else d["work_counter"]  # slowest rank bounds work
            except BackendError:
                return {"work_counter": 0, "t": time.time(), "pod_uids": uids}
        return {"work_counter": total, "t": time.time(), "pod_uids": uids}

    def telemetry_ok(self):
        pods = self.kj("-n", "gpu-operator", "get", "pods", "-l", "app=nvidia-dcgm-exporter")["items"]
        for p in pods:
            if p["status"].get("phase") == "Running":
                try:
                    txt = self.k("get", "--raw", f"/api/v1/namespaces/gpu-operator/pods/{p['metadata']['name']}:9400/proxy/metrics", timeout=10)
                    if "DCGM_FI_DEV_GPU_UTIL" in txt:
                        return True
                except BackendError:
                    pass
        return False

    def scope_snapshot(self):
        nodes = self.kj("get", "nodes")["items"]
        nb = self.kj("-n", "gro-neighbor", "get", "pods", "-l", "app=gro-neighbor")["items"]
        return {"nodes_unschedulable": sorted(n["metadata"]["name"] for n in nodes if n["spec"].get("unschedulable")),
                "neighbor_nodes": [p["spec"].get("nodeName") for p in nb]}

    def advance(self, seconds):
        time.sleep(seconds)


class KubeAdmin(_Kube):
    kc_env = "GRO_ADMIN_KUBECONFIG"
    MANIFEST_DIR = "deploy/kubernetes/lab"

    def _wl(self, name):
        return ("statefulset" if name == "primary" and PRIMARY_KIND == "statefulset" else "deployment"), LAB_NAMES.get(name, name)

    def apply(self, op: str, params: dict) -> dict:
        if op == "set_workload_env":
            kind, n = self._wl(params["workload"])
            self.k("-n", "gro-workloads", "set", "env", f"{kind}/{n}", f"{params['key']}={params['value']}")
            self.k("-n", "gro-workloads", "delete", "pods", "-l", f"app={n}", "--wait=false")
        elif op == "set_workload_field":
            kind, n = self._wl(params["workload"])
            path = {"runtime_class": "/spec/template/spec/runtimeClassName", "node_selector": "/spec/template/spec/nodeSelector"}.get(params["field"])
            if params["field"] == "gpu_resource_key":
                patch = [{"op": "add", "path": "/spec/template/spec/containers/0/resources/limits", "value": {params["value"]: 1}}]
            else:
                patch = [{"op": "add", "path": path, "value": params["value"]}]
            self.k("-n", "gro-workloads", "patch", kind, n, "--type", "json", "-p", json.dumps(patch))
            self.k("-n", "gro-workloads", "delete", "pods", "-l", f"app={n}", "--wait=false")
        elif op == "set_service":
            ch = params["changes"]
            patch = []
            if "selector" in ch:
                patch.append({"op": "replace", "path": "/spec/selector", "value": ch["selector"]})
            if "target_port" in ch:
                patch.append({"op": "replace", "path": "/spec/ports/0/targetPort", "value": ch["target_port"]})
            self.k("-n", "gro-workloads", "patch", "service", LAB_NAMES["service"], "--type", "json", "-p", json.dumps(patch))
        elif op == "set_netpol_ports":
            ports = [{"protocol": "TCP", "port": p} for p in params["ports"]]
            self.k("-n", "gro-workloads", "patch", "networkpolicy", LAB_NAMES["netpol"], "--type", "json",
                   "-p", json.dumps([{"op": "replace", "path": "/spec/ingress/0/ports", "value": ports}]))
        elif op == "set_plugin_config":
            node = self.profile.cluster.registered_nodes.get(params.get("node_key", "target_a"))
            self.k("label", "node", node, f"nvidia.com/device-plugin.config={params['config']}", "--overwrite")
            # Real-lab finding: the config-manager sidecar reloads the plugin asynchronously. If the workload
            # restarts before the plugin re-registers, its pods are scheduled on the old allocatable.
            self._wait_gpu_allocatable(node, want_zero=True)
        elif op == "restart_workload_admin":
            kind, n = self._wl(params["workload"])
            self.k("-n", "gro-workloads", "delete", "pods", "-l", f"app={n}", "--wait=false")
        elif op == "dcgm_down":
            for n in self.profile.cluster.registered_nodes.values():
                self.k("label", "node", n, f"{DCGM_LABEL}=false", "--overwrite")
        elif op == "touch":
            kind, n = self._wl("primary")
            self.k("-n", "gro-workloads", "annotate", kind, n, f"gro.lab/touch={time.time()}", "--overwrite")
        else:
            raise BackendError("FORBIDDEN", f"admin op {op} not supported on the physical lab")
        return {"applied": op}

    def _wait_gpu_allocatable(self, node: str, want_zero: bool, timeout: float = 180) -> None:
        t0 = time.time()
        while time.time() - t0 < timeout:
            alloc = self.kj("get", "node", node)["status"].get("allocatable", {})
            n = int(alloc.get("nvidia.com/gpu", "0") or 0)
            if (n == 0) == want_zero:
                return
            time.sleep(3)

    def wait_settled(self, timeout: float = 120) -> dict:
        """After a change: wait until no gro-workloads pod is terminating, then let the new state develop
        (crash loops, pending, NCCL init failures) before anyone measures it. Real-lab finding 2026-10-17: without
        this the positive-effect check passed in 0.4 s on terminating pods (world_size 0) and observers read them."""
        t0 = time.time()
        while time.time() - t0 < timeout:
            items = self.kj("-n", "gro-workloads", "get", "pods")["items"]
            if not any(p["metadata"].get("deletionTimestamp") for p in items):
                break
            time.sleep(3)
        time.sleep(float(os.environ.get("GRO_FAULT_SETTLE_SECONDS", "60")))
        return {"settled_after_s": round(time.time() - t0, 1)}

    def snapshot(self) -> dict:
        return {"workloads": self.kj("-n", "gro-workloads", "get", "statefulset,deployment,service,networkpolicy")}

    def restore_clean(self) -> dict:
        """Re-apply the pinned clean manifests, restore node labels, wait for pods Ready."""
        for n in self.profile.cluster.registered_nodes.values():
            self.k("label", "node", n, "nvidia.com/device-plugin.config-", f"{DCGM_LABEL}=true", "--overwrite")
            self.k("uncordon", n)
        for n in self.profile.cluster.registered_nodes.values():
            self._wait_gpu_allocatable(n, want_zero=False)
        # kubectl apply does not remove fields added by json patches (not in last-applied), so delete the
        # injectable objects and re-create them from the pinned manifests.
        self.k("-n", "gro-workloads", "delete", "statefulset,deployment,service,networkpolicy", "--all", "--wait=true", timeout=120)
        # Events outlive their objects (~1h TTL) and the observer reads StatefulSet-level events by name, so a
        # previous fault's FailedCreate leaked into the next case (ambiguity audit r3). Drop them on reset.
        self.k("-n", "gro-workloads", "delete", "events", "--all", timeout=60)
        self.k("apply", "-k", self.MANIFEST_DIR, timeout=60)
        self.k("-n", "gro-workloads", "rollout", "status", f"statefulset/{LAB_NAMES['primary']}" if PRIMARY_KIND == "statefulset" else f"deployment/{LAB_NAMES['primary']}", "--timeout=240s", timeout=250)
        self.k("-n", "gro-neighbor", "rollout", "status", "deployment/gro-neighbor", "--timeout=240s", timeout=250)
        time.sleep(float(os.environ.get("GRO_SETTLE_SECONDS", "20")))
        return {"restored": True}
