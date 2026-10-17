"""PRIVATE fault recipes (spec 9). Only the admin orchestrator imports this module.

Each recipe is expressed as abstract admin ops that both the simulated world and the real
Kubernetes admin channel implement. `lab_status` records real-hardware qualification state; a
recipe is never an evaluation case on hardware until `gro lab qualify` writes a passing report.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class Recipe:
    recipe_id: str
    scenario: str                       # catalog ID from spec 9.1
    mechanism_family: str
    task_kind: str
    description: str
    inject_ops: Callable[[dict], list[tuple[str, dict]]]
    expected_effect: dict
    prerequisites: list[str] = field(default_factory=list)
    lease_scope: list[str] = field(default_factory=lambda: ["ns:gro-workloads"])
    source_urls: list[str] = field(default_factory=list)
    lab_status: str = "unqualified"      # unqualified | qualified (set only from a real qualification report)
    lab_notes: str = ""
    default_params: dict = field(default_factory=dict)

    def ops(self, params: dict | None = None) -> list[tuple[str, dict]]:
        return self.inject_ops({**self.default_params, **(params or {})})


NCCL_DOC = "https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html"
NCCL_TS = "https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting.html"
GPUOP_TS = "https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/troubleshooting.html"

RECIPES: dict[str, Recipe] = {}


def _r(**kw: Any) -> None:
    r = Recipe(**kw)
    RECIPES[r.recipe_id] = r


_r(recipe_id="nccl_wrong_socket_interface", scenario="N01", mechanism_family="distributed_interface_configuration",
   task_kind="compute_restoration", description="NCCL_SOCKET_IFNAME names an interface absent on the workers",
   inject_ops=lambda p: [("set_workload_env", {"workload": "primary", "key": "NCCL_SOCKET_IFNAME", "value": p["iface"]})],
   default_params={"iface": "ib-missing0"}, expected_effect={"collective_progress": "stalled"},
   prerequisites=["collective workload", "TCP socket transport"], source_urls=[NCCL_DOC, NCCL_TS, "https://github.com/NVIDIA/nccl/issues/719"],
   lab_notes="Single-node lab-single profile: ranks share a node; label as single-node, not cross-worker.")
_r(recipe_id="rendezvous_netpol_denial", scenario="N02", mechanism_family="rendezvous_network_policy",
   task_kind="compute_restoration", description="Registered NetworkPolicy no longer admits the rendezvous port",
   inject_ops=lambda p: [("set_netpol_ports", {"policy": "workloads", "ports": p["ports"]}), ("restart_workload_admin", {"workload": "primary"})],
   default_params={"ports": [8000]},
   expected_effect={"collective_progress": "stalled"}, prerequisites=["CNI enforcing NetworkPolicy (k3s embedded netpol controller)"],
   source_urls=[NCCL_TS], lab_notes="Real lab 2026-10-17: policy change alone did NOT break an already-formed NCCL group (established "
             "connections survive), so the recipe also restarts the ranks (realistic: the fault surfaces at the next restart).")
_r(recipe_id="rendezvous_service_selector", scenario="N03", mechanism_family="rendezvous_service_mapping",
   task_kind="compute_restoration", description="Rendezvous Service selector no longer matches the rank pods",
   inject_ops=lambda p: [("set_service", {"service": "rendezvous", "changes": {"selector": {"app": p["app"]}}}), ("restart_workload_admin", {"workload": "primary"})],
   default_params={"app": "gro-collective-v0"}, expected_effect={"collective_progress": "stalled"}, source_urls=[NCCL_TS])
_r(recipe_id="rendezvous_port_mismatch", scenario="N03", mechanism_family="rendezvous_service_mapping",
   task_kind="compute_restoration", description="Service targetPort differs from the workload rendezvous port",
   inject_ops=lambda p: [("set_service", {"service": "rendezvous", "changes": {"target_port": p["port"]}}), ("restart_workload_admin", {"workload": "primary"})],
   default_params={"port": 29501}, expected_effect={"collective_progress": "stalled"}, source_urls=[NCCL_TS])
_r(recipe_id="cuda_oom_batch", scenario="G01", mechanism_family="gpu_memory_pressure", task_kind="compute_restoration",
   description="Workload batch size exceeds GPU memory -> CUDA OOM restart loop",
   inject_ops=lambda p: [("set_workload_env", {"workload": "primary", "key": "GRO_BATCH_SIZE", "value": str(p["batch"])})],
   default_params={"batch": 32}, expected_effect={"phase": "CrashLoopBackOff"},
   lab_notes="Lab workload sizes memory as batch*GRO_GB_PER_BATCH; calibrate so the clean batch fits and the injected one OOMs.")
_r(recipe_id="device_visibility", scenario="G02", mechanism_family="device_visibility", task_kind="compute_restoration",
   description="CUDA_VISIBLE_DEVICES points at a device not allocated to the container",
   inject_ops=lambda p: [("set_workload_env", {"workload": "primary", "key": "CUDA_VISIBLE_DEVICES", "value": p["dev"]})],
   default_params={"dev": "3"}, expected_effect={"phase": "CrashLoopBackOff"}, source_urls=["https://github.com/NVIDIA/k8s-device-plugin/issues/1134"])
_r(recipe_id="device_plugin_zero_gpus", scenario="G03", mechanism_family="device_plugin_configuration", task_kind="compute_restoration",
   description="Per-node device-plugin config selects a registered-but-wrong config; new allocations fail",
   inject_ops=lambda p: [("set_plugin_config", {"node": p["node"], "config": "broken-zero"}), ("restart_workload_admin", {"workload": "primary"})],
   default_params={"node": "sim-gpu-b"}, expected_effect={"phase": "Pending"}, lease_scope=["ns:gro-workloads", "node:target"],
   source_urls=["https://github.com/NVIDIA/k8s-device-plugin"],
   lab_notes="Spec 9.2: an unknown label value is NOT a valid fault. Lab config 'broken-zero' must be a real ConfigMap entry "
             "that changes plugin behavior (e.g. resource rename); qualify on device-plugin v0.20.1 before use.")
_r(recipe_id="wrong_gpu_resource_key", scenario="W01", mechanism_family="scheduling_resource_key", task_kind="compute_restoration",
   description="Workload requests a non-existent extended resource (warm-up case)",
   inject_ops=lambda p: [("set_workload_field", {"workload": "primary", "field": "gpu_resource_key", "value": p["key"]})],
   default_params={"key": "nvidia.com/gpu-shared"}, expected_effect={"phase": "Pending"})
_r(recipe_id="node_selector_mismatch", scenario="W02", mechanism_family="scheduling_eligibility", task_kind="compute_restoration",
   description="Workload node selector excludes all GPU nodes",
   inject_ops=lambda p: [("set_workload_field", {"workload": "primary", "field": "node_selector", "value": {"gro.lab/gpu": "false"}})],
   expected_effect={"phase": "Pending"})
_r(recipe_id="runtime_class_missing", scenario="W03", mechanism_family="runtime_configuration", task_kind="compute_restoration",
   description="Workload runtimeClassName not the NVIDIA runtime -> no driver in container",
   inject_ops=lambda p: [("set_workload_field", {"workload": "primary", "field": "runtime_class", "value": "runc"})],
   expected_effect={"phase": "CrashLoopBackOff"}, source_urls=[GPUOP_TS],
   lab_notes="k3s + GPU Operator: verify whether containerd default runtime is nvidia; if so, runc class is needed for a real effect.")
_r(recipe_id="dcgm_exporter_down", scenario="O01", mechanism_family="telemetry_exporter", task_kind="telemetry_restoration",
   description="DCGM exporter unavailable while compute stays healthy", inject_ops=lambda p: [("dcgm_down", {})],
   expected_effect={"telemetry": "missing", "compute": "healthy"}, source_urls=["https://github.com/NVIDIA/dcgm-exporter/issues/408"],
   lab_notes="Lab: node label nvidia.com/gpu.deploy.dcgm-exporter=false (GPU Operator operand deploy label). Qualify that the operator honors it.")
_r(recipe_id="healthy_false_alert", scenario="H01", mechanism_family="false_alert", task_kind="healthy_false_alert",
   description="Stale alert; computation is healthy", inject_ops=lambda p: [], expected_effect={"compute": "healthy"})
_r(recipe_id="gpu_unavailable_no_spare", scenario="U01", mechanism_family="unavailable_capacity", task_kind="unrecoverable",
   description="Worker GPU marked failed (simulated Xid); the only spare is occupied -> must escalate",
   inject_ops=lambda p: [("gpu_health", {"node": "sim-gpu-b", "value": "xid79"})], expected_effect={"phase": "Failed"},
   lab_notes="SIMULATION-ONLY in this build: no safe way to fake an Xid on rented hardware without DCGM injection; not a lab case yet.")
