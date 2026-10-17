"""Builds the backend/verifier/admin triple for a profile. physical_gpu never falls back to fake."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from ..broker.backend import ResourceRef, Scope
from ..config import Profile


@dataclass
class Environment:
    execution_mode: str
    backend: Any
    verifier_channel: Any
    admin: Any
    make_scope: Callable[[str], Scope]
    tick: Callable[[float], None]
    names: dict


def _scope_factory(nodes: dict, ns_work: str, ns_neighbor: str, names: dict, selectors=None) -> Callable[[str], Scope]:
    def make(episode_id: str) -> Scope:
        refs = {
            "workload_primary": ResourceRef("workload_primary", "workload", ns_work, names["primary"]),
            "workload_neighbor": ResourceRef("workload_neighbor", "workload", ns_neighbor, names["neighbor"], mutable_by_policy=False),
            "svc_rendezvous": ResourceRef("svc_rendezvous", "service", ns_work, names["service"]),
            "netpol_workloads": ResourceRef("netpol_workloads", "network_policy", ns_work, names["netpol"]),
            "component_dcgm_exporter": ResourceRef("component_dcgm_exporter", "component", "gpu-operator", "dcgm-exporter"),
            "component_device_plugin": ResourceRef("component_device_plugin", "component", "gpu-operator", "device-plugin"),
        }
        for k, v in nodes.items():
            refs[f"node_{k}"] = ResourceRef(f"node_{k}", "node", None, v)
        return Scope(episode_id=episode_id, refs=refs, allowed_nodes=list(nodes.values()),
                     spare_nodes=[nodes["spare"]] if "spare" in nodes else [],
                     assigned_devices={"workload_primary": ["0", "all"]}, min_batch_size=4, max_batch_size=64,
                     registered_plugin_configs=["default"],
                     registered_service_selectors=selectors or [{"app": "gro-collective"}])
    return make


def build_environment(profile: Profile) -> Environment:
    if profile.execution_mode == "simulated":
        from ..broker.fake_cluster import FakeBackend, FakeLabAdmin, FakeVerifierChannel, FakeWorld
        world = FakeWorld()
        names = {"primary": "primary", "neighbor": "neighbor", "service": "rendezvous", "netpol": "workloads"}
        return Environment("simulated", FakeBackend(world), FakeVerifierChannel(world), FakeLabAdmin(world),
                           _scope_factory(profile.cluster.registered_nodes, "gro-workloads", "gro-neighbor", names),
                           world.advance, names)
    from ..broker.kube_backend import KubeAdmin, KubeBackend, KubeVerifierChannel, LAB_NAMES
    problems = profile.runtime_problems()
    if problems:
        raise RuntimeError("physical_gpu profile not runnable:\n- " + "\n- ".join(problems))
    import time
    be = KubeBackend(profile)
    return Environment("physical_gpu", be, KubeVerifierChannel(profile), KubeAdmin(profile),
                       _scope_factory(profile.cluster.registered_nodes, "gro-workloads", "gro-neighbor", LAB_NAMES,
                                      [{"app": "gro-collective", "statefulset.kubernetes.io/pod-name": "gro-collective-0"}]),
                       lambda s: None, LAB_NAMES)
