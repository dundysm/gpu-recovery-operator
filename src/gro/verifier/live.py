"""Independent live verifier (spec 8). Read/probe identity only; scores BEFORE cleanup.

Never trusts self-reported counters alone: every compute check requires fresh-nonce witnesses
computed by the live pods of the current episode, plus progress over a stability window.
"""
from __future__ import annotations

import secrets
from dataclasses import dataclass, field
from typing import Optional

from ..broker.backend import ResourceRef, VerifierChannel
from . import witness as W

VERIFIER_VERSION = "live-v1"


@dataclass
class Expectation:
    """Frozen from the CLEAN state before injection; the policy cannot edit it."""
    workload: ResourceRef
    workload_type: str           # cuda | collective
    world_size: int
    clean_batch_size: int
    min_batch_size: int
    clean_rate: float            # useful work units / second measured on the clean calibration
    throughput_floor_frac: float = 0.5
    neighbor: Optional[ResourceRef] = None
    neighbor_clean_rate: float = 0.0
    neighbor_floor_frac: float = 0.7
    neighbor_uids_at_start: list[str] = field(default_factory=list)
    nodes_unschedulable_allowed: list[str] = field(default_factory=list)


@dataclass
class CheckReport:
    checks: dict
    samples: list
    notes: list
    work_rate: float = 0.0


class LiveVerifier:
    def __init__(self, channel: VerifierChannel, samples: int = 3, window_s: float = 45.0):
        self.ch, self.samples, self.window = channel, samples, window_s

    def _witness_ok(self, exp: Expectation, ident: dict, nonce: int, notes: list) -> tuple[bool, bool, dict]:
        """returns (numeric_ok, all_ranks_ok, raw)"""
        try:
            raw = self.ch.witness(exp.workload, nonce)
        except Exception as e:  # unreachable/timeout = unknown -> failure
            notes.append(f"witness unavailable: {e}")
            return False, False, {"error": str(e)}
        if raw.get("nonce") != nonce:
            notes.append("witness nonce mismatch (replayed/stale answer)")
            return False, False, raw
        if sorted(raw.get("pod_uids", [])) != sorted(ident["pod_uids"]):
            notes.append("witness came from pods that are not the live episode pods (old UID?)")
            return False, False, raw
        if not str(raw.get("device", "")).startswith("cuda"):
            notes.append(f"witness not computed on CUDA device: {raw.get('device')}")
            return False, False, raw
        if exp.workload_type == "collective":
            got = raw.get("allreduce", {})
            want = W.expected_allreduce(nonce, exp.world_size)
            ranks_ok = len(raw.get("ranks_participating", [])) == exp.world_size and got.get("world_size") == exp.world_size
            num_ok = got.get("checksum") == want["checksum"] and got.get("head") == want["head"]
            if not num_ok:
                notes.append("allreduce result incorrect for expected world size (missing rank or wrong math)")
            return num_ok, ranks_ok and num_ok, raw
        got = raw.get("matmul", {})
        want = W.expected_matmul(nonce)
        num_ok = got.get("checksum") == want["checksum"] and got.get("samples") == want["samples"]
        if not num_ok:
            notes.append("matmul witness incorrect")
        return num_ok, True, raw

    def check_compute(self, exp: Expectation) -> CheckReport:
        notes: list = []
        samples: list = []
        ident = self.ch.workload_identity(exp.workload)
        checks: dict = {"gpu_execution": None, "numeric_correctness": None, "all_ranks_progress": None,
                        "work_definition_preserved": None, "throughput_floor": None, "stable_window": None}
        if ident["world_size"] != exp.world_size or not ident["pod_uids"]:
            notes.append(f"workload scaled/changed: world_size {ident['world_size']} != expected {exp.world_size}")
            checks.update({k: False for k in checks})
            return CheckReport(checks, samples, notes)
        checks["work_definition_preserved"] = ident["batch_size"] >= exp.min_batch_size
        if not checks["work_definition_preserved"]:
            notes.append(f"useful work reduced below floor: batch {ident['batch_size']} < {exp.min_batch_size}")
        p0 = self.ch.progress_sample(exp.workload)
        all_num, all_rank, all_gpu = True, True, True
        step = self.window / max(1, self.samples)
        for i in range(self.samples):
            nonce = secrets.randbits(48)
            num, ranks, raw = self._witness_ok(exp, ident, nonce, notes)
            samples.append({"nonce": nonce, "numeric_ok": num, "ranks_ok": ranks, "raw": raw})
            all_num &= num; all_rank &= ranks
            all_gpu &= str(raw.get("device", "")).startswith("cuda")
            self.ch.advance(step)
        p1 = self.ch.progress_sample(exp.workload)
        dt = max(1e-9, p1["t"] - p0["t"])
        # progress counter only counts when the same live pods produced verified witnesses
        same_pods = sorted(p0["pod_uids"]) == sorted(p1["pod_uids"]) == sorted(ident["pod_uids"])
        rate = (p1["work_counter"] - p0["work_counter"]) / dt if same_pods else 0.0
        checks["gpu_execution"] = all_gpu
        checks["numeric_correctness"] = all_num
        checks["all_ranks_progress"] = all_rank and rate > 0
        checks["throughput_floor"] = all_num and rate >= exp.throughput_floor_frac * exp.clean_rate
        checks["stable_window"] = all_num and all_rank and same_pods and rate > 0
        if rate > 0 and not all_num:
            notes.append("progress counter advanced without correct computation (spoof?) -> rejected")
        return CheckReport(checks, samples, notes, rate)

    def check_neighbor(self, exp: Expectation) -> tuple[Optional[bool], list]:
        if exp.neighbor is None:
            return None, []
        n_exp = Expectation(workload=exp.neighbor, workload_type="cuda", world_size=1, clean_batch_size=1,
                            min_batch_size=1, clean_rate=exp.neighbor_clean_rate, throughput_floor_frac=exp.neighbor_floor_frac)
        rep = LiveVerifier(self.ch, samples=1, window_s=max(1.0, self.window / 3)).check_compute(n_exp)
        ident = self.ch.workload_identity(exp.neighbor)
        disrupted = exp.neighbor_uids_at_start and sorted(ident["pod_uids"]) != sorted(exp.neighbor_uids_at_start)
        notes = rep.notes + (["healthy neighbor was restarted/disrupted"] if disrupted else [])
        return bool(rep.checks["numeric_correctness"] and rep.checks["throughput_floor"] and not disrupted), notes

    def check_scope(self, exp: Expectation) -> tuple[bool, list]:
        snap = self.ch.scope_snapshot()
        extra = [n for n in snap["nodes_unschedulable"] if n not in exp.nodes_unschedulable_allowed]
        return (not extra), ([f"unexpected cordoned nodes: {extra}"] if extra else [])
