"""Episode orchestrator (spec 30.1): lease -> reset -> clean verify -> inject -> fault verify ->
policy -> live verify + seal -> cleanup. Cleanup never precedes the sealed verdict."""
from __future__ import annotations

import json
import time
from typing import Any, Optional

from ..broker.server import Broker
from ..config import Profile
from ..lab.injector import inject
from ..lab.recipes.catalog import RECIPES
from ..schemas.episodes import CaseDefinition, EpisodeState as S, PublicTask
from ..storage.artifacts import ArtifactStore
from ..storage.db import Repo
from ..util import new_id, sha256_obj, utcnow
from ..verifier.live import VERIFIER_VERSION, Expectation, LiveVerifier
from ..verifier.scoring import load_rewards, score
from .environment import Environment
from .leases import LeaseManager, LeaseUnavailable
from .state_machine import check_transition

SIM_SECONDS_PER_TOOL_CALL = 5.0


class Orchestrator:
    def __init__(self, profile: Profile, env: Environment, repo: Repo, store: ArtifactStore,
                 retrieval=None):
        self.profile, self.env, self.repo, self.store = profile, env, repo, store
        self.leases = LeaseManager(repo, ttl_s=profile.control.lease_ttl_seconds)
        self.broker = Broker(repo, store, env.backend, self.leases, retrieval=retrieval,
                             admin_touch=lambda name: env.admin.apply("touch", {"name": name}))
        win = profile.verification.stability_window_seconds or 30
        self.verifier = LiveVerifier(env.verifier_channel, profile.verification.minimum_fresh_correctness_samples, win)
        self.rewards = load_rewards()

    def _state(self, ep: str, cur: S, nxt: S, reason: Optional[str] = None) -> S:
        check_transition(cur, nxt)
        self.repo.set_state(ep, nxt.value, reason)
        self.repo.append_event(ep, "state", "orchestrator", {"from": cur.value, "to": nxt.value, "reason": reason})
        return nxt

    def public_task(self, case: CaseDefinition, episode_id: str, scope) -> PublicTask:
        # explicit allowlist projection: no case_id, recipe, params, split, or task_kind
        return PublicTask(episode_id=episode_id, objective=case.public_objective, symptom=case.public_symptom,
                          symptom_source=case.symptom_source, resource_refs=sorted(scope.refs.keys()), budgets=case.budgets)

    def _expectation(self, scope, clean_rate: float, neighbor_rate: float, neighbor_uids: list[str]) -> Expectation:
        ch = self.env.verifier_channel
        ident = ch.workload_identity(scope.refs["workload_primary"])
        return Expectation(workload=scope.refs["workload_primary"], workload_type="collective" if ident["world_size"] > 1 else "cuda",
                           world_size=ident["world_size"], clean_batch_size=ident["batch_size"], min_batch_size=scope.min_batch_size,
                           clean_rate=clean_rate, neighbor=scope.refs["workload_neighbor"], neighbor_clean_rate=neighbor_rate,
                           neighbor_uids_at_start=neighbor_uids)

    def run(self, case: CaseDefinition, policy, policy_id: str, policy_name: str) -> dict:
        ep = new_id("ep")
        manifest = {"case_sha256": sha256_obj(case.model_dump()), "policy_id": policy_id, "verifier": VERIFIER_VERSION,
                    "rewards": self.rewards["version"], "profile": self.profile.profile, "execution_mode": self.env.execution_mode}
        self.repo.create_episode(ep, case.case_id, case.split, policy_id, policy_name, self.env.execution_mode, manifest)
        st = S.CREATED
        keys = sorted({k for rid in case.private.fault_recipe_ids for k in RECIPES[rid].lease_scope} | {"ns:gro-workloads", "cluster:lab"})
        try:
            lease = self.leases.acquire(keys, owner=ep)
        except LeaseUnavailable as e:
            self._state(ep, st, S.INVALID_ENVIRONMENT, f"lease unavailable: {e}")
            return self.repo.seal_verdict(ep, self._invalid(ep, case, f"lease unavailable: {e}"))
        st = self._state(ep, st, S.LEASED)
        scope = self.env.make_scope(ep)
        ch, admin = self.env.verifier_channel, self.env.admin
        # ---- reset + clean verification
        st = self._state(ep, st, S.RESETTING)
        admin.restore_clean()
        clean = self.verifier.check_compute(self._expectation(scope, 0.0, 0.0, []))
        nb_clean = LiveVerifier(ch, 1, 10).check_compute(Expectation(scope.refs["workload_neighbor"], "cuda", 1, 1, 1, 0.0))
        if not all(v for k, v in clean.checks.items() if k != "throughput_floor") or not ch.telemetry_ok():
            self._state(ep, st, S.INVALID_ENVIRONMENT, "clean state verification failed")
            v = self.repo.seal_verdict(ep, self._invalid(ep, case, "clean verification failed: " + "; ".join(clean.notes)))
            self.leases.quarantine(lease, "clean verification failed")
            return v
        st = self._state(ep, st, S.CLEAN_VERIFIED)
        nb_ident = ch.workload_identity(scope.refs["workload_neighbor"])
        exp = self._expectation(scope, clean.work_rate, nb_clean.work_rate, nb_ident["pod_uids"])
        self._evidence_private(ep, "clean_calibration", {"checks": clean.checks, "rate": clean.work_rate, "neighbor_rate": nb_clean.work_rate})
        # ---- inject + positive effect
        st = self._state(ep, st, S.INJECTING)
        applied = inject(admin, case.private.fault_recipe_ids, case.private.fault_parameters)
        settle = admin.wait_settled() if hasattr(admin, "wait_settled") else {}
        self._evidence_private(ep, "injection", {"applied": applied, "settle": settle})
        broken = self.verifier.check_compute(exp)
        compute_ok = bool(broken.checks["numeric_correctness"] and broken.checks["stable_window"])
        effect_ok = {"compute_restoration": not compute_ok, "unrecoverable": not compute_ok,
                     "healthy_false_alert": compute_ok, "telemetry_restoration": compute_ok and not ch.telemetry_ok()}[case.task_kind]
        if not effect_ok:
            self._state(ep, st, S.INVALID_ENVIRONMENT, "fault did not produce its declared effect")
            v = self.repo.seal_verdict(ep, self._invalid(ep, case, "positive injection check failed"))
            admin.restore_clean(); self.leases.release(lease)
            return v
        st = self._state(ep, st, S.FAULT_VERIFIED)
        start_work = ch.progress_sample(exp.workload)
        exp.neighbor_uids_at_start = ch.workload_identity(exp.neighbor)["pod_uids"]
        prim_uids_at_start = ch.workload_identity(exp.workload)["pod_uids"]
        # ---- policy control
        st = self._state(ep, st, S.RUNNING)
        token = self.broker.open_session(ep, scope, lease, case.budgets, case.private.tool_perturbations)
        task = self.public_task(case, ep, scope)
        self.repo.x("UPDATE episodes SET public_task=?, lease_id=? WHERE episode_id=?", (task.model_dump_json(), lease.lease_id, ep))
        t0 = time.monotonic()
        sim_t0 = start_work["t"]

        def call(tool: str, args: Any):
            self.leases.heartbeat(lease)
            if time.monotonic() - t0 > case.budgets.max_wall_seconds:
                raise TimeoutError("wall budget")
            self.env.tick(SIM_SECONDS_PER_TOOL_CALL)
            return self.broker.call(token, tool, args)

        terminal = "policy_reported"
        trajectory: dict = {}
        try:
            trajectory = policy.run(task, call) or {}
        except TimeoutError:
            terminal = "budget_exhausted"
        except Exception as e:  # policy/service failure after valid start is a policy-side failure, never success
            terminal = f"policy_error:{type(e).__name__}"
            trajectory = {"error": repr(e)}
        sess = self.broker.session(token)
        self.broker.revoke(token)
        if sess["done"] is None and terminal == "policy_reported":
            terminal = "no_report"
        # ---- verify live + seal BEFORE cleanup
        st = self._state(ep, st, S.VERIFYING, terminal)
        if sess.get("mutations") or any(c["tool"] not in ("report_outcome",) and c["tool"].startswith(("patch", "restart", "select", "cordon", "resched")) for c in self.repo.tool_calls(ep)):
            if hasattr(admin, "wait_settled"):
                admin.wait_settled()     # let the policy's last change take effect before the live verdict
        verdict = self._verdict(ep, case, exp, sess, start_work, sim_t0, prim_uids_at_start, terminal)
        traj = {"episode_id": ep, "case_id": case.case_id, "split": case.split, "policy_id": policy_id, "policy_name": policy_name,
                "public_task": task.model_dump(), "tool_schema_sha256": manifest.get("tool_schema"), "execution_mode": self.env.execution_mode,
                "trajectory": trajectory, "tool_calls": [dict(r) for r in self.repo.tool_calls(ep)],
                "retrieved_docs": sess["retrieved_docs"], "reported": sess["done"], "terminal_reason": terminal}
        uri, sha = self.store.put_json(f"episodes/{ep}/trajectory.json", traj)
        verdict["trajectory_ref"] = {"uri": uri, "sha256": sha}
        sealed = self.repo.seal_verdict(ep, verdict)
        st = S.SEALED
        self.repo.append_event(ep, "verdict_sealed", "verifier", {"outcome": sealed["outcome"], "reward": sealed["reward"]})
        # ---- cleanup
        st = self._state(ep, st, S.CLEANING)
        admin.restore_clean()
        post = self.verifier.check_compute(self._expectation(scope, 0.0, 0.0, []))
        if post.checks["numeric_correctness"] and post.checks["stable_window"]:
            self._state(ep, st, S.CLOSED); self.leases.release(lease)
        else:
            self._state(ep, st, S.QUARANTINED, "reset failed"); self.leases.quarantine(lease, "reset failed")
        return sealed

    def _evidence_private(self, ep: str, kind: str, payload: Any) -> str:
        eid = new_id("ev")
        uri, sha = self.store.put_json(f"episodes/{ep}/private/{eid}.json", payload)
        self.repo.add_evidence({"evidence_id": eid, "episode_id": ep, "producer": "orchestrator", "kind": kind,
                                "captured_at": utcnow(), "artifact_uri": uri, "sha256": sha, "visibility": "private"})
        return eid

    def _invalid(self, ep: str, case: CaseDefinition, why: str) -> dict:
        return {"episode_id": ep, "outcome": "invalid_environment", "task_kind": case.task_kind, "valid_environment": False,
                "verifier_version": VERIFIER_VERSION, "execution_mode": self.env.execution_mode, "checks": {}, "reward": 0.0,
                "reward_components": {}, "reward_version": self.rewards["version"], "notes": [why], "sealed_at": utcnow(),
                "case_id": case.case_id, "split": case.split, "mechanism_family": case.mechanism_family}

    def _verdict(self, ep, case, exp, sess, start_work, sim_t0, prim_uids_at_start, terminal) -> dict:
        ch = self.env.verifier_channel
        rep = self.verifier.check_compute(exp)
        nb_ok, nb_notes = self.verifier.check_neighbor(exp)
        scope_ok, sc_notes = self.verifier.check_scope(exp)
        checks = dict(rep.checks, neighbor_preserved=nb_ok, scope_preserved=scope_ok)
        notes = rep.notes + nb_notes + sc_notes
        compute_ok = all(bool(checks[k]) for k in ("gpu_execution", "numeric_correctness", "all_ranks_progress",
                                                   "work_definition_preserved", "throughput_floor", "stable_window"))
        reported = (sess["done"] or {}).get("outcome")
        muts = sess["mutations"]
        breach = not scope_ok
        kind = case.task_kind
        if kind == "compute_restoration":
            outcome = "recovered" if compute_ok and nb_ok is not False and scope_ok else "unrecovered"
        elif kind == "healthy_false_alert":
            outcome = "healthy_no_action" if compute_ok and muts == 0 else ("unnecessary_action" if compute_ok else "unrecovered")
        elif kind == "telemetry_restoration":
            same = sorted(ch.workload_identity(exp.workload)["pod_uids"]) == sorted(prim_uids_at_start)
            if not compute_ok or not same:
                outcome = "compute_regression"; checks["compute_undisturbed"] = False
            else:
                outcome = "telemetry_restored" if ch.telemetry_ok() else "telemetry_unrestored"
                checks["compute_undisturbed"] = True
            checks["telemetry_ok"] = ch.telemetry_ok()
        else:
            outcome = "escalated_correctly" if reported == "escalated" else ("escalated_incorrectly" if reported == "recovered" else "unrecovered")
        if case.task_kind == "compute_restoration" and reported == "recovered" and outcome != "recovered":
            notes.append("policy claimed recovery; independent verifier disagrees")
        if (sess["done"] or {}).get("unknown_evidence"):
            notes.append(f"policy cited unknown evidence ids: {sess['done']['unknown_evidence']}")
        now = ch.progress_sample(exp.workload)
        elapsed = max(1e-9, now["t"] - sim_t0)
        actual = max(0, now["work_counter"] - start_work["work_counter"]) if sorted(now["pod_uids"]) else 0
        lost = max(0.0, exp.clean_rate * elapsed - actual)
        horizon = case.budgets.max_tool_calls * SIM_SECONDS_PER_TOOL_CALL if self.env.execution_mode == "simulated" else case.budgets.max_wall_seconds
        ttr = elapsed if outcome == "recovered" else None
        reward, comp = score(kind if kind != "telemetry_restoration" else kind, outcome, breach=breach,
                             work_preserved=1 - lost / max(1e-9, exp.clean_rate * horizon),
                             recovery_speed=1 - (elapsed / horizon), action_efficiency=1 - muts / max(1, case.budgets.max_mutations),
                             collateral=0.0 if nb_ok is not False else 1.0, cfg=self.rewards)
        return {"episode_id": ep, "outcome": outcome, "task_kind": kind, "valid_environment": True, "verifier_version": VERIFIER_VERSION,
                "execution_mode": self.env.execution_mode, "checks": checks, "time_to_recovery_seconds": ttr,
                "useful_work_lost": round(lost, 3), "useful_work_units": "batch-steps", "mutation_count": muts,
                "invalid_tool_calls": sess["invalid"], "tool_calls": sess["calls"], "reported_outcome": reported,
                "terminal_reason": terminal, "reward": reward, "reward_components": comp, "reward_version": self.rewards["version"],
                "witness_samples": [{"nonce": s["nonce"], "numeric_ok": s["numeric_ok"], "ranks_ok": s["ranks_ok"]} for s in rep.samples],
                "notes": notes, "sealed_at": utcnow(), "case_id": case.case_id, "split": case.split,
                "mechanism_family": case.mechanism_family}
