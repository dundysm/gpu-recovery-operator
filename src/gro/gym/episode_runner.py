"""Framework-independent session host used by the Gym resource server (and tested on CPU).

seed(): lease -> reset -> clean verify -> inject -> fault verify, then returns the public task and keeps the
episode open. tool(): routes through the broker session. verify(): live verdict, seal (idempotent), cleanup.
"""
from __future__ import annotations

import threading
from typing import Any

from ..config import load_profile
from ..control.environment import build_environment
from ..control.orchestrator import Orchestrator
from ..lab.cases import load
from ..storage.artifacts import ArtifactStore
from ..storage.db import Repo


class _ExternalPolicy:
    """Bridges the orchestrator's blocking policy.run() with externally driven tool calls."""

    def __init__(self):
        self.call = None
        self.task = None
        self.ready = threading.Event()
        self.finish = threading.Event()

    def run(self, task, call):
        self.task, self.call = task, call
        self.ready.set()
        self.finish.wait()
        return {"driver": "nemo_gym"}


class GymEpisodeHost:
    def __init__(self, profile: str, case_set: str):
        self.profile = load_profile(profile)
        self.cases = {c.case_id: c for c in load(case_set)}
        self.sessions: dict[str, dict[str, Any]] = {}
        self.lock = threading.Lock()
        # one environment per host: physical resources are exclusive -> sessions run one at a time (spec 14.2)
        self.env = build_environment(self.profile)
        self.repo = Repo(self.profile.control.database_path)
        self.store = ArtifactStore(self.profile.control.artifact_root)
        from ..retrieval.index import load as load_index
        idx = load_index(self.profile.retrieval.snapshot)
        self.orch = Orchestrator(self.profile, self.env, self.repo, self.store,
                                 retrieval=idx.search if idx else None)
        self.exclusive = threading.Lock()

    def seed(self, sid: str, case_id: str) -> dict:
        with self.lock:
            if sid in self.sessions:
                return self.sessions[sid]["task"]          # never re-seed a live episode
        self.exclusive.acquire()
        pol = _ExternalPolicy()
        holder: dict = {}
        th = threading.Thread(target=lambda: holder.update(v=self.orch.run(self.cases[case_id], pol, "gym-policy", "gym")), daemon=True)
        th.start()
        while not pol.ready.wait(0.05):
            if not th.is_alive():   # invalid environment before start
                self.exclusive.release()
                with self.lock:
                    self.sessions[sid] = {"task": {"invalid": True}, "policy": pol, "thread": th, "holder": holder}
                return {"invalid": True}
        task = pol.task.model_dump()
        with self.lock:
            self.sessions[sid] = {"task": task, "policy": pol, "thread": th, "holder": holder}
        return task

    def tool(self, sid: str, name: str, args: dict):
        s = self.sessions.get(sid)
        if s is None or s["policy"].call is None:
            from ..schemas.tools import ToolError, ToolResult
            from ..util import utcnow
            return ToolResult(call_id="none", ok=False, status="forbidden", observed_at=utcnow(),
                              error=ToolError(code="FORBIDDEN", message="no live episode for this session"))
        return s["policy"].call(name, args)

    def verify(self, sid: str) -> dict:
        s = self.sessions[sid]
        if "v" not in s["holder"]:
            s["policy"].finish.set()
            s["thread"].join()
            if self.exclusive.locked():
                self.exclusive.release()
        return s["holder"]["v"]   # sealed verdict; repeated verify returns the same object
