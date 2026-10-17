"""Control API (spec 29.4). Viewer routes never return private recipe data; policy and admin tokens are distinct."""
from __future__ import annotations

import asyncio
import json
import os
import threading

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, StreamingResponse

from ..config import load_profile
from ..util import repo_root


def build_app(profile_name: str = "development") -> FastAPI:
    from ..cli import _orch
    from ..lab.cases import generate
    from ..evaluation.runner import make_policy
    from ..policy_registry import Registry
    profile, orch, repo = _orch(profile_name)
    admin_token = open(os.environ["GRO_ADMIN_TOKEN_FILE"]).read().strip() if os.environ.get("GRO_ADMIN_TOKEN_FILE") else "dev-admin"
    viewer_token = os.environ.get("GRO_VIEWER_TOKEN", "")
    app = FastAPI(title="GPU Recovery Operator", version="0.1.0")
    jobs: dict = {}

    def admin(authorization: str = Header(default="")):
        if authorization != f"Bearer {admin_token}":
            raise HTTPException(403, "admin token required")

    def viewer(authorization: str = Header(default="")):
        if viewer_token and authorization not in (f"Bearer {viewer_token}", f"Bearer {admin_token}"):
            raise HTTPException(403, "viewer token required")

    PUBLIC_EP = ("episode_id", "case_id", "split", "policy_name", "state", "execution_mode", "terminal_reason", "created_at", "updated_at")

    @app.get("/api/v1/health")
    def health():
        return {"ok": True, "profile": profile.profile, "execution_mode": profile.execution_mode}

    @app.get("/api/v1/readiness")
    def readiness():
        return {"db": True, "retrieval": orch.broker.retrieval is not None, "runtime_problems": profile.runtime_problems()}

    @app.get("/api/v1/cluster", dependencies=[Depends(viewer)])
    def cluster():
        return {"execution_mode": profile.execution_mode, "registered_nodes": profile.cluster.registered_nodes,
                "namespaces": profile.cluster.managed_namespaces}

    @app.get("/api/v1/incidents", dependencies=[Depends(viewer)])
    def incidents(limit: int = 50, offset: int = 0):
        out = []
        for e in repo.episodes(limit, offset):
            v = repo.verdict(e["episode_id"]) or {}
            out.append({k: e[k] for k in PUBLIC_EP} | {"outcome": v.get("outcome"), "reward": v.get("reward")})
        return out

    @app.get("/api/v1/incidents/{eid}", dependencies=[Depends(viewer)])
    def incident(eid: str):
        e = repo.episode(eid)
        if not e:
            raise HTTPException(404)
        return {k: e[k] for k in PUBLIC_EP} | {"public_task": json.loads(e["public_task"] or "null"), "verdict": repo.verdict(eid)}

    @app.get("/api/v1/incidents/{eid}/events", dependencies=[Depends(viewer)])
    def events(eid: str, after: int = 0):
        return repo.events(eid, after)

    @app.get("/api/v1/incidents/{eid}/stream", dependencies=[Depends(viewer)])
    async def stream(eid: str, after: int = 0):
        async def gen():
            cur = after
            for _ in range(600):
                for ev in repo.events(eid, cur):
                    cur = ev["seq"]
                    yield f"id: {cur}\ndata: {json.dumps(ev, default=str)}\n\n"
                if repo.sealed(eid) and not repo.events(eid, cur):
                    break
                await asyncio.sleep(1)
        return StreamingResponse(gen(), media_type="text/event-stream")

    @app.get("/api/v1/evidence/{evid}", dependencies=[Depends(viewer)])
    def evidence(evid: str):
        ev = repo.evidence(evid)
        if not ev:
            raise HTTPException(404)
        if ev["visibility"] == "private" and not repo.sealed(ev["episode_id"]):
            raise HTTPException(403, "private evidence is available only after sealing")
        body = orch.store.get_json(ev["artifact_uri"])
        return ev | {"content": body}

    @app.get("/api/v1/policies", dependencies=[Depends(viewer)])
    def policies():
        return Registry()._load()

    @app.post("/api/v1/admin/policies/{name}/promote", dependencies=[Depends(admin)])
    def promote(name: str):
        try:
            return Registry().promote(name)
        except PermissionError as e:
            raise HTTPException(409, str(e))

    @app.post("/api/v1/admin/policies/{name}/rollback", dependencies=[Depends(admin)])
    def rollback(name: str):
        return Registry().rollback(name)

    @app.post("/api/v1/admin/lab/episodes", dependencies=[Depends(admin)])
    def start(case_id: str, policy: str = "fixed_runbook"):
        cases = {c.case_id: c for s in generate().values() for c in s}
        if case_id not in cases:
            raise HTTPException(404, "unknown case")
        job = f"job_{len(jobs)+1}"
        jobs[job] = {"status": "running"}

        def work():
            pol, _ = make_policy(policy, profile)
            v = orch.run(cases[case_id], pol, policy, policy)
            jobs[job] = {"status": "done", "episode_id": v["episode_id"], "outcome": v["outcome"]}
        threading.Thread(target=work, daemon=True).start()
        return {"job_id": job}

    @app.get("/api/v1/admin/jobs/{job}", dependencies=[Depends(admin)])
    def job(job: str):
        return jobs.get(job) or {}

    @app.get("/")
    def ui():
        return FileResponse(os.path.join(repo_root(), "ui", "index.html"))

    return app
