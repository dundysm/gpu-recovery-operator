"""NeMo Gym resource server wrapping the SAME orchestrator/broker/verifier (spec 13).

Written against nemo_gym v0.6.0 (tag 3045a793) `base_resources_server.py`, inspected at
third_party/upstream/gym_base_resources_server.py: SimpleResourcesServer, seed_session/verify routes,
request.session[SESSION_ID_KEY], BaseVerifyRequest/BaseVerifyResponse, ReverifyMode.UNSUPPORTED.

Each tool route is a typed POST endpoint so Gym's simple agent can call it. One Gym session == one live
episode; tool calls never re-seed; verify seals once and returns the sealed reward on repeats.

RUNTIME GATE PENDING: nemo_gym v0.6.0 requires Python >= 3.13.14 and is not on PyPI; install from the git tag.
NOTE: NeMo RL v0.7.0 vendors Gym submodule d67ad66, not v0.6.0 -> see docs/compatibility.md.
"""
from __future__ import annotations

import threading
from typing import Any, ClassVar, Optional

from fastapi import FastAPI, Request
from pydantic import BaseModel

from nemo_gym.base_resources_server import (  # type: ignore
    BaseResourcesServerConfig, BaseSeedSessionRequest, BaseSeedSessionResponse, BaseVerifyRequest,
    BaseVerifyResponse, ReverifyMode, SimpleResourcesServer)
from nemo_gym.server_utils import SESSION_ID_KEY  # type: ignore

from .episode_runner import GymEpisodeHost
from ..broker.tools_spec import TOOLS


class GroResourcesServerConfig(BaseResourcesServerConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.UNSUPPORTED
    gro_profile: str = "development"
    gro_case_set: str = "scenarios/splits/train.jsonl"


class GroSeedSessionRequest(BaseSeedSessionRequest):
    case_id: str


class GroSeedSessionResponse(BaseSeedSessionResponse):
    public_task: dict


class ToolArgs(BaseModel):
    model_config = {"extra": "allow"}


class GroResourcesServer(SimpleResourcesServer):
    config: GroResourcesServerConfig
    host: Optional[GymEpisodeHost] = None
    lock: Any = None

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()
        self.host = GymEpisodeHost(self.config.gro_profile, self.config.gro_case_set)
        self.lock = threading.Lock()
        for spec in TOOLS:
            app.post(f"/{spec.name}")(self._make_route(spec.name))
        return app

    def _make_route(self, name: str):
        async def route(request: Request, body: ToolArgs) -> dict:
            sid = request.session[SESSION_ID_KEY]
            return self.host.tool(sid, name, body.model_dump()).model_dump()
        route.__name__ = name
        return route

    async def seed_session(self, request: Request, body: GroSeedSessionRequest) -> GroSeedSessionResponse:
        sid = request.session[SESSION_ID_KEY]
        task = self.host.seed(sid, body.case_id)
        return GroSeedSessionResponse(public_task=task)

    async def verify(self, request: Request, body: BaseVerifyRequest) -> BaseVerifyResponse:
        sid = request.session[SESSION_ID_KEY]
        v = self.host.verify(sid)
        return BaseVerifyResponse(**body.model_dump(), reward=float(v["reward"]),
                                  failure_reason=None if v["valid_environment"] else "invalid_environment")


if __name__ == "__main__":
    GroResourcesServer.run_webserver()
