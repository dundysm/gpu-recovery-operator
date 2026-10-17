"""OpenAI-compatible chat client for vLLM (v0.27.1 served with --enable-auto-tool-choice
--tool-call-parser qwen3_coder --reasoning-parser nemotron_v3)."""
from __future__ import annotations

import os
import time
from typing import Any, Optional

import httpx


class ModelUnavailable(Exception):
    pass


class ChatClient:
    def __init__(self, base_url: Optional[str] = None, model: str = "", api_key: Optional[str] = None,
                 timeout: float = 120.0, retries: int = 3, transport: Optional[httpx.BaseTransport] = None):
        self.base = (base_url or os.environ.get("GRO_POLICY_BASE_URL", "")).rstrip("/")
        if not self.base:
            raise ModelUnavailable("GRO_POLICY_BASE_URL not set")
        self.model = model or os.environ.get("GRO_POLICY_MODEL", "")
        self.key = api_key or os.environ.get("GRO_POLICY_API_KEY", "EMPTY")
        self.http = httpx.Client(timeout=timeout, transport=transport)
        self.retries = retries

    def models(self) -> list[str]:
        r = self.http.get(f"{self.base}/models", headers={"Authorization": f"Bearer {self.key}"})
        r.raise_for_status()
        return [m["id"] for m in r.json()["data"]]

    def chat(self, messages: list[dict], tools: list[dict], temperature: float = 0.8, max_tokens: int = 2048,
             seed: Optional[int] = None, logprobs: bool = False, extra: Optional[dict] = None) -> dict:
        body: dict[str, Any] = {"model": self.model, "messages": messages, "tools": tools, "tool_choice": "auto",
                                "temperature": temperature, "max_tokens": max_tokens}
        if seed is not None:
            body["seed"] = seed
        if logprobs:
            body["logprobs"] = True
        if extra:
            body.update(extra)
        last = None
        for i in range(self.retries):
            try:
                r = self.http.post(f"{self.base}/chat/completions", json=body, headers={"Authorization": f"Bearer {self.key}"})
                if r.status_code >= 500:
                    raise httpx.HTTPStatusError("server error", request=r.request, response=r)
                r.raise_for_status()
                return r.json()
            except (httpx.TransportError, httpx.HTTPStatusError) as e:
                last = e
                time.sleep(min(8, 2 ** i))
        raise ModelUnavailable(str(last))
