"""Single-model agent loop (spec 12.4). The harness enforces budgets but never picks repairs."""
from __future__ import annotations

import json
import time
from typing import Any, Callable

from ..broker.tools_spec import openai_tools
from .context import format_tool_result
from .model_client import ChatClient
from .prompts import SYSTEM_PROMPT, user_prompt


class ModelPolicy:
    kind = "model"

    def __init__(self, client: ChatClient, temperature: float = 0.8, max_turns: int = 40, max_tokens_episode: int = 24000,
                 seed: int | None = None, logprobs: bool = False):
        self.client, self.temperature, self.max_turns = client, temperature, max_turns
        self.max_tokens_episode, self.seed, self.logprobs = max_tokens_episode, seed, logprobs

    def run(self, task, call: Callable[[str, Any], Any]) -> dict:
        tools = openai_tools()
        msgs: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_prompt(task)}]
        raw_turns: list[dict] = []
        tokens = 0
        nudged = False
        for turn in range(self.max_turns):
            t0 = time.monotonic()
            resp = self.client.chat(msgs, tools, self.temperature, seed=None if self.seed is None else self.seed + turn,
                                    logprobs=self.logprobs)
            choice = resp["choices"][0]
            m = choice["message"]
            tokens += resp.get("usage", {}).get("completion_tokens", 0)
            raw_turns.append({"latency_s": round(time.monotonic() - t0, 3), "message": m, "usage": resp.get("usage"),
                              "logprobs": choice.get("logprobs"), "finish_reason": choice.get("finish_reason")})
            amsg = {"role": "assistant", "content": m.get("content") or ""}
            if m.get("tool_calls"):
                amsg["tool_calls"] = m["tool_calls"]
            msgs.append(amsg)
            if tokens > self.max_tokens_episode:
                raise TimeoutError("assistant token budget")
            if not m.get("tool_calls"):
                if nudged:
                    break
                nudged = True
                msgs.append({"role": "user", "content": "No tool call was parsed. Continue using tools, and finish with report_outcome."})
                continue
            done = False
            for tc in m["tool_calls"]:
                name = tc["function"]["name"]
                try:
                    args = json.loads(tc["function"].get("arguments") or "{}")
                except json.JSONDecodeError as e:
                    args = {"__unparseable__": str(e)}
                res = call(name, args)
                msgs.append({"role": "tool", "tool_call_id": tc.get("id", ""), "content": format_tool_result(res)})
                if name == "report_outcome" and res.ok:
                    done = True
            if done:
                break
        return {"messages": msgs, "raw_turns": raw_turns, "completion_tokens": tokens}
