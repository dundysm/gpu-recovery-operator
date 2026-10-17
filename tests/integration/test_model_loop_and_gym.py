"""ModelPolicy against a mock OpenAI-compatible server (exercises tool-call parsing, malformed-call recovery);
Gym session host lifecycle (seed -> tools -> verify idempotent, session isolation)."""
import json
import httpx
from gro.agent.loop import ModelPolicy
from gro.agent.model_client import ChatClient


def mock_transport(script):
    turns = iter(script)

    def handler(req: httpx.Request):
        body = json.loads(req.content)
        assert body["tools"] and body["tool_choice"] == "auto"
        calls = next(turns)
        msg = {"role": "assistant", "content": ""}
        if calls:
            msg["tool_calls"] = [{"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": a}} for i, (n, a) in enumerate(calls)]
        return httpx.Response(200, json={"choices": [{"message": msg, "finish_reason": "tool_calls"}], "usage": {"completion_tokens": 20}})
    return httpx.MockTransport(handler)


def test_model_policy_malformed_then_corrected(dev, cases):
    p, env, repo, orch = dev
    script = [
        [("get_resource", "{}")],                                           # missing required arg -> INVALID_ARGUMENT
        [("get_resource", '{"resource_ref": "workload_primary"}')],
        [("report_outcome", '{"outcome": "escalated", "summary": "need help"}')],
    ]
    client = ChatClient("http://mock/v1", "m", transport=mock_transport(script))
    v = orch.run(cases["dev-n01-a"], ModelPolicy(client, temperature=0), "mock", "mock")
    assert v["invalid_tool_calls"] == 1 and v["tool_calls"] == 3 and v["reported_outcome"] == "escalated"
    assert v["outcome"] == "unrecovered"


def test_gym_host_seed_tools_verify(tmp_path, monkeypatch):
    from gro.gym.episode_runner import GymEpisodeHost
    import gro.config as C
    prof = C.load_profile("development")
    monkeypatch.setattr(prof.control, "database_path", str(tmp_path / "g.sqlite"))
    monkeypatch.setattr(prof.control, "artifact_root", str(tmp_path / "art"))
    monkeypatch.setattr("gro.gym.episode_runner.load_profile", lambda name: prof)
    host = GymEpisodeHost("development", "scenarios/splits/smoke.jsonl")
    cid = next(iter(host.cases))
    task = host.seed("s1", cid)
    assert "episode_id" in task and host.seed("s1", cid) == task           # no re-seed
    assert not host.tool("s2", "list_scope_resources", {}).ok                 # other session: no access
    assert host.tool("s1", "list_scope_resources", {}).ok
    v1 = host.verify("s1"); v2 = host.verify("s1")
    assert v1 == v2 and v1["valid_environment"]
