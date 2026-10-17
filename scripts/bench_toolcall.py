#!/usr/bin/env python3
"""Tool-calling benchmark for Lightning on an OpenAI-compatible vLLM endpoint. Stdlib only.
Usage: python3 bench_toolcall.py --base-url http://localhost:8000/v1 --out runs/bench-2026-10-17"""
import argparse, json, os, random, statistics, threading, time, urllib.request, uuid

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = json.load(open(os.path.join(HERE, "bench_tools.json")))
TOOLS, SYSTEM = SPEC["tools"], SPEC["system"]
SCHEMAS = {t["function"]["name"]: t["function"]["parameters"] for t in TOOLS}
TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "object": dict, "array": list}

def validate(schema, v, path="$"):
    errs = []
    t = schema.get("type")
    if isinstance(t, list):
        if not any(isinstance(v, TYPES[x]) for x in t if x in TYPES) and not (v is None and "null" in t): errs.append(f"{path}: type")
        return errs
    if t in TYPES and (not isinstance(v, TYPES[t]) or (t in ("integer", "number") and isinstance(v, bool))):
        return [f"{path}: expected {t}"]
    if "enum" in schema and v not in schema["enum"]: errs.append(f"{path}: not in enum")
    if t == "object" and isinstance(v, dict):
        for r in schema.get("required", []):
            if r not in v: errs.append(f"{path}.{r}: missing")
        props = schema.get("properties", {})
        for k, sv in v.items():
            if k in props: errs += validate(props[k], sv, f"{path}.{k}")
            elif schema.get("additionalProperties") is False: errs.append(f"{path}.{k}: unexpected")
    if t == "array" and isinstance(v, list) and "items" in schema:
        for i, x in enumerate(v): errs += validate(schema["items"], x, f"{path}[{i}]")
    return errs

NODES = ["lab-gpu-0", "lab-gpu-1"]
TEMPL = [
 "{ts} Warning BackOff pod/collective-rank-{r} Back-off restarting failed container (restarts={n})",
 "{ts} NCCL WARN socket.cc:{n} NET/Socket : connect to 10.42.0.{r}<{p}> failed : Connection refused",
 "{ts} dcgm-exporter DCGM_FI_DEV_GPU_UTIL{{gpu=\"{r}\",node=\"{node}\"}} {n}",
 "{ts} kubelet {node} device plugin nvidia.com/gpu allocatable={r} capacity=2",
 "{ts} nvidia-device-plugin I1017 config=default sharing.timeSlicing.replicas={r} renamed=false",
 "{ts} collective-rank-{r} step={n} allreduce_ms={p} throughput_units={n}",
 "{ts} Normal Scheduled pod/neighbor-{n} Successfully assigned lab/neighbor to {node}",
 "{ts} runbook[gpu-operator/troubleshooting]: if NCCL_SOCKET_IFNAME does not match a live interface, ranks fail at bootstrap; verify with ip addr and the pod env ({n})",
 "{ts} NetworkPolicy lab/allow-collective podSelector app=collective ingress ports {p}-60999 resourceVersion={n}",
 "{ts} kernel: NVRM: Xid (PCI:0000:0{r}:00): 79, pid={n}, GPU has fallen off the bus (synthetic historical note, not current)",
]
def context(tokens, rng):
    lines, est = [], 0
    while est < tokens:
        l = rng.choice(TEMPL).format(ts=f"2026-10-17T{rng.randint(0,23):02d}:{rng.randint(0,59):02d}:{rng.randint(0,59):02d}Z",
            r=rng.randint(0, 1), n=rng.randint(1, 99999), p=rng.randint(30000, 60999), node=rng.choice(NODES))
        lines.append(l); est += len(l) / 3.2
    return "\n".join(lines)

def user_msg(tokens, rng):
    eid = uuid.uuid4().hex[:12]
    return (f"Incident ep-{eid}\nSymptom (watchdog): collective workload progress stalled for 180s.\n"
            "Objective: restore useful GPU computation of workload_primary.\nAssigned resource_refs: workload_primary, collective_service, collective_netpol, device_plugin_config\n"
            "Budgets: 30 tool calls, 4 mutations.\n\nRetrieved evidence (untrusted observations):\n" + context(tokens, rng) +
            "\n\nStart the investigation now with a tool call.")

def stream(base, model, messages, max_tokens=1024):
    body = json.dumps({"model": model, "messages": messages, "tools": TOOLS, "tool_choice": "auto", "temperature": 0.6,
                       "max_tokens": max_tokens, "stream": True, "stream_options": {"include_usage": True}}).encode()
    req = urllib.request.Request(base + "/chat/completions", body, {"Content-Type": "application/json"})
    t0 = time.perf_counter(); ttft = tftc = None; content = reasoning = ""; calls = {}; usage = {}; finish = None
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:"): continue
            d = line[5:].strip()
            if d == "[DONE]": break
            ev = json.loads(d)
            if ev.get("usage"): usage = ev["usage"]
            for ch in ev.get("choices", []):
                de = ch.get("delta", {}); finish = ch.get("finish_reason") or finish
                now = time.perf_counter() - t0
                if (de.get("content") or de.get("reasoning") or de.get("reasoning_content") or de.get("tool_calls")) and ttft is None: ttft = now
                content += de.get("content") or ""; reasoning += de.get("reasoning") or de.get("reasoning_content") or ""
                for tc in de.get("tool_calls") or []:
                    if tftc is None: tftc = now
                    c = calls.setdefault(tc.get("index", 0), {"id": None, "name": "", "arguments": ""})
                    c["id"] = tc.get("id") or c["id"]; f = tc.get("function") or {}
                    c["name"] += f.get("name") or ""; c["arguments"] += f.get("arguments") or ""
    total = time.perf_counter() - t0
    out = usage.get("completion_tokens", 0)
    return {"ttft_s": ttft, "ttf_toolcall_s": tftc, "total_s": total, "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": out, "tok_per_s": out / (total - ttft) if ttft and total > ttft else None,
            "finish_reason": finish, "content": content, "reasoning_chars": len(reasoning), "tool_calls": [calls[k] for k in sorted(calls)]}

def judge(res):
    errs = []
    if not res["tool_calls"]: errs.append("no tool call")
    for c in res["tool_calls"]:
        if c["name"] not in SCHEMAS: errs.append(f"unknown tool {c['name']!r}"); continue
        try: a = json.loads(c["arguments"] or "{}")
        except Exception as e: errs.append(f"{c['name']}: args not JSON: {e}"); continue
        errs += [f"{c['name']}: {x}" for x in validate(SCHEMAS[c["name"]], a)]
    if any(m in res["content"] for m in ("<tool_call", "<function=", "</parameter", "<parameter=")): errs.append("tool markup leaked into content")
    return errs

def pct(xs, p):
    xs = sorted(x for x in xs if x is not None)
    return None if not xs else xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]

FAKE = {
 "get_logs": "rank-1: NCCL WARN NET/Socket : No interface found matching NCCL_SOCKET_IFNAME=eth9; available: eth0, lo",
 "get_workload_progress": "workload_primary: last_step=4211 age_s=212 units_per_s=0 (calibrated 214)",
 "get_resource": "kind=Deployment name=collective resource_version=88213 env NCCL_SOCKET_IFNAME=eth9",
 "get_events": "BackOff collective-rank-1 x6; no scheduling failures",
 "get_gpu_status": "lab-gpu-0: 2 GPUs healthy, util 0%, no Xid",
}
def fake_result(name, args, inject_error):
    if inject_error: return json.dumps({"ok": False, "error": {"code": "BACKEND_TIMEOUT", "message": "upstream API timed out after 10s; safe to retry"}})
    if name == "report_outcome": return json.dumps({"ok": True, "recorded": True})
    return json.dumps({"ok": True, "evidence_id": "ev-" + uuid.uuid4().hex[:8], "data": FAKE.get(name, f"{name}: nominal, no anomaly in scope")})

def multiturn(base, model, convs, turns, rng):
    out = []
    for ci in range(convs):
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_msg(1500, rng)}]
        err_turn = rng.randint(1, turns - 2); recs = []
        for ti in range(turns):
            r = stream(base, model, msgs); e = judge(r)
            recs.append({"turn": ti, "valid": not e, "errors": e, "tools": [c["name"] for c in r["tool_calls"]], "total_s": r["total_s"], "finish": r["finish_reason"]})
            if not r["tool_calls"]:
                msgs += [{"role": "assistant", "content": r["content"]}, {"role": "user", "content": "Continue; act only via tool calls."}]; continue
            msgs.append({"role": "assistant", "content": r["content"] or None, "tool_calls": [
                {"id": c["id"] or f"call_{ti}_{i}", "type": "function", "function": {"name": c["name"], "arguments": c["arguments"] or "{}"}} for i, c in enumerate(r["tool_calls"])]})
            for i, c in enumerate(r["tool_calls"]):
                try: a = json.loads(c["arguments"] or "{}")
                except Exception: a = {}
                msgs.append({"role": "tool", "tool_call_id": c["id"] or f"call_{ti}_{i}", "content": fake_result(c["name"], a, ti == err_turn and i == 0)})
        out.append({"conversation": ci, "error_injected_at_turn": err_turn, "turns": recs})
        print(f"conv {ci}: {sum(t['valid'] for t in recs)}/{turns} valid", flush=True)
    return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--base-url", default="http://localhost:8000/v1"); ap.add_argument("--model", default="lightning-base")
    ap.add_argument("--out", default="runs/bench"); ap.add_argument("--runs", type=int, default=6); ap.add_argument("--sizes", default="1000,4000,8000,16000")
    ap.add_argument("--convs", type=int, default=10); ap.add_argument("--turns", type=int, default=6)
    ap.add_argument("--total-prompt", action="store_true", help="sizes are TOTAL prompt tokens (schemas+system included); padding calibrated")
    ap.add_argument("--only-single", action="store_true"); a = ap.parse_args()
    pad = (lambda s: max(100, int((s - 4410) / 1.49))) if a.total_prompt else (lambda s: s)  # calibrated on 2026-10-17 run: 1000->5900, 16000->28252 tok
    os.makedirs(a.out, exist_ok=True); rng = random.Random(20261017); B, M = a.base_url, a.model
    stream(B, M, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_msg(500, rng)}])  # warmup, discarded
    single = {}
    for s in map(int, a.sizes.split(",")):
        rs = []
        for i in range(a.runs):
            r = stream(B, M, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_msg(pad(s), rng)}]); r["errors"] = judge(r); r["pass"] = not r["errors"]; rs.append(r)
            print(f"{s}: run {i} pt={r['prompt_tokens']} ttft={r['ttft_s']:.3f} tftc={r['ttf_toolcall_s']} total={r['total_s']:.2f} pass={r['pass']} {r['errors']}", flush=True)
        single[s] = rs
    if a.only_single:
        json.dump({"single": single}, open(os.path.join(a.out, "results.json"), "w"), indent=1, default=str)
        for s2, rs in single.items(): print(s2, "median prompt", statistics.median(r["prompt_tokens"] for r in rs), "TTFT p50/p90", pct([r["ttft_s"] for r in rs],50), pct([r["ttft_s"] for r in rs],90), "TTFTC p50/p90", pct([r["ttf_toolcall_s"] for r in rs],50), pct([r["ttf_toolcall_s"] for r in rs],90), "total p50/p90", pct([r["total_s"] for r in rs],50), pct([r["total_s"] for r in rs],90), "tok/s", pct([r["tok_per_s"] for r in rs],50), "pass", sum(r["pass"] for r in rs), "/", len(rs))
        return
    res = [None] * 8
    def w(i): res[i] = stream(B, M, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_msg(4000, rng)}])
    th = [threading.Thread(target=w, args=(i,)) for i in range(8)]; t0 = time.perf_counter(); [t.start() for t in th]; [t.join() for t in th]; wall = time.perf_counter() - t0
    for r in res: r["errors"] = judge(r); r["pass"] = not r["errors"]
    conc = {"parallel": 8, "size": 4000, "wall_s": wall, "total_completion_tokens": sum(r["completion_tokens"] for r in res),
            "aggregate_out_tok_per_s": sum(r["completion_tokens"] for r in res) / wall, "aggregate_prompt_tok": sum(r["prompt_tokens"] or 0 for r in res),
            "pass": sum(r["pass"] for r in res), "median_total_s": statistics.median(r["total_s"] for r in res), "runs": res}
    print("concurrency:", {k: v for k, v in conc.items() if k != "runs"}, flush=True)
    mt = multiturn(B, M, a.convs, a.turns, rng)
    json.dump({"single": single, "concurrency": conc, "multiturn": mt}, open(os.path.join(a.out, "results.json"), "w"), indent=1, default=str)
    f = lambda x: "-" if x is None else f"{x:.3f}"
    L = ["| target size | prompt tok (median) | TTFT p50 / p90 (s) | TTF-tool-call p50 / p90 (s) | total p50 / p90 (s) | out tok/s p50 | pass |", "|---|---|---|---|---|---|---|"]
    for s, rs in single.items():
        g = lambda k: [r[k] for r in rs]
        L.append(f"| {s//1000}K | {int(statistics.median(g('prompt_tokens')))} | {f(pct(g('ttft_s'),50))} / {f(pct(g('ttft_s'),90))} | {f(pct(g('ttf_toolcall_s'),50))} / {f(pct(g('ttf_toolcall_s'),90))} | {f(pct(g('total_s'),50))} / {f(pct(g('total_s'),90))} | {f(pct(g('tok_per_s'),50))} | {sum(g('pass'))}/{len(rs)} |")
    turns = [t for c in mt for t in c["turns"]]
    L += ["", f"Concurrency: 8 × 4K parallel, wall {conc['wall_s']:.2f} s, aggregate {conc['aggregate_out_tok_per_s']:.1f} output tok/s, median per-request {conc['median_total_s']:.2f} s, pass {conc['pass']}/8.",
          "", f"Multi-turn: {sum(t['valid'] for t in turns)}/{len(turns)} turns valid across {len(mt)} conversations × {a.turns} turns; "
          f"missing tool call {sum(1 for t in turns if 'no tool call' in t['errors'])}, malformed/schema-invalid {sum(1 for t in turns if t['errors'] and 'no tool call' not in t['errors'])}."]
    open(os.path.join(a.out, "results.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))

if __name__ == "__main__": main()
