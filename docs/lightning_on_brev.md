# Nemotron 3.5 Lightning on Brev (H100) — setup, proof, benchmark

## What has been proven (2026-10-17, run `brev-2026-10-17-gro-policy`)
- **Served:** Lightning 30B-A3B BF16 on 1× H100 PCIe 80GB (Brev `scaleway_H100`, $3.96/hr) with vLLM v0.27.1. Weights 58.92 GiB; cold start ~2 min after download; 0 ERROR lines at startup.
- **Valid tool calls:** `gro model probe` step 2 — 1 valid / 0 invalid call (`get_workload_progress`), 0.75 s for a 4048-token prompt / 76 completion tokens. Reasoning lands in a separate `reasoning` field (`nemotron_v3` parser); `content` null.
- **Multi-turn recovery — SIMULATED broker only:** 22 tool calls, 1 invalid, recovered after an injected tool error. This shows the model can drive the tools; it is **not** evidence of real GPU recovery.
- Pending: adapter hot-reload, training step.

Raw artifacts: `runs/brev-2026-10-17-gro-policy/`.

## Exact vLLM configuration (`deploy/provision/brev/10_vllm_serve.sh plain`)
- Image: `vllm/vllm-openai:v0.27.1`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`, revision `a9904d24bcc1d289a1950fa9d2b978c47cf903b9`, served as `lightning-base`
- Flags: `--max-model-len 32768 --max-num-seqs 8 --gpu-memory-utilization 0.90 --enable-prefix-caching --async-scheduling --mamba-backend flashinfer --mamba-ssm-cache-dtype float16 --enable-mamba-cache-stochastic-rounding --mamba-cache-philox-rounds 5 --reasoning-parser nemotron_v3 --tool-call-parser qwen3_coder --enable-auto-tool-choice`
- Docker: `--gpus device=0 --ipc=host -p 8000:8000`, HF cache mounted from `~/hf-cache`.
- Known warning: no tuned MoE config for H100 PCIe (default used).

## Access setup (no secrets in this repo)
- **Hugging Face:** read token, model terms accepted. The token is supplied **only** as the `HF_TOKEN` environment variable of the one-off weight download process into `~/hf-cache`. It is never passed to docker, never written to disk on the box, never committed.
- **Brev:** `brev login --skip-browser --email <you>` → complete NVIDIA auth in a browser. Org selected automatically.
- **SSH:** Brev's proxy port was blocked from our build machine, so use direct SSH on port 22: `ssh -F ~/.brev/ssh_config -o Port=22 <name>-host`.
- **Teardown:** `brev delete <name>`; if that hangs, delete by instance ID (`brev ls` shows it).
- **Local secrets:** keep them in a `.env` file at repo root; `.env` is listed in `.gitignore`. Every commit is preceded by a secret scan (gho_/ghp_/hf_/sk-/private keys/bearer tokens, including `runs/` logs).

## Benchmark methodology (`scripts/bench_toolcall.py`)
- Target: the OpenAI-compatible endpoint above, unchanged config, with the project's real 21 tool schemas and the production system prompt.
- Prompt sizes ~1K / 4K / 8K / 16K tokens, padded with realistic incident evidence (events, logs, metrics, runbook excerpts). Each run uses a unique incident nonce so prefix caching cannot serve the whole prompt. ≥5 runs per size, 1 warmup discarded.
- Streaming; measured per run: TTFT (first token of any kind incl. reasoning), TTF-tool-call (first tool-call delta), total latency, output tokens/sec (completion tokens / time after first token), prompt tokens (server usage).
- Pass = ≥1 parsed tool call, name in the schema set, JSON args that parse and validate against that tool's schema, no malformed tool markup leaked in `content`.
- Concurrency: 8 parallel 4K requests (= `max-num-seqs`), aggregate output tokens/sec.
- Multi-turn: 10 conversations × ≥5 turns, realistic tool results fed back, one injected tool error per conversation; count valid vs malformed/missing tool calls per turn.

## Results
**Pending — coming in a follow-up commit** (1K/4K/8K/16K table, concurrency, multi-turn reliability, memory headroom).
