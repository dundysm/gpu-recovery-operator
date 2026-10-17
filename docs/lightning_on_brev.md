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

## Results (2026-10-17, Brev `scaleway_H100` id a4lllqumb, unchanged plain config)
Raw data: `runs/bench-2026-10-17/` (results.json, bench.log, vllm.log). 6 runs per size + 1 discarded warmup; temperature 0.6; streaming.

**Note on sizes:** the 21 real tool schemas plus the system prompt are about 4.4K tokens on their own, so a true 1K-token prompt can't be built with the real tools.
Table A labels the *padding* target, and its actual prompt tokens are larger. Table B calibrates the padding so the *total* prompt hits the target.

**A. Padding target (evidence context only)**

| target size | prompt tok (median) | TTFT p50 / p90 (s) | TTF-tool-call p50 / p90 (s) | total p50 / p90 (s) | out tok/s p50 | pass |
|---|---|---|---|---|---|---|
| 1K | 5900 | 0.105 / 0.109 | 0.675 / 0.708 | 0.765 / 0.798 | 192.001 | 6/6 |
| 4K | 10335 | 0.187 / 0.187 | 0.808 / 0.939 | 0.897 / 1.028 | 191.280 | 6/6 |
| 8K | 16244 | 0.353 / 0.354 | 0.950 / 1.689 | 1.040 / 1.779 | 191.211 | 6/6 |
| 16K | 28252 | 0.741 / 1.150 | 1.171 / 1.864 | 1.261 / 1.955 | 191.342 | 6/6 |

**B. Total-prompt target (schemas + system + context)**

| total prompt target | prompt tok (median) | TTFT p50 / p90 (s) | TTF-tool-call p50 / p90 (s) | total p50 / p90 (s) | out tok/s p50 | pass |
|---|---|---|---|---|---|---|
| 6K | 6001 | 0.105 / 0.109 | 0.714 / 1.152 | 0.803 / 1.241 | 191.7 | 6/6 |
| 8K | 7972 | 0.137 / 0.141 | 0.674 / 1.200 | 0.764 / 1.290 | 191.1 | 6/6 |
| 16K | 15917 | 0.350 / 0.351 | 1.657 / 1.755 | 1.748 / 1.846 | 190.3 | 6/6 |

TTFT counts the first streamed token of any kind, including reasoning. TTF-tool-call is when the first tool-call delta appears; the model reasons briefly (~80 output tokens) first.
Tokens/sec is per request, completion tokens divided by the time after the first token.

**Concurrency** (8 × 4K-padding requests in parallel, about 10.3K prompt tokens each): wall time 4.01 s, aggregate 266.9 output tok/s, 82.7K prompt tokens prefilled, median per-request latency 2.73 s, 8/8 pass.

**Multi-turn reliability** (against fake tool results, not a cluster): 10 conversations × 6 turns, one injected `BACKEND_TIMEOUT` tool error per conversation. **60/60 turns produced a valid, schema-checked tool call. 0 missing, 0 malformed.**

**Errors:** none. 0 ERROR lines in the vLLM log, and every request returned 200.

**Memory / another model size:** under load, nvidia-smi showed 72,096 / 81,559 MiB used. vLLM reports 60.38 GiB for weights plus non-torch memory, 9.26 GiB of KV cache (317,284 tokens, 9.68× concurrency at 32K), and gpu-memory-utilization 0.90.
That leaves about 9 GiB unclaimed, so there's no room to co-host a second model without changing the config, which was out of scope.
NVIDIA publishes no FP8 Lightning checkpoint, only BF16, NVFP4, NVFP4-DSpark and NVFP4-DFlash. NVFP4 needs Blackwell FP4 tensor cores, so it was skipped on H100.
