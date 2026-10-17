#!/usr/bin/env bash
# POLICY BOX (1x H100 80GB). Serves Lightning BF16 with the model-card tool-calling flags (vLLM v0.27.1).
# Usage: HF_TOKEN=... ./10_vllm_serve.sh [plain|lora]
# Deviations from the card's 1xH100 recipe (recorded): --max-model-len 32768 and --max-num-seqs 8 (spec 12.1: size from
# measurement, not a 1M context); no speculative decoding (inventory). 'lora' mode adds runtime LoRA loading.
set -euo pipefail
source "$(dirname "$0")/env.sh"
MODE=${1:-plain}
EXTRA=()
ENVS=()
# Prefer pre-downloading weights into ~/hf-cache (token only in that process env); then no token reaches docker config.
[[ -n "${HF_TOKEN:-}" ]] && ENVS+=(-e HF_TOKEN)
if [[ "$MODE" == lora ]]; then
  EXTRA+=(--enable-lora --max-lora-rank 16 --max-loras 2)
  ENVS+=(-e VLLM_ALLOW_RUNTIME_LORA_UPDATING=True)
fi
mkdir -p "$HOME/hf-cache" "$HOME/gro-adapters"
docker rm -f gro-vllm 2>/dev/null || true
docker run -d --name gro-vllm --gpus '"device=0"' --ipc=host -p 8000:8000 \
  -v "$HOME/hf-cache:/root/.cache/huggingface" -v "$HOME/gro-adapters:/adapters:ro" \
  "${ENVS[@]}" "$VLLM_IMAGE" \
  --model "$GRO_MODEL" --revision "$GRO_MODEL_REVISION" --served-model-name "$GRO_SERVED_NAME" \
  --max-model-len "$GRO_MAX_MODEL_LEN" --max-num-seqs "$GRO_MAX_NUM_SEQS" --gpu-memory-utilization "$GRO_GPU_MEM_UTIL" \
  --enable-prefix-caching --async-scheduling \
  --mamba-backend flashinfer --mamba-ssm-cache-dtype float16 \
  --enable-mamba-cache-stochastic-rounding --mamba-cache-philox-rounds 5 \
  --reasoning-parser nemotron_v3 --tool-call-parser qwen3_coder --enable-auto-tool-choice \
  "${EXTRA[@]}"
mkdir -p artifacts/brev
docker inspect gro-vllm --format '{{json .Config.Cmd}} {{.Image}}' > artifacts/brev/vllm-effective-cmd.json
echo "waiting for /v1/models (first start downloads ~60GB)..."
for i in $(seq 1 180); do curl -sf localhost:8000/v1/models >/dev/null && { echo ready; curl -s localhost:8000/v1/models; exit 0; }; sleep 10; done
echo "vLLM not ready; see: docker logs gro-vllm | tail -100"; exit 1
