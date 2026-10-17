#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd); cd ~/RL
uv run python examples/run_sft.py --config $ROOT/training/configs/sft_lightning_lora.yaml \
  data.train.data_path=$ROOT/artifacts/datasets/sft_train.jsonl data.validation.data_path=$ROOT/artifacts/datasets/sft_validation.jsonl \
  checkpointing.checkpoint_dir=$ROOT/artifacts/checkpoints/sft 2>&1 | tee $ROOT/artifacts/checkpoints/sft.log
