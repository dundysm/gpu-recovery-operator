#!/usr/bin/env bash
# Requires: lab reachable from training box (GRO_* kubeconfigs), case data exported, probe_train_step passed.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd); cd ~/RL
uv run python examples/nemo_gym/run_grpo_nemo_gym.py --config $ROOT/training/configs/grpo_lightning_lora_gym.yaml \
  data.train.data_path=$ROOT/artifacts/gym/train.jsonl data.validation.data_path=$ROOT/artifacts/gym/validation.jsonl \
  checkpointing.checkpoint_dir=$ROOT/artifacts/checkpoints/grpo 2>&1 | tee $ROOT/artifacts/checkpoints/grpo.log
