#!/usr/bin/env bash
# Spec 12.2 steps 5 & 9: one tiny LoRA SFT step + one tiny GRPO step; records gradient norm / changed weights.
# Writes artifacts/train-probe/result.json consumed by `gro model probe`.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd); OUT=$ROOT/artifacts/train-probe; mkdir -p $OUT
cd ~/RL
uv run python examples/run_sft.py --config $ROOT/training/configs/sft_lightning_lora.yaml \
   sft.max_num_steps=2 checkpointing.checkpoint_dir=$OUT/sft-ckpt logger.log_dir=$OUT/sft-logs 2>&1 | tee $OUT/sft.log
uv run python examples/nemo_gym/run_grpo_nemo_gym.py --config $ROOT/training/configs/grpo_lightning_lora_gym.yaml \
   grpo.max_num_steps=1 grpo.num_prompts_per_step=1 grpo.num_generations_per_prompt=2 \
   checkpointing.checkpoint_dir=$OUT/grpo-ckpt logger.log_dir=$OUT/grpo-logs 2>&1 | tee $OUT/grpo.log
python3 $ROOT/training/scripts/summarize_probe.py $OUT > $OUT/result.json
cat $OUT/result.json
