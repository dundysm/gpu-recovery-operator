#!/usr/bin/env bash
# TRAINING BOX. Pinned NeMo RL v0.7.0 (+ its vendored Gym submodule) and our Gym environment.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd ~ && [ -d RL ] || git clone --recursive https://github.com/NVIDIA-NeMo/RL.git
cd RL && git fetch --tags && git checkout v0.7.0 && git submodule update --init --recursive
git rev-parse HEAD | tee "$ROOT/artifacts/brev/nemo-rl-sha.txt"
git -C 3rdparty/Gym-workspace/Gym rev-parse HEAD | tee "$ROOT/artifacts/brev/nemo-rl-vendored-gym-sha.txt"
command -v uv || curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv && uv sync --extra mcore --extra vllm   # extras per v0.7.0 pyproject
# install our resource server into the vendored Gym tree
DEST=3rdparty/Gym-workspace/Gym/resources_servers/gro_gpu_recovery
mkdir -p $DEST/configs $DEST/data
cp "$ROOT/src/gro/gym/resource_server.py" $DEST/app.py
cp "$ROOT/src/gro/gym/configs/gro_gpu_recovery.yaml" $DEST/configs/
echo "-e $ROOT" > $DEST/requirements.txt
(cd "$ROOT" && PYTHONPATH=src python -m gro.cli gym export --split train --out $HOME/RL/$DEST/data/train.jsonl \
   && PYTHONPATH=src python -m gro.cli gym export --split validation --out $HOME/RL/$DEST/data/validation.jsonl)
sed -i 's/^from \.episode_runner/from gro.gym.episode_runner/; s/^from \.\.broker/from gro.broker/' $DEST/app.py
ln -sfn ~/RL "$ROOT/training/configs/_rl"
echo "installed"
