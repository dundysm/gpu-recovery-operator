#!/usr/bin/env bash
# Record host facts (GPU, driver, CUDA, docker/toolkit) into artifacts/brev/host-<hostname>.txt
set -uo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p artifacts/brev; out=artifacts/brev/host-$(hostname).txt
{ date -u; uname -a; nvidia-smi; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
  docker --version; nvidia-ctk --version 2>/dev/null || echo "nvidia-ctk missing"; df -h /; free -g; ip -br addr; } 2>&1 | tee "$out"
echo "wrote $out"
