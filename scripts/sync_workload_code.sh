#!/usr/bin/env bash
# kustomize refuses files outside its root; copy workload sources next to the kustomization.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p deploy/kubernetes/lab/code
cp workloads/common.py deploy/kubernetes/lab/code/common.py
cp workloads/cuda_progress/worker.py deploy/kubernetes/lab/code/cuda_worker.py
cp workloads/collective_progress/worker.py deploy/kubernetes/lab/code/collective_worker.py
echo synced
