#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export KUBECONFIG=${GRO_ADMIN_KUBECONFIG:-/etc/rancher/k3s/k3s.yaml}
scripts/sync_workload_code.sh
kubectl apply -k deploy/kubernetes/lab
kubectl -n gro-workloads rollout status statefulset/gro-collective --timeout=600s   # first pull of the pytorch image takes minutes
kubectl -n gro-neighbor rollout status deployment/gro-neighbor --timeout=600s
kubectl -n gro-workloads get pods -o wide; kubectl -n gro-neighbor get pods -o wide
