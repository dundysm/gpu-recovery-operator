#!/usr/bin/env bash
# Mint separate kubeconfigs for broker / verifier service accounts (12h tokens). Admin uses the k3s admin config.
set -euo pipefail
cd "$(dirname "$0")/../../.."
export KUBECONFIG=${KUBECONFIG:-/etc/rancher/k3s/k3s.yaml}
mkdir -p ~/.gro
SERVER=$(kubectl config view --raw -o jsonpath='{.clusters[0].cluster.server}')
CA=$(kubectl config view --raw -o jsonpath='{.clusters[0].cluster.certificate-authority-data}')
for sa in gro-broker gro-verifier; do
  TOK=$(kubectl -n gro-system create token $sa --duration=12h)
  cat > ~/.gro/$sa.kubeconfig <<KC
apiVersion: v1
kind: Config
clusters: [{name: lab, cluster: {server: $SERVER, certificate-authority-data: $CA}}]
users: [{name: $sa, user: {token: $TOK}}]
contexts: [{name: $sa, context: {cluster: lab, user: $sa}}]
current-context: $sa
KC
  chmod 600 ~/.gro/$sa.kubeconfig
done
cp "$KUBECONFIG" ~/.gro/admin.kubeconfig && chmod 600 ~/.gro/admin.kubeconfig
echo "export GRO_KUBECONFIG=~/.gro/gro-broker.kubeconfig GRO_VERIFIER_KUBECONFIG=~/.gro/gro-verifier.kubeconfig GRO_ADMIN_KUBECONFIG=~/.gro/admin.kubeconfig"
