#!/usr/bin/env bash
# LAB BOX (>=2 GPUs for the collective workload; GPUs here are NOT used by vLLM).
# Installs pinned k3s (embedded kube-router NetworkPolicy controller ON) + GPU Operator v26.7.1 using the
# host driver (Brev images ship one; driver.enabled=false avoids duplicate driver ownership, spec M2.3).
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh
curl -sfL https://get.k3s.io | INSTALL_K3S_VERSION="$K3S_VERSION" sh -s - --write-kubeconfig-mode 644
export KUBECONFIG=/etc/rancher/k3s/k3s.yaml
mkdir -p ~/.kube && cp $KUBECONFIG ~/.kube/config
until kubectl get nodes >/dev/null 2>&1; do sleep 3; done
# device-plugin config map must exist before the operator renders the device plugin
kubectl create ns gpu-operator --dry-run=client -o yaml | kubectl apply -f -
kubectl apply -f 15_device_plugin_configs.yaml
command -v helm >/dev/null || curl -fsSL https://raw.githubusercontent.com/helm/helm/main/scripts/get-helm-3 | bash
helm repo add nvidia https://helm.ngc.nvidia.com/nvidia && helm repo update
helm upgrade --install gpu-operator nvidia/gpu-operator --version "$GPU_OPERATOR_VERSION" -n gpu-operator --create-namespace \
  --set driver.enabled=false \
  --set toolkit.env[0].name=CONTAINERD_CONFIG --set toolkit.env[0].value=/var/lib/rancher/k3s/agent/etc/containerd/config.toml \
  --set toolkit.env[1].name=CONTAINERD_SOCKET --set toolkit.env[1].value=/run/k3s/containerd/containerd.sock \
  --set toolkit.env[2].name=RUNTIME_CONFIG_SOURCE --set toolkit.env[2].value="file=/var/lib/rancher/k3s/agent/etc/containerd/config.toml" \
  --set devicePlugin.config.name=gro-device-plugin-configs --set devicePlugin.config.default=default \
  --wait --timeout 15m
NODE=$(kubectl get nodes -o jsonpath='{.items[0].metadata.name}')
kubectl label node "$NODE" gro.lab/gpu=true --overwrite
echo "waiting for nvidia.com/gpu allocatable..."
for i in $(seq 1 60); do A=$(kubectl get node "$NODE" -o jsonpath='{.status.allocatable.nvidia\.com/gpu}'); [[ -n "$A" && "$A" != 0 ]] && break; sleep 10; done
kubectl get node "$NODE" -o jsonpath='{.status.allocatable}'; echo
helm get values gpu-operator -n gpu-operator -a > ../../../artifacts/brev/gpu-operator-values.yaml 2>/dev/null || true
echo "NODE=$NODE  (put this into config/profiles/lab-single.yaml registered_nodes.target_a)"
