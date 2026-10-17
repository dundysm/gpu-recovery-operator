# Source on each Brev box: `source deploy/provision/brev/env.sh`
export VLLM_IMAGE=vllm/vllm-openai:v0.27.1
export GRO_MODEL=nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
export GRO_MODEL_REVISION=a9904d24bcc1d289a1950fa9d2b978c47cf903b9
export GRO_SERVED_NAME=lightning-base
export K3S_VERSION=v1.33.4+k3s1
export GPU_OPERATOR_VERSION=v26.7.1
export GRO_MAX_MODEL_LEN=${GRO_MAX_MODEL_LEN:-32768}
export GRO_MAX_NUM_SEQS=${GRO_MAX_NUM_SEQS:-8}
export GRO_GPU_MEM_UTIL=${GRO_GPU_MEM_UTIL:-0.90}
