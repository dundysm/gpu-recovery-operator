# GPU Recovery Operator (`gro`)

An agent built on NVIDIA Nemotron 3.5 Lightning (30B-A3B) diagnoses and repairs broken GPU workloads on Kubernetes.
It works through a scoped tool broker, and an **independent verifier** decides whether real GPU work resumed.
The verifier checks exact numeric witnesses from fresh nonces, pod-UID binding and a throughput floor, so a status flag isn't enough.

> Status: CPU pipeline complete and tested in **simulation**. All GPU, cluster and training steps are *runtime gates
> pending*. See BUILD_STATUS.md. No GPU results are claimed.

## Quick start (CPU, simulated)
```bash
make venv && make test && make audit && make demo && make serve   # console at http://127.0.0.1:8080
```

## Brev bring-up (in order)
See `docs/brev_budget.md` for cost, and `deploy/provision/brev/` for scripts:
1. `00_host_check.sh`
2. `10_vllm_serve.sh plain`
3. `gro model probe --base-url http://localhost:8000/v1`
4. `kubectl apply -f 15_device_plugin_configs.yaml` (after k3s exists; see script 20)
5. `20_k3s_gpu_operator.sh`
6. `30_identities.sh`
7. `40_lab_deploy.sh`
8. `gro lab preflight --profile lab`

## Layout
`src/gro` (broker, verifier, control, agent, lab, evaluation, retrieval, gym, training) · `config/` · `workloads/` ·
`deploy/` · `training/` · `docs/` · `tests/`.

Pinned: vLLM v0.27.1, NeMo Gym v0.6.0, NeMo RL v0.7.0, GPU Operator v26.7.1 (`config/dependencies.lock.yaml`).
License: Apache-2.0. The model weights are under the NVIDIA Open Model License.

- [Lightning on Brev: setup, proof and tool-calling benchmark](docs/lightning_on_brev.md)
