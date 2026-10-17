# Compatibility findings (verified by source inspection; runtime probes pending)

| Item | Finding | Impact / plan |
|---|---|---|
| vLLM v0.27.1 (6e448d0e) | Serves Lightning with `--reasoning-parser nemotron_v3 --tool-call-parser qwen3_coder --enable-auto-tool-choice`, per the model card. Runtime LoRA uses `/v1/load_lora_adapter` with `VLLM_ALLOW_RUNTIME_LORA_UPDATING=True`. | Runtime gate: `gro model probe`. |
| NeMo RL v0.7.0 | Pins **vllm==0.20.0** for in-trainer generation, not 0.27.1. | Training generation uses vLLM 0.20.0 inside NeMo RL. Serving and eval use 0.27.1. Whether 0.20.0 supports Lightning is **unknown**, and the training probe decides it. |
| NeMo RL v0.7.0 → Gym | Vendors Gym at commit d67ad66, which diverged from Gym v0.6.0. | The Gym server is written against the v0.6.0 interface. The probe must confirm the vendored commit exposes the same `SimpleResourcesServer`/`verify` contract. |
| NeMo RL v0.7.0 vs Lightning | The release predates Lightning (released 2026-08-11). The nanov3 recipe is used because the architecture is the same (NemotronH). | LoRA target modules must be checked on the real model. |
| Gym v0.6.0 | requires-python >=3.13.14 and isn't on PyPI. | Install from the git tag. |
| GPU Operator v26.7.1 | Device-plugin v0.20.1, toolkit v1.20.1, dcgm-exporter 4.x. The host driver is used (`driver.enabled=false`). | The device-plugin rename and dcgm label faults need lab qualification. |
| Collective workload | NCCL can't place 2 ranks on one GPU. | Needs ≥2 GPUs. `lab-single` drops collective cases. |
| U01 (Xid) | Can't be injected safely. | Simulation-only, excluded from physical eval. |
| G04 (evacuation) | No spare GPU node in the budget plan. | Not available. |
