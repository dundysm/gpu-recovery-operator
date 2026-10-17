# BUILD_STATUS

Legend: **CPU-tested** = covered by `make test` on the simulated development profile. **Runtime gate pending** = needs a GPU or cluster and has not been run. No GPU, cluster, or training results exist yet.

| Area | Status | How to close the gate |
|---|---|---|
| Configs, profiles, inventory (cap 33B, total 30B) | CPU-tested | — |
| Dependency lock + provenance audit | CPU-tested (dev pass; release mode fails until image digests are resolved) | Resolve the `RESOLVE_*` digests on Brev |
| Broker (20 tools, scope, fencing, idempotent ledger, OUTCOME_UNKNOWN) | CPU-tested | — |
| Verifier (exact witnesses, pod-UID binding, stability, floor) | CPU-tested against the simulated channel | Lab: `gro lab preflight`, then a qualification run |
| Workloads (cuda_progress, collective_progress) | Math cross-checked on CPU. **CUDA/NCCL execution: runtime gate pending** | `deploy/provision/brev/40_lab_deploy.sh` |
| Fault recipes (13) | All `lab_status: unqualified`. **Runtime gate pending** | `gro lab qualify --profile lab` |
| KubeBackend (kubectl) | Not executed. **Runtime gate pending** | lab profile episodes |
| Lightning serving + tool calling | **Runtime gate pending** | `10_vllm_serve.sh plain`; `gro model probe --base-url http://localhost:8000/v1` |
| Agent loop (ModelPolicy) | CPU-tested with a mock OpenAI transport | Real run in phase 2 |
| BM25 retrieval (560 docs, snapshot 3d00e6e7…) | CPU-tested | — |
| Gym resources server | Host lifecycle CPU-tested. Import of real `nemo_gym` **pending** (needs Py ≥3.13.14 + git install) | `training/scripts/install_nemo_rl.sh` |
| SFT / GRPO configs | Written. **Never run** | `training/scripts/probe_train_step.sh`, then `sft.sh` / `grpo.sh` |
| Evaluation runner, baselines, paired bootstrap, report | CPU-tested (dev eval: 45 episodes, SIMULATED) | Phase 2/4 on lab |
| Control API + console UI | CPU-tested (TestClient) | — |
| Helm chart, Dockerfile | Written, not installed or built | `helm template deploy/helm/gpu-recovery-operator` |

## Known honest result
In simulation the `fixed_runbook` baseline gets 100% recovery, because simulated log lines name the fault directly.
The simulation shows only that the pipeline works. Any model-vs-runbook headroom has to be shown on the physical lab.

## Deviations from spec
- The UI is a single static HTML page (`ui/index.html`), not React, to save time.
- `lab-single` profile is added for 1-GPU lab boxes. It has no collective cases.
- U01 is simulation-only and G04 is not available (see docs/compatibility.md).
