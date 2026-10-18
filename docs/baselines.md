# Baselines

All baselines run through the same broker as the model, see the public tools and do not see recipe ids, parameters or ground truth. Code: `src/gro/evaluation/baselines.py`.

| Baseline | What it does |
|---|---|
| `no_intervention` | Nothing. |
| `restart_only` | Restarts the workload once, reports recovered. |
| `fixed_runbook` | The original published runbook. Reads workload, events and `get_logs tail=20`, matches strings, one fix per round, 3 rounds. **Unchanged.** Its rules were written against simulator text. |
| `sre_runbook` | **Stronger fixed baseline (added 2026-10-18).** The decision tree a competent SRE would write from `docs/fault_catalog.md`, the clean deployment manifest, and the public error text of Kubernetes, PyTorch c10d, CUDA and the GPU Operator. |

We report both runbooks. **`sre_runbook` is the bar the model has to beat.**

## sre_runbook rules (exact)

Each round makes 3 base reads: `get_resource workload_primary`, `get_events workload_primary` (Warnings only), and `get_logs tail=200`. A fixed tree may then make at most 3 extra reads before exactly one repair or report. It runs for up to 3 rounds. Known-good values come from the deployment manifest (`deploy/`), the same thing `kubectl diff` against git would show: `gpu_resource_key=nvidia.com/gpu`, `runtime_class=nvidia`, `node_selector={gro.lab/gpu: "true"}`, `NCCL_SOCKET_IFNAME=eth0`, `GRO_BATCH_SIZE=8`, the rendezvous Service selector `{app: gro-collective, statefulset.kubernetes.io/pod-name: gro-collective-0}`, and rendezvous port 29500. Strings are matched case-insensitively. "Sched text" means the status message plus Warning events. "Logs" means the log lines.

Rules are checked in order and the first match wins:

| Rule | Condition | Extra reads | Action |
|---|---|---|---|
| — | `get_logs` fails as retryable and the workload is not Running | 0 | retry next round (no guessing) |
| R0 | `xid` in logs or sched text | 0 | escalate |
| R1 | sched text has `RuntimeClass` and `not found`, **and** phase is not Running (events outlive fixes, so stale ones are ignored) | 0 | `runtime_class=nvidia` |
| R2 | `didn't match Pod's node affinity/selector` / `node(s) didn't match` | 0 | restore `node_selector` |
| R3a | `Insufficient <key>` and the key (or spec key) ≠ `nvidia.com/gpu` | 0 | restore `gpu_resource_key` |
| R3b | `Insufficient nvidia.com/gpu` with the right key | `get_gpu_status node_target_a` | if allocatable=0 and count>0: `select_device_plugin_config default`; else escalate (capacity) |
| R4 | `cuda out of memory` / `OutOfMemoryError` | 0 | `GRO_BATCH_SIZE=8` |
| R5 | `No CUDA GPUs are available` / `invalid device ordinal` and `CUDA_VISIBLE_DEVICES` is set | 0 | unset `CUDA_VISIBLE_DEVICES` |
| R6 | `no NVIDIA driver` / `libcuda.so` / NVML not loaded and runtime_class ≠ nvidia | 0 | `runtime_class=nvidia` |
| R7 | (NCCL failure text such as `no socket interface found`, `ProcessGroupNCCL`, `ncclUniqueId`, `NCCL error`, **or** CrashLoopBackOff) and env `NCCL_SOCKET_IFNAME` ≠ eth0 | 0 (spec already read) | `NCCL_SOCKET_IFNAME=eth0` |
| R8 | rendezvous failure text (`client socket has timed out`, `timed out`, `waiting for clients`, `TCP client failed to connect`, `connection refused`, `DistNetworkError`, `DistStoreError`, `no endpoints`) | `svc_rendezvous`, then `netpol_workloads` if needed | R8a: endpoints=0 or selector app ≠ gro-collective, so restore selector. R8b: targetPort ≠ env `GRO_RENDEZVOUS_PORT`, so set targetPort. R8c: port not in netpol ingress, so add it. |
| R9 | Running with no match above | `get_metrics DCGM_FI_DEV_GPU_UTIL` | `UNAVAILABLE`: restart dcgm-exporter; else report `no_action_needed` |
| R10 | CrashLoopBackOff with no recognised message | 0 | revert env drift vs the manifest (`GRO_BATCH_SIZE`, `NCCL_SOCKET_IFNAME`, unset `CUDA_VISIBLE_DEVICES`) |

Mutations on non-workload objects re-read the object for `expected_resource_version`, the same as `fixed_runbook`.

### Honesty notes
- **In-sample fit.** The rules were written *after* the real-lab ambiguity audit of these same 24 transcripts. Every matched string is public upstream error text, and every extra read follows a generic tree (rendezvous: Service, then NetworkPolicy; Insufficient GPU: node allocatable, then key). Still, a perfect score on these transcripts is **not** generalization evidence. That is what the held-out variants are for (`BUILD_STATUS.md`).
- **Lab-specific constants.** The known-good values and the selector are the lab manifest's. In the *simulated* dev case set, `sre_runbook` reaches 50/57 successful outcomes versus 57/57 for `fixed_runbook`. The sim registers a different Service selector, so the patch is FORBIDDEN, and sim device-plugin text never says `Insufficient`. Each tree fits the environment it was written for. That is part of the maintenance cost.
- **Replay limits.** The replay only serves reads the observer recorded (workload, events, logs tail=40, progress, svc, netpol, gpu status for node_target_a, DCGM util). The `tail=200` read gets 40 lines in replay.
- `fixed_runbook` was not edited.
