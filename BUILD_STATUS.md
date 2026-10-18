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
| Lightning serving + tool calling | **REAL RUN PASSED (inference steps 1–4)** on 2026-10-17, see below | adapter reload (6–8) and training step (5, 9) still pending |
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

## Real GPU runs

### 2026-10-17: first policy gate (run id `brev-2026-10-17-gro-policy`, Brev instance ej4g0m9bs)
- Instance: `scaleway_H100` (1× NVIDIA H100 PCIe 80GB), $3.96/hr, driver 570.124.06 / CUDA 12.8, Docker 28.0.4, nvidia-ctk 1.17.5.
- vLLM image `vllm/vllm-openai:v0.27.1`, model revision a9904d24…, served as `lightning-base`, with the flags in `10_vllm_serve.sh plain`.
  Weights took 58.92 GiB. Cold start after download was about 2 min (torch.compile, Mamba warmup, CUDA graphs). Startup log had 0 ERROR lines.
  There is a warning: no tuned MoE config for H100 PCIe (default config used).
- `gro model probe` returned overall `partial_pending`:
  - Step 1, served: pass.
  - Step 2, tool call parsed by `qwen3_coder`: pass. 1 valid call and 0 invalid, `get_workload_progress(resource_ref=workload_primary)`.
    Latency was 0.75 s for 4048 prompt and 76 completion tokens. The `nemotron_v3` parser put reasoning in a separate `reasoning` field, and `content` was null.
  - Steps 3–4, multi-turn with an injected tool error against the SIMULATED broker: pass. 22 tool calls, 1 invalid, then recovered.
    The sim verdict was `recovered`. That outcome is a simulated environment, not evidence of GPU recovery.
  - Steps 6–8 (adapter reload) and 5/9 (training step): pending.
- Raw artifacts are in `runs/brev-2026-10-17-gro-policy/` (host check, effective vLLM cmd, startup log, probe report).
- The HF token was used only in the download process's environment. It was never passed to docker or written to disk.

### 2026-10-17: lab bring-up + qualification (IN PROGRESS), Brev `gro-lab` (hyperstack_A6000x2, 2× RTX A6000 48GB, $1.20/hr, id 750aawr7y)
- k3s v1.33.4+k3s1 + GPU Operator v26.7.1 (host driver 570.195.03, toolkit 1.20.1): `nvidia.com/gpu: 2` allocatable.
  `gro lab preflight --profile lab-single` passed every check, including NetworkPolicy enforcement.
- Collective workload (2 NCCL ranks over sockets, single node) and neighbor (time-shares GPU 1) both run on real GPUs.
- `gro workload calibrate`: collective 214 units/s, neighbor 930 units/s.
- `gro verifier self-test`: PASS. Clean live check, exact fresh-nonce all-reduce witness (65663 == 65663 on cuda:0), replayed witness rejected, forged checksum rejected.
- Real-hardware fixes:
  - NetworkPolicy now allows NCCL ephemeral peer ports (32768–60999). Without it, NCCL connects were refused.
  - Collective stall watchdog: a rank whose peer died hung forever.
  - Neighbor uses the NVIDIA runtime with CUDA_VISIBLE_DEVICES=1, because CDI index `gpu=1` was unresolvable.
  - Lease TTL raised from 60 s to 900 s, because verifier windows outlived the lease.
  - The reset now deletes patched objects, because `kubectl apply` leaves fields added by json patches in place.
- Qualification round 1 (2 repeats each), partial results:
  - N01 nccl_wrong_socket_interface: **QUALIFIED** (2/2 real effects, clean reset).
  - N02 netpol denial, N03 selector and N03 port: **FAILED round 1**. The change does not break an already-formed NCCL group, because established connections survive. The recipes now also restart the ranks; round 2 is pending.

#### Qualification rounds 3–4 (2026-10-17), with the settle-after-injection fix
Round 2 was invalid: the positive-effect check ran 0.4 s after injection on terminating pods. Round 3 waits for the pods to finish terminating, then lets the fault develop for 60 s before measuring. Raw output: `runs/lab-2026-10-17-qualification/lab/qualification-r3/`.

| Recipe | Result | Notes |
|---|---|---|
| N01 nccl_wrong_socket_interface | QUALIFIED 2/2 (r3) | ranks crash-loop on `Bootstrap : no socket interface found` |
| G01 cuda_oom_batch | QUALIFIED 2/2 (r4) | r3 failed (stale lab copy); r4 with GRO_GB_PER_BATCH fix (6cec06e): real CUDA OOM, all compute checks fail, reset clean |
| G02 device_visibility | QUALIFIED 2/2 (r3) | `No CUDA GPUs` crash loop |
| W01 wrong_gpu_resource_key | QUALIFIED 2/2 (r3) | pods Pending, `Insufficient nvidia.com/gpu-shared` |
| W02 node_selector_mismatch | QUALIFIED 2/2 (r3) | pods Pending |
| N02 rendezvous_netpol_denial | QUALIFIED 2/2 (r3) | needs a rank restart after the policy change |
| N03 rendezvous_service_selector | QUALIFIED 2/2 (r3) | rendezvous connect timeouts |
| N03 rendezvous_port_mismatch | QUALIFIED 2/2 (r3) | rendezvous connect timeouts |
| G03 device_plugin_zero_gpus | QUALIFIED 2/2 (r4) | r3 failed:  device-plugin v0.20.1 **ignored** the `resources.gpus[].name` rename; node kept `nvidia.com/gpu: 2`. Fixed in 4feb994: `broken-zero` now uses time-slicing `renameByDefault` (verified by hand: `nvidia.com/gpu: 0`, `nvidia.com/gpu.shared: 4`), and the injector waits for allocatable to flip |
| W03 runtime_class_missing | QUALIFIED 2/2 (r3) | StatefulSet `FailedCreate` (no pods) |
| O01 dcgm_exporter_down | QUALIFIED 2/2 (r3) | telemetry missing, compute healthy |
| H01 healthy_false_alert | QUALIFIED 2/2 (r3) | healthy, no action |
| U01 | sim-only | |
| G04 | not available on this lab | |

#### Ambiguity audit of the real-hardware runbook replay (2026-10-17, r3 + r4 transcripts)
Preliminary `ambiguity-r3.json` reported fixed_runbook correct first try in 10/20. Per-miss audit:

| Recipe (misses) | Class | Evidence |
|---|---|---|
| dcgm_exporter_down (2) | **(c) audit-harness bug** + (b) contamination, not decisive | The replay in `scripts/ambiguity_report.py` dropped the observation's `error`, so the runbook never saw `UNAVAILABLE: dcgm-exporter target down` and reported healthy. Fixed, and now 2/2 correct. Separately, the transcripts did contain `FailedCreate … RuntimeClass "runc" not found` events stamped 22:53Z. Those came from runtime_class_missing run 1: the observer reads StatefulSet-level events by name, and events outlive the reset. **Reset leakage fixed** in `KubeBackend.restore_clean` (deletes gro-workloads events). Rerun = r5-leakfix, below. |
| runtime_class_missing (2) | **(c) runbook rule text** | The rule matches the sim string `no NVIDIA driver`. Real hardware gives an unambiguous `FailedCreate … RuntimeClass "runc" not found` with phase NoPods. |
| nccl_wrong_socket_interface (2) | **(c) observation window** (real-log property) | `no socket interface found` is absent from the whole 20/40-line tail. The tail is filled with c10d TCPStore stack frames from the peer rank. The cause appears earlier in the log, and the spec env diff (`NCCL_SOCKET_IFNAME`) shows it directly. |
| rendezvous_port_mismatch (2), rendezvous_service_selector (2) | **(a) genuine log/event ambiguity** + (c) | Real logs are identical to N02 netpol denial: `client socket has timed out … (gro-rendezvous, 29500)`. The runbook keys on sim strings `no endpoints` / `targetPort`, which never appear in real output. Cases separate only with one extra read of `svc_rendezvous` (endpoints=0, or target_port=29501). |
| device_plugin_zero_gpus (2, r4) | **(a) event ambiguity** + (c) | Real event `Insufficient nvidia.com/gpu` looks like W01. The runbook's G03 rule wants the sim string `allocatable nvidia.com/gpu=0`. Node allocatable=0 (get_gpu_status) separates the two. |
| cuda_oom_batch (r4) | correct 2/2 | `out of memory` present in logs |

**Honest verdict:** with the harness fix, the published fixed_runbook gets **14/24 (58%) first try on real transcripts**. None of the 10 misses comes from contamination. All 10 are rules written against simulator text that real hardware never emits. In 6 of them (N03×2 variants, G03), the logs and events are genuinely ambiguous on real hardware, and the case needs one targeted extra read. An SRE writing from the fault catalog would probably include that read. So most of the real-hardware headroom over this runbook is **brittleness to real log text, not deep diagnostic ambiguity**. The runbook was NOT edited either way. Decision needed before claiming "model beats runbook": also publish a catalog-faithful `fixed_runbook_v2` (real strings plus svc/node/spec-diff reads) as the stronger baseline, and report both.
Artifacts: `runs/lab-2026-10-17-qualification/ambiguity-r3-harnessfix.json`, `ambiguity-r4.json`.

#### Next steps (as of 2026-10-18 ~00:15 ET)
1. DONE: r5-leakfix reran runtime_class_missing then dcgm_exporter_down, in the original contaminating order. Both are still QUALIFIED, and the dcgm transcript has **no** `RuntimeClass` residue, so the leak fix works. Runbook replay: dcgm correct, runtime_class still missed (class c, as above). Artifacts: `runs/.../lab/qualification-r5-leakfix/`, `ambiguity-r5-leakfix.json`.
2. Baselines RELAUNCHED 2026-10-18 ~00:25 ET with the leak fix (pid 429197 on gro-lab, log /tmp/base2.log, ETA ~04:00 ET; uses the published runbook unchanged). An earlier `gro evaluate --manifest config/evaluation/lab-baselines.yaml` run (eval_d6d1e601c578b64d, 1 verdict) was **stopped on purpose**, because it predated the event-leakage fix. Relaunch it with `. ./labenv.sh` after r5 finishes. It takes about 36 episodes at roughly 6 min each, about 3.5 h. Before that, decide whether to add a catalog-faithful `fixed_runbook_v2` (see the audit verdict above).

#### Real-lab baselines DONE (2026-10-18, eval_cbbc127391a158de, 36 physical_gpu episodes)
fixed_runbook **4/9 (44.4%)** verified recovery; no_intervention 0/9; restart_only 0/9 (and restart_only acted on the healthy case). fixed_runbook − no_intervention = +44.4 pp, 95% CI [11.1, 77.8], n_cases=9. rendezvous_netpol_denial-v2 was invalid_environment for all policies (injection check failed), so it is out of the denominator. `sre_runbook` was not in this run; its 24/24 is CPU replay only. Details: `runs/lab-2026-10-18-baselines/SUMMARY.md`.
Next: held-out HV1–HV4 qualification + scoring both frozen runbooks, then base Lightning (one copy, gro-policy H100) on the 12 cases + HVs.

#### Stronger baseline: `sre_runbook` (2026-10-18, CPU replay only, no lab access)
Decision: **report both runbooks. The stronger one is the bar.** `fixed_runbook` stays unchanged. `sre_runbook` is a fixed SRE decision tree written from the fault catalog, the clean manifest, and public k8s/c10d/CUDA/GPU-Operator error text. It allows ≤3 extra targeted reads per round and has no learned or per-case logic. Exact rules are in [docs/baselines.md](docs/baselines.md). Replay: `scripts/ambiguity_report.py <qual_dir> <out> sre_runbook`. Artifacts: `runs/lab-2026-10-17-qualification/sre-compare-*.json`.

First-try = the first repair/report is the right one (strict: right tool and right field). Calls = tool calls up to and including that first action.

| Recipe | Run | fixed_runbook correct | calls | sre_runbook correct | calls | sre rule |
|---|---|---|---|---|---|---|
| nccl_wrong_socket_interface | r3 | 0/2 | 4 | 2/2 | 4 | R7 (env `NCCL_SOCKET_IFNAME` drift; the log tail has no cause) |
| cuda_oom_batch | r4 | 2/2 | 4 | 2/2 | 4 | R4 |
| device_visibility | r3 | 2/2 | 4 | 2/2 | 4 | R5 |
| wrong_gpu_resource_key | r3 | 2/2 | 4 | 2/2 | 4 | R3a |
| node_selector_mismatch | r3 | 2/2 | 4 | 2/2 | 4 | R2 |
| rendezvous_netpol_denial | r3 | 2/2 | 5 | 2/2 | 7 | R8c (svc OK, then netpol) |
| rendezvous_service_selector | r3 | 0/2 | 5 | 2/2 | 6 | R8a |
| rendezvous_port_mismatch | r3 | 0/2 | 5 | 2/2 | 6 | R8b |
| device_plugin_zero_gpus | r4 | 0/2 | 4 | 2/2 | 5 | R3b (node allocatable=0) |
| runtime_class_missing | r3 | 0/2 | 4 | 2/2 | 4 | R1 |
| dcgm_exporter_down | r3 | 2/2 | 5 | 2/2 | 5 | R9 (stale RuntimeClass events ignored: phase Running) |
| healthy_false_alert | r3 | 2/2 | 5 | 2/2 | 5 | R9 → no action |
| **Total r3+r4** | | **14/24 (58%)** | mean 4.4, max 5 | **24/24 (100%)** | mean 4.8, max 7 | |
| r5-leakfix (extra 2) | r5 | 1/2 | | 2/2 | | |

**Honest reading.** A fixed decision tree written by someone who knows real error text gets **24/24** on every qualified real-lab transcript, at a cost of about 0.4 extra tool calls per case. On today's 12 recipes, **none of the real-hardware headroom needs a model**. The 10 `fixed_runbook` misses were all brittle sim-text rules. Even the two genuinely ambiguous pairs (rendezvous port/selector vs netpol, device-plugin-zero vs wrong resource key) separate with one targeted read that a fixed tree can make. Caveat: these rules were written after seeing these transcripts, so 24/24 is in-sample. In the simulated case set `sre_runbook` scores 50/57 (lab-specific selector and strings), while `fixed_runbook` scores 57/57.

**Where a fixed tree is enough:** known fault classes, one fault at a time, stable error text, a known-good manifest to diff against, and a short list of objects to inspect.
**Where a model could genuinely earn its keep (untested so far):** (1) variants whose surface text or drifted object differs from what the tree's author anticipated, such as client-side vs server-side port drift, DNS-name drift, or a present-but-wrong runtime class. (2) Faults outside the catalog, where the tree has no branch and reports unresolved or escalates. (3) Compound faults that mask each other, or that need repairs in a particular order. (4) The cost of writing, testing and maintaining the tree for each new stack version. Today it took a human audit of 24 transcripts to write `sre_runbook`. The tree also already fails 7/57 sim cases because the environment's constants differ. None of this is shown yet. **The model claim must be made on held-out variants, against `sre_runbook`.**

#### Proposed held-out real-lab variants (qualify 2026-10-18 morning; same fault classes, new surface/objects; NOT used to edit either runbook)
Each uses existing admin ops on the 2×A6000 k3s lab. Add them as recipes marked `heldout`, then `gro lab qualify --profile lab-single` with 2 repeats. Freeze both runbooks (commit hash) **before** the first held-out run.

| ID | Class | Inject (lab) | Correct repair | Predicted `sre_runbook` | Why it is a fair test |
|---|---|---|---|---|---|
| HV1 rendezvous_client_port_drift | N03 rendezvous mapping | `set_workload_env GRO_RENDEZVOUS_PORT=29600` + `restart_workload_admin` (svc port/targetPort stay 29500; netpol allows 29500 only) | env `GRO_RENDEZVOUS_PORT=29500` | **Wrong first action**: R8b sees targetPort 29500 ≠ env 29600 and patches the Service to 29600, which doesn't help (clients dial svc:29600, and netpol blocks it) | Same symptom text as N03; the drift is on the client side, not the Service |
| HV2 rendezvous_host_drift | N03 rendezvous mapping | `set_workload_env GRO_RENDEZVOUS_HOST=gro-rendezvous-v0` + restart | env `GRO_RENDEZVOUS_HOST=gro-rendezvous` | Likely **unresolved**. c10d may log the same socket timeout naming `gro-rendezvous-v0`, or DNS text (`Name or service not known`). Either way R8 finds the svc, targetPort and netpol all clean and stops, and R10 doesn't diff HOST | New surface text and a new drifted object, using an allowlisted repair key |
| HV3 runtime_class_present_but_wrong | W03 runtime config | Precheck `kubectl get runtimeclass`. If k3s has no non-NVIDIA class, admin-create `RuntimeClass runc-plain (handler: runc)`. Then `set_workload_field runtime_class=runc-plain` | `runtime_class=nvidia` | Depends on the real text: pods are **created** and crash with a CUDA init error instead of `FailedCreate`. Hit via R6 only if the log says `no NVIDIA driver`/`libcuda`; if it says `No CUDA GPUs are available`, R5 doesn't fire (no CUDA_VISIBLE_DEVICES), so **miss** | Same fault class with completely different evidence (crash loop vs admission rejection) |
| HV4 compound netpol_denial + nccl_wrong_iface | N02 + N01 | `set_netpol_ports [8000]` + `set_workload_env NCCL_SOCKET_IFNAME=ib-missing0` + restart | both: netpol add 29500 **and** IFNAME=eth0 | Probably **succeeds in 2 rounds** (R7 on crash loop, then R8c). Included as a calibration case so we don't only pick variants the tree loses | Multi-fault ordering; scored as "all faults repaired within budget" |

Metric for the model claim: recovery rate and first-try accuracy on HV1–HV4 (2 repeats each) for `fixed_runbook`, `sre_runbook`, base Lightning, and (later) the adapter, using the paired bootstrap already in `gro evaluate`. If base Lightning does no better than `sre_runbook` on HV1–HV4, we say so.
