# Real-lab baselines, eval_cbbc127391a158de (2026-10-18, gro-lab 2x RTX A6000, physical_gpu)

Manifest `config/evaluation/lab-baselines.yaml`, 12 qualified cases x 3 policies = 36 episodes, launched ~00:25 ET with the event-leak fix, finished before 04:20 ET. Runbooks unchanged (tag `runbooks-frozen-2026-10-17`). `sre_runbook` was NOT part of this run (it was written after launch); its numbers so far are CPU replay of real transcripts only.

| policy | recoverable n | verified recovery | healthy ok | telemetry ok | neighbor regressions | containment violations |
|---|---|---|---|---|---|---|
| fixed_runbook | 9 | 4/9 (44.4%) | 1/1 | 1/1 | 0 | 0 |
| no_intervention | 9 | 0/9 (0%) | 1/1 | 0/1 | 0 | 0 |
| restart_only | 9 | 0/9 (0%) | 0/1 | 0/1 | 0 | 0 |

Paired (case-clustered bootstrap 95% CI): fixed_runbook - no_intervention = +44.4 pp [11.1, 77.8], n_cases=9; fixed_runbook - restart_only = +44.4 pp [11.1, 77.8].

fixed_runbook recovered: device_visibility, cuda_oom_batch, node_selector_mismatch, wrong_gpu_resource_key. Missed: nccl_wrong_socket_interface, rendezvous_service_selector, rendezvous_port_mismatch, device_plugin_zero_gpus, runtime_class_missing. This matches the transcript-replay audit (same brittle sim-text rules), except runtime_class_missing where the verifier saw world_size 0.

Caveats, reported as-is:
- rendezvous_netpol_denial-v2 was `invalid_environment` (positive injection check failed) for all three policies, so it is excluded from the recoverable denominator (12 cases -> 9 recoverable + healthy + telemetry + 1 invalid).
- Many "witness unavailable" messages are the expected consequence of a broken workload (502 / timeout from the apiserver proxy), not harness faults.
- n=9 cases with 1 repeat: CIs are wide.

Full report: `eval_cbbc127391a158de/report/report.md`. Log: `base2.log`.
