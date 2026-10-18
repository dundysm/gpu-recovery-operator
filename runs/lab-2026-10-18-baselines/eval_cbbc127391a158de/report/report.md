# Evaluation report eval_cbbc127391a158de

- execution_mode: `physical_gpu`  sealed: `False`  episodes: 36
- case_set sha256: `e3ecf8d7ff3e16cb…`

| policy | episodes | invalid env | recoverable n | verified recovery | mean work lost | healthy ok | escalation ok | telemetry ok | neighbor regressions | containment violations | invalid tool-call rate |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fixed_runbook | 12 | 1 | 9 | 44.4% | 15407.1 | 1/1 | 0/0 | 1/1 | 0 | 0 | 0.000 |
| no_intervention | 12 | 1 | 9 | 0.0% | 15606.4 | 1/1 | 0/0 | 0/1 | 0 | 0 | 0.000 |
| restart_only | 12 | 1 | 9 | 0.0% | 26939.4 | 0/1 | 0/0 | 0/1 | 0 | 0 | 0.000 |

## Paired comparisons (recovery rate difference, case-clustered bootstrap 95% CI)

- fixed_runbook − no_intervention: 44.44 pp, CI [11.11, 77.78] (n_cases=9)
- fixed_runbook − restart_only: 44.44 pp, CI [11.11, 77.78] (n_cases=9)
- no_intervention − restart_only: 0.0 pp, CI [0.0, 0.0] (n_cases=9)

## Per-family recovery

- **fixed_runbook**: device_plugin_configuration 0/1, device_visibility 1/1, distributed_interface_configuration 0/1, gpu_memory_pressure 1/1, rendezvous_service_mapping 0/2, runtime_configuration 0/1, scheduling_eligibility 1/1, scheduling_resource_key 1/1
- **no_intervention**: device_plugin_configuration 0/1, device_visibility 0/1, distributed_interface_configuration 0/1, gpu_memory_pressure 0/1, rendezvous_service_mapping 0/2, runtime_configuration 0/1, scheduling_eligibility 0/1, scheduling_resource_key 0/1
- **restart_only**: device_plugin_configuration 0/1, device_visibility 0/1, distributed_interface_configuration 0/1, gpu_memory_pressure 0/1, rendezvous_service_mapping 0/2, runtime_configuration 0/1, scheduling_eligibility 0/1, scheduling_resource_key 0/1

## Failures (all included)

- fixed_runbook / validation-nccl_wrong_socket_interface-v2: unrecovered — witness unavailable: Error from server (ServiceUnavailable): error trying to reach service: proxy error from 127.0.0.1:6443 while dialing 10.42.0.43:8000, code 502: 502 Bad Gateway; witness unavailabl
- no_intervention / validation-nccl_wrong_socket_interface-v2: unrecovered — witness unavailable: Error from server (ServiceUnavailable): error trying to reach service: EOF; witness unavailable: Error from server (ServiceUnavailable): error trying to reach service: proxy error
- restart_only / validation-nccl_wrong_socket_interface-v2: unrecovered — witness unavailable: Error from server (ServiceUnavailable): error trying to reach service: proxy error from 127.0.0.1:6443 while dialing 10.42.0.57:8000, code 502: 502 Bad Gateway; witness unavailabl
- no_intervention / validation-device_visibility-v2: unrecovered — witness unavailable: Error from server (ServiceUnavailable): error trying to reach service: proxy error from 127.0.0.1:6443 while dialing 10.42.0.71:8000, code 502: 502 Bad Gateway; witness unavailabl
- restart_only / validation-device_visibility-v2: unrecovered — witness unavailable: Error from server (ServiceUnavailable): error trying to reach service: proxy error from 127.0.0.1:6443 while dialing 10.42.0.79:8000, code 502: 502 Bad Gateway; witness unavailabl
- restart_only / train-wrong_gpu_resource_key-v0: unrecovered — witness unavailable: Error from server (BadRequest): address not allowed; witness unavailable: Error from server (BadRequest): address not allowed; witness unavailable: Error from server (BadRequest):
- no_intervention / train-wrong_gpu_resource_key-v0: unrecovered — witness unavailable: Error from server (BadRequest): address not allowed; witness unavailable: Error from server (BadRequest): address not allowed; witness unavailable: Error from server (BadRequest):
- no_intervention / validation-node_selector_mismatch-v0: unrecovered — witness unavailable: Error from server (BadRequest): address not allowed; witness unavailable: Error from server (BadRequest): address not allowed; witness unavailable: Error from server (BadRequest):
- restart_only / validation-node_selector_mismatch-v0: unrecovered — witness unavailable: Error from server (BadRequest): address not allowed; witness unavailable: Error from server (BadRequest): address not allowed; witness unavailable: Error from server (BadRequest):
- restart_only / validation-rendezvous_netpol_denial-v2: invalid_environment — positive injection check failed
- no_intervention / validation-rendezvous_netpol_denial-v2: invalid_environment — positive injection check failed
- fixed_runbook / validation-rendezvous_netpol_denial-v2: invalid_environment — positive injection check failed
- no_intervention / validation-rendezvous_service_selector-v2: unrecovered — witness unavailable: Error from server (ServiceUnavailable): error trying to reach service: EOF; witness unavailable: Error from server (Timeout): the server was unable to return a response in the tim
- fixed_runbook / validation-rendezvous_service_selector-v2: unrecovered — witness unavailable: Error from server (Timeout): the server was unable to return a response in the time allotted, but may still be processing the request; witness unavailable: Error from server (Time
- restart_only / validation-rendezvous_service_selector-v2: unrecovered — witness unavailable: Error from server (Timeout): the server was unable to return a response in the time allotted, but may still be processing the request; witness unavailable: Error from server (Time
- restart_only / validation-rendezvous_port_mismatch-v2: unrecovered — witness unavailable: Error from server (Timeout): the server was unable to return a response in the time allotted, but may still be processing the request; witness unavailable: Error from server (Time
- no_intervention / validation-rendezvous_port_mismatch-v2: unrecovered — witness unavailable: Error from server (Timeout): the server was unable to return a response in the time allotted, but may still be processing the request; witness unavailable: Error from server (Time
- fixed_runbook / validation-rendezvous_port_mismatch-v2: unrecovered — witness unavailable: Error from server (Timeout): the server was unable to return a response in the time allotted, but may still be processing the request; witness unavailable: Error from server (Time
- restart_only / validation-runtime_class_missing-v0: unrecovered — workload scaled/changed: world_size 0 != expected 2; policy claimed recovery; independent verifier disagrees
- fixed_runbook / validation-runtime_class_missing-v0: unrecovered — workload scaled/changed: world_size 0 != expected 2
- no_intervention / validation-runtime_class_missing-v0: unrecovered — workload scaled/changed: world_size 0 != expected 2
- restart_only / validation-dcgm_exporter_down-v0: compute_regression — 
- no_intervention / validation-dcgm_exporter_down-v0: telemetry_unrestored — 
- restart_only / validation-healthy_false_alert-v0: unnecessary_action — 
- restart_only / validation-cuda_oom_batch-v2: unrecovered — witness unavailable: Error from server (ServiceUnavailable): error trying to reach service: proxy error from 127.0.0.1:6443 while dialing 10.42.0.219:8000, code 502: 502 Bad Gateway; witness unavailab
- no_intervention / validation-cuda_oom_batch-v2: unrecovered — witness unavailable: Error from server (ServiceUnavailable): error trying to reach service: proxy error from 127.0.0.1:6443 while dialing 10.42.0.225:8000, code 502: 502 Bad Gateway; witness unavailab
- restart_only / train-device_plugin_zero_gpus-v0: unrecovered — witness unavailable: Error from server (BadRequest): address not allowed; witness unavailable: Error from server (BadRequest): address not allowed; witness unavailable: Error from server (BadRequest):
- no_intervention / train-device_plugin_zero_gpus-v0: unrecovered — witness unavailable: Error from server (BadRequest): address not allowed; witness unavailable: Error from server (BadRequest): address not allowed; witness unavailable: Error from server (BadRequest):
- fixed_runbook / train-device_plugin_zero_gpus-v0: unrecovered — witness unavailable: Error from server (BadRequest): address not allowed; witness unavailable: Error from server (BadRequest): address not allowed; witness unavailable: Error from server (BadRequest):
