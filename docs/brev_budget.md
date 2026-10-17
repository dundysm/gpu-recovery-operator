# Brev GPU budget plan (~$150 credits)

Prices below are **estimates to verify** before launch. Run `brev search --gpu-name H100 --sort price` and
`brev search --gpu-name L4 --sort price` (or check the Brev console), then fill in the table. Nothing here has been run yet.

## Instance plan (cheapest viable split)

| Role | Suggested instance | Est. $/hr | Why |
|---|---|---|---|
| Policy serving + probe | 1× H100 80GB (or 1× A100 80GB if cheaper) | 2.5–3.5 | Lightning 30B-A3B BF16 is ~60 GB of weights. vLLM needs one 80 GB GPU. |
| Lab worker (k3s + GPU Operator + workloads) | 2× L4 24GB (or 2× A10G) | 1.5–2.5 | The collective workload needs **2 GPUs**, because NCCL can't run 2 ranks on one GPU. Small GPUs are enough for the witness workloads. |
| Training (SFT LoRA, optional GRPO) | 8× H100 80GB, only for the training window | 20–28 | Size of the NeMo RL nanov3 recipe. Try a 1–2 GPU LoRA SFT probe first. |

**Single-box option:** a 2× H100 box can serve Lightning on GPU0 (`CUDA_VISIBLE_DEVICES=0`) and run the lab on GPU1.
Collective cases then need GPU1 split by MIG/time-slicing, which NCCL doesn't support. Use `lab-single`, which drops
collective cases. This option is only worth it if it costs less than the H100 + 2×L4 pair.

## Phases (estimates)

| Phase | Boxes | Hours | Est. cost |
|---|---|---|---|
| 0. Probe: host check, vLLM serve, `gro model probe` | 1×H100 | 1.5 | ~$5 |
| 1. Lab bring-up + fault qualification (13 recipes) | 2×L4 (+H100 off) | 3 | ~$6 |
| 2. Rollouts + baselines on validation (base model, 3 baselines) | H100 + 2×L4 | 5 | ~$20 |
| 3a. Training compatibility probe (`probe_train_step.sh`) | 1–2×H100 | 1 | ~$5 |
| 3b. SFT LoRA on accepted trajectories | 8×H100 (or 2×H100 if probe allows) | 1.25 | ~$30 |
| 3c. GRPO (**first thing to cut**) | 8×H100 | 1.5 | ~$40 |
| 4. Final sealed eval (base vs adapter vs baselines, test split) | H100 + 2×L4 | 3.5 | ~$15 |
| Reserve (20%) | | | ~$25 |
| **Total** | | | **~$146** |

If the GRPO probe fails or credits run low, skip 3c. That gives an SFT-only adapter and saves about $40.

## Lifecycle commands (stop idle GPUs)

```bash
brev ls                                   # what is running and billing
brev create gro-policy --gpu <H100 type from brev search>
brev create gro-lab    --gpu <2xL4 type>
brev shell gro-policy
brev stop gro-policy                      # stops compute billing (disk may still bill)
brev start gro-policy
brev delete gro-train                     # training box: delete as soon as artifacts are copied off
```

Rules:
- Before stopping or deleting, copy `artifacts/` off with `brev copy gro-lab:/home/ubuntu/gro/artifacts ./artifacts-lab`
  (or rsync over `brev shell`).
- Never leave the 8×H100 box idle. Delete it right after training and the adapter copy.
- Set a phone timer per phase. Check spend in the console after every phase.
- Teardown details for in-cluster state are in `deploy/provision/brev/90_teardown.md`.

## Lessons from the first real run (2026-10-17)
- Cheapest 1×H100 80GB was `scaleway_H100` (shadeform) at $3.96/hr. The H100 PCIe works fine for serving.
  Cheaper fallback for serving only: `hyperstack_A100_80G` at $1.62/hr. Weights are 58.9 GiB, so they fit, but this is not yet tested.
- Shadeform instances (scaleway, hyperstack, massedcompute) are **not stoppable** (features column has no `S`).
  `brev stop` doesn't apply to them, and you have to `brev delete`. Re-creating is cheap: weights download in about 1 min, the vLLM image pulls in about 2 min, and the cold start is about 2 min.
- If the agent box's egress blocks Brev's SSH proxy port, use the direct host alias on port 22:
  `ssh -F ~/.brev/ssh_config -o Port=22 <name>-host`.
