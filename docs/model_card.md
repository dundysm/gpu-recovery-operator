# Model card
Base: nvidia Nemotron 3.5 Lightning 30B-A3B BF16 (HF revision a9904d24…). Adapter: **none trained yet**.
Planned: a LoRA (qkv_proj, o_proj) via NeMo RL v0.7.0 SFT, then optionally GRPO with the Gym verifier reward (rewards-v1).
Intended use: scoped recovery of lab GPU workloads, with a human in the loop for escalations. No evaluation results yet.
