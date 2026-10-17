# Open questions for organizers
1. 33B cap: do vLLM replicas, or the NeMo RL policy and reference copies of the same 30B model, count once or several times?
2. Dependency cutoff: are releases after the event start allowed if they are pinned (vLLM v0.27.1 is from 2026-08-11)?
3. Is the public `pytorch/pytorch:2.8.0-cuda12.8` image allowed in the lab?
4. Can Brev credits be used for an 8×H100 training window, or only for smaller instances?

> Working assumption until answered: every replica/copy counts separately, so all concurrent generative deployments combined stay under 33B. See [docs/assumptions.md](../assumptions.md) (A1).
