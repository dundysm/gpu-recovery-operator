# Working assumptions

These are decisions we made while the event organizers could not be reached.
Revisit any of them if the organizers give a ruling.

## A1. 33B parameter cap: every replica counts separately (conservative)

**Open question:** does the "all generative models total 33B parameters or fewer" rule count
several copies of the same model once or several times? That covers vLLM replicas, the same
model served on more than one instance, and NeMo RL's policy and reference copies. See
[organizer_questions.md](event/organizer_questions.md), Q1.

**Assumption (as of 2026-10-17):** the organizers can't be reached to answer, so we assume
**each replica or loaded copy counts separately**. The total of all generative model
deployments, across every instance and process running at the same time, must stay
**under 33B parameters combined**. For MoE models we count total parameters, not active ones.

**What this means for the project:**
- Nemotron 3.5 Lightning 30B-A3B uses 30B of the budget. Only **one** loaded copy of Lightning
  may exist at any time, across all Brev instances, and only about 3B is left for anything else.
- Never run a second Lightning vLLM server at the same time as another one, for example the
  policy endpoint and a lab-local endpoint together.
- Any LoRA adapter's parameters count toward the remaining headroom.
- A training setup that keeps a separate reference-model copy, as GRPO with a KL reference does,
  would count 30B twice and break this assumption. Training has to avoid a second full copy,
  for example by computing the reference from the same base weights with the adapter turned off,
  or setting the KL term to zero, or else wait for a ruling.
- Non-generative components such as BM25 retrieval are not counted.

This is documentation only. No code or config was changed when we recorded it.
