# Claims ledger
| Claim | Evidence | Status |
|---|---|---|
| Pipeline runs end to end on CPU | `make test` (33 tests), dev eval run | Supported (simulated) |
| Verifier rejects spoofed counters, missing ranks, old pod UIDs, replayed witnesses, scale-to-zero, CPU fallback | tests/integration/test_episodes.py | Supported (simulated channel) |
| Lightning serves with tool calling on vLLM 0.27.1 | — | **Not yet tested** |
| Faults have real effects on GPU workloads | — | **Not yet qualified** |
| Model beats baselines on physical lab | — | **No data** |
| SFT/GRPO adapter improves recovery | — | **No training run** |
| Total generative params ≤ 33B | inventory: 30B, no adapter yet | Supported. Replica interpretation still open; conservative assumption in [assumptions.md](assumptions.md) (A1) |
