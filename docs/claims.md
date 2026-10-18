# Claims ledger
| Claim | Evidence | Status |
|---|---|---|
| Pipeline runs end to end on CPU | `make test` (33 tests), dev eval run | Supported (simulated) |
| Verifier rejects spoofed counters, missing ranks, old pod UIDs, replayed witnesses, scale-to-zero, CPU fallback | tests/integration/test_episodes.py | Supported (simulated channel) |
| Lightning serves with tool calling on vLLM 0.27.1 | — | **Not yet tested** |
| Faults have real effects on GPU workloads | — | **Not yet qualified** |
| Published fixed_runbook first-try on real lab transcripts | 14/24 (58%), r3+r4, `scripts/ambiguity_report.py` | Supported (real transcripts, CPU replay) |
| A fixed SRE decision tree (`sre_runbook`, [baselines.md](baselines.md)) is enough for the 12 qualified real-lab recipes | 24/24 first try (in-sample: rules written after the audit), mean 4.8 tool calls vs 4.4 | Supported (real transcripts, CPU replay). **This is the bar.** |
| Model beats baselines on physical lab | Must be shown against `sre_runbook` on held-out variants HV1–HV4 (BUILD_STATUS) | **No data**. Do not claim headroom from the 14/24 fixed_runbook number |
| SFT/GRPO adapter improves recovery | — | **No training run** |
| Total generative params ≤ 33B | inventory: 30B, no adapter yet | Supported. Replica interpretation still open; conservative assumption in [assumptions.md](assumptions.md) (A1) |
