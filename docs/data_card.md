# Data card
- Retrieval corpus: 560 docs from public GitHub issues and docs of the pinned upstreams. Snapshot sha 3d00e6e7…, manifest `data/sources.manifest.jsonl` (licence and URL per row). Every retrieved text is labeled untrusted.
- Scenario cases: generated from 13 recipes. Splits are train 26 / val 11 / test 15 / smoke 2 / dev 3. Multi-fault compositions are withheld from test, and a leakage audit runs in the tests.
- Trajectories: none collected yet. SFT data will be only verifier-accepted lab trajectories, never simulated ones.
