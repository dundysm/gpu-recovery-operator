| target size | prompt tok (median) | TTFT p50 / p90 (s) | TTF-tool-call p50 / p90 (s) | total p50 / p90 (s) | out tok/s p50 | pass |
|---|---|---|---|---|---|---|
| 1K | 5900 | 0.105 / 0.109 | 0.675 / 0.708 | 0.765 / 0.798 | 192.001 | 6/6 |
| 4K | 10335 | 0.187 / 0.187 | 0.808 / 0.939 | 0.897 / 1.028 | 191.280 | 6/6 |
| 8K | 16244 | 0.353 / 0.354 | 0.950 / 1.689 | 1.040 / 1.779 | 191.211 | 6/6 |
| 16K | 28252 | 0.741 / 1.150 | 1.171 / 1.864 | 1.261 / 1.955 | 191.342 | 6/6 |

Concurrency: 8 × 4K parallel, wall 4.01 s, aggregate 266.9 output tok/s, median per-request 2.73 s, pass 8/8.

Multi-turn: 60/60 turns valid across 10 conversations × 6 turns; missing tool call 0, malformed/schema-invalid 0.
