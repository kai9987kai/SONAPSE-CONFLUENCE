# External replication

| Contribution | Replayed result | Interpretation |
|---|---|---|
| Astra's paired PICO diagnosis | 100 clean, 9 noisy out of 128 on the first block | Matches the noisy count and large collapse. The reported clean count of 101 differed by one. |
| Argon's causal filter | 95 noisy on the first block and 92 on a fresh block, each out of 128 | Both comparisons use the original released model and the actual filter source. |
| Astra's Rayling | INT8 253,916 bytes, 4.978985 bits/target. Row-INT4 147,781 bytes, 5.168928 bits/target | Replayed on 22,105 development targets. Matrix-INT4 and independent test numbers remain unverified here. |
| Neon's C99 runtime | 288/288 PICO actions match NumPy in packed and expanded modes | Max absolute PICO logit discrepancy 0.00001145. The receipt also covers mixed connectome and FP16 fixtures. |
| Argon's interactive alignment display | Inspected runE04Benchmark | Slider values feed illustrative formulas. Its displayed percentages do not independently verify a fitted SVD experiment. The new trained-checkpoint experiment has its own dataset and fitting procedure. |

See EXTERNAL_CONTRIBUTIONS.md and the JSON receipts under evidence for source links, authorship and byte-level identifiers.
