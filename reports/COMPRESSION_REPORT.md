# Compression

CAPA intervenes on each of five tensors, comparing zero, matrix-, group- and row-INT4, INT8, FP16 and FP32. The allocator includes signed nibbles, scales, mode names, schema, vocabulary and SHA-256 trailer. The runtime is distributed separately. Greedy benefit per byte and a Pareto-pruned dynamic program minimize estimated loss within each complete package budget. DP is exact for the additive approximation.

| Language package | Bytes | Test loss, nats/token |
|---|---:|---:|
| Tensor INT4 | 2,394 | 0.83261 |
| Row INT4 | 2,750 | 0.82039 |
| CAPA under row budget | 2,750 | 0.81733 |
| Selected deployment | 3,468 | 0.81080 |

The environment deployment is 1,110 bytes. Uniform INT4 matched its clean accuracy and exceeded its noisy accuracy slightly. The small language effect requires replication across checkpoint seeds. reports/compression.json records every allocation, calibration objective, realized size and test metric.
