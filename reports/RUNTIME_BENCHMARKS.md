# Runtime benchmarks

Neon's PICO-1 packed mode used 132,256 bytes of weight memory versus 965,648 in expanded mode. Both reported 7,184 bytes of state. These are runtime-reported component sizes. See evidence/neon_parity.json for timed repetitions and the distinction from process RSS.

The new validated package loader and mixed-precision C99 kernel expose batch-one inference. The Python host validates the file and supplies tensor views to C. reports/packed-runtime.json records median and p90 time including wrapper and output allocation. The fixed FP32 C executable is a separate control compiled directly from each trusted NPZ. Across 32 test sequences per domain its largest observed logit error was below 0.000003. Browser JavaScript was checked against NumPy for eight full sequences per domain.

![Packed inference latency](figures/latency.png)
