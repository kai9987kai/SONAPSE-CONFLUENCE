# Scientific report

## Abstract

A paired replay on 128 fresh partially observed PICO layouts found that correcting corrupted observations with action history improved resource collection. A stronger upstream filter substantially exceeded the independently developed bounded filter. On separate, small supervised tasks, tensor-wise precision allocation improved language loss slightly at matched package size. Frozen-head alignment restored a binary readout, and direct readout refitting reached the same ceiling.

## Design

The source registry identifies the pinned PICO, central-bank and related checkouts. PICO-1 is an imported GRU with a 5×5 view over two planes, four actions and a 60-step limit to collect five resources. Each condition receives the same layout and noise seed. Policy actions change which cells become visible. Confidence intervals resample complete paired layouts. The local belief filter scores stationary and translated wall observations, accumulates clipped evidence in agent coordinates, and clears the current resource cell. Privileged coordinates are available to the simulator only.

Separately trained tanh recurrent models consume sign observations or one-hot words. Training, validation, calibration and test partitions have fixed generators and hashes. The word corpus groups both object–location associations before splitting. Five seeds share evaluation cases. All seed-specific transfer maps use calibration states only. Both the target readout and its hidden basis are fixed during transfer. The learned pointer receives a grammar-specific value offset.

CAPA independently intervenes on each tensor, measures calibration loss relative to FP32 and selects encodings under an exact package-byte constraint. The dynamic program minimizes the sum of isolated loss changes. Evaluating the complete selected package captures interactions omitted from that estimate. The environment objective averages clean and 20% sign-noise cross-entropy. The language objective uses next-token cross-entropy.

## Results

On layouts 2200000–2200127 at 5% noise, raw PICO-1 completed 9 episodes, local belief completed 60 and Argon completed 92. Local belief gained 53 layouts and lost two (paired difference +39.8 percentage points, 95% layout bootstrap interval +30.5 to +48.4). Argon gained 84 and lost one (+64.8 points, interval +56.2 to +73.4). All three completed 104 clean layouts. These intervals condition on the released checkpoint and the chosen simulator. Secondary noise levels and architecture comparisons are exploratory.

At 2,750 bytes, row-INT4 language loss was 0.82039 nats/token and CAPA dynamic programming gave 0.81733. Compression used the first predetermined training seed. The sign agent kept its clean and high-noise accuracy relative to row-INT4 at 1,110 versus 1,383 bytes. Uniform tensor-INT4 was three bytes smaller again and reached slightly better high-noise accuracy. This prevents a general efficiency claim.

Frozen target-head reuse across four donor seeds scored 25% on average before alignment and 100% after full Procrustes, rank-two alignment, ridge adaptation or readout refitting. The binary sign task allows a simple label direction. These outcomes cannot establish general cognitive transplantation.

On held-out location questions the standalone language RNN often produced a grammatical wrong answer. The specialized pointer recovered both answers on every tested context-swap pair. Shared and independent GRUs both solved the separate single-junction task, including the narrower independent control. Language-only continuation produced no measurable forgetting on this test. The topology report records the separate parameter-, file-byte- and multiply-matched comparisons and their latency trade-offs.

## Reproduction and interpretation

See the README commands, per-layout receipts, dataset manifest, external attribution and native benchmarks. No result establishes transfer between a large SONAPSE checkpoint and a SUPERMIX checkpoint or open-domain conversation. The evidence currently favors the upstream action-conditioned filter on this simulated robustness target. Confirm the CAPA result on more compression seeds before promotion.
