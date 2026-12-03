# Recurrent topology comparison

Five independently trained seeds per configuration saw the same 64 trajectories at each optimisation step. Only the recurrent initialisation and minibatch seed varied across replicates. The clean-only training task supplies three repeated sign cues followed by eight distractor frames and a binary choice. The test set contains 384 held-out trajectories reused across noise levels. Noise flips each sign observation independently. Both models and widths were fixed without using validation or test outcomes.

| Core and width | Closest budget | Parameters | NPZ bytes | Weight multiplies/episode | Clean | 5% | 20% | Median latency (µs) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| gru 12 | reference | 818 | 4846 | 8664 | 1.000 | 0.951 | 0.819 | 792 |
| sparse 54 | parameters | 812 | 5220 | 7884 | 1.000 | 0.969 | 0.807 | 763 |
| sparse 48 | npz_bytes | 722 | 4812 | 7008 | 1.000 | 0.931 | 0.740 | 753 |
| sparse 59 | weight_multiplications | 887 | 5560 | 8614 | 1.000 | 0.980 | 0.847 | 771 |
| compartment 34 | parameters | 818 | 5084 | 8228 | 1.000 | 0.997 | 0.870 | 2861 |
| compartment 32 | npz_bytes | 770 | 4876 | 7744 | 1.000 | 0.997 | 0.870 | 2809 |
| compartment 36 | weight_multiplications | 866 | 5292 | 8712 | 1.000 | 0.997 | 0.870 | 2849 |

Accuracy is the mean across seeds. Each latency is the median across seeds of 41 warmed, single-episode forward passes through the local single-threaded PyTorch CPU runtime. The dense GRU uses a fused implementation. The sparse and two-compartment models use indexed tensor operations. Multiplication counts cover weights. Gates, additions, gathers, nonlinearities and runtime overhead also affect deployment cost. NPZ bytes include tensor headers and explicit 16-bit edge indices. Runtime code and the PyTorch installation are excluded.

For each candidate architecture we searched widths 8 through 119 for the closest parameter count, complete weight-file size or weight multiplies to the reference width-12 GRU. The selected widths can differ across objectives. Model topologies are engineering abstractions. The study measures a synthetic delayed binary decision and does not establish general navigation performance or biological fidelity.

Reproduce with `python -m confluence.topology`. Raw seed outcomes, timing samples summarised per seed, validation curves and export hashes are in `reports/topology.json`.
