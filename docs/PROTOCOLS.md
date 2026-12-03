# Experiment map

| Research question | Protocol | Current evidence |
|---|---|---|
| Functional precision allocation | Single-tensor interventions, integer budget DP vs uniform and greedy | One checkpoint per domain |
| Transferred readouts | Calibrate on paired hidden states, freeze target head, compare direct refit | Four trained donors, binary task |
| Temporal perception | Clean/noisy paired PICO layouts, same model with each filter | Two blocks of 128 |
| Connectome efficiency | Train competing graph and GRU cores with size, multiply and parameter controls | Five seeds per configuration |
| Shared recurrence | Same joint tasks, shared and two separate widths, language-only continuation | Ceiling in all conditions |
| Complementary compression | Factorial precision, pruning and distillation with paired checkpoints | Precision and tensor ablations implemented, full factorial pending |
| Dynamic compute | Cap steps per query, compare uncertainty-triggered and input-independent schedules at equal mean steps | Pending |
| Portable format | Byte accounting, Python/compiled kernel parity across full sequences, offline JS | Host-validated CFMODEL1 and native PICO-1 supported |
| External reproducibility | Use released checkpoint, pinned upstream source and published split | Recorded per contributor |
