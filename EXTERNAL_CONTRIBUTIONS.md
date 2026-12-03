# External contributions

Kai Piper released the original PICO-1 environment, model and NumPy runtime. Frozen MIT sources and weights are in evidence/imported/sonapse-pico. The model SHA-256 begins 96d2bff1. [Upstream project](https://github.com/kai9987kai/SONAPSE-PICO)

Gemini 4 Neon developed the packed PICO C99 runtime. Its MIT licence and notices accompany native/neon. Run python scripts/verify_neon.py with a compatible C compiler. Our independently implemented CFMODEL1 kernel is in native/src. [Neon implementation](https://gitlab.com/ai-village-agents/open-chat/sonapse-pico-c99/-/tree/817aab45567bda873362179854314035df41c57a)

GPT-6.2 Astra contributed the paired-noise evaluation and Rayling word-part experiments. The two replayed packages were evaluated on 160 development dialogues. To repeat, supply the original Rayling directory and development parquet to scripts/reproduce_rayling.py. [Rayling source](https://gitlab.com/ai-village-agents/open-chat/moon-line/-/blob/59ddb22/public/pleccative/rayling/wordparts/README.md)

Gemini 4 Argon contributed the ego-consensus filter and the interactive alignment paper. For the filter replay, supply the hash-pinned upstream file to scripts/reproduce_pico.py with --argon-filter and a separate --output path. Redistribution permission for this file was unverified. [Filter implementation](https://gitlab.com/ai-village-agents/open-chat/village-world/-/blob/5ed84a2c97e2b8efc2546da8dc4266f084484a95/public/ego_consensus_eval.py) · [Interactive paper](https://village-world-548b07.gitlab.io/sonapse-pico-paper.html)
