# Language

A 28-token autoregressive recurrent model learned a two-statement location grammar. Five seeds scored 1.172–1.191 bits per token. The final question required correctly binding an object to its location. Exact answer accuracy ranged from 22.9% to 28.4%. Both answers in a location swap were correct on at most 1.3% of pairs. The bigram control, validation curves and decoded errors are in study.json.

A learned causal pointer operating on a known key-to-value offset scored 100% on answers and swaps over the same grammar. The pointer scores the answer slot alone. It has a separate package, relies on the grammar, and was evaluated separately from the full sequence likelihood.
