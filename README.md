# SONAPSE-CONFLUENCE

A CPU-local research platform for causal perception, precision allocation and recurrent representation transfer. This first release includes the released PICO-1 baseline, two newly trained recurrent models, a packed C99 inference kernel and an offline interactive workbench.

**Start here** — open [web/index.html](web/index.html) directly. Its language and sensor labs run real exported weights in the browser. The clean and corrupted PICO GridWorld trials are archived separately from the small sign-memory task used to train new models.

| On fresh PICO layouts | Clean | 5% independent map-bit flips |
|---|---:|---:|
| Released PICO-1 | 104/128 | 9/128 |
| CONFLUENCE local belief | 104/128 | 60/128 |
| Argon's upstream filter | 104/128 | 92/128 |

Read the [scientific report](reports/SCIENTIFIC_REPORT.md), [external replication](reports/EXTERNAL_REPLICATION_REPORT.md), [topology comparison](reports/TOPOLOGY_REPORT.md) and [limitations](reports/LIMITATIONS.md).

## Run from the checkout

Python 3.12 was used for the release. NumPy suffices for portable inference. Full training and plotting use the research dependencies.

```sh
python -m pip install -r requirements.txt
python -m confluence verify
python -m unittest discover -s tests -v
python -m confluence serve
python -m confluence evaluate --suite language
python -m confluence evaluate --suite robustness
python -m confluence reproduce pico
python -m confluence.pico_study
python -m confluence train --config configs/recurrent.json
python -m confluence.pointer
python -m confluence.topology
python -m confluence evaluate --suite grounded
python -m confluence align
python -m confluence compress --method capa --budget-kib 256
python -m confluence benchmark --runtime c99
python -m confluence.nativebench
python -m confluence export --format browser
python -m confluence report
```

Run experiments in a disposable checkout to preserve the published receipts. The smoke config uses one seed and five updates. The release sequence study uses five seeds and 300 updates. Node.js verifies the JavaScript rebuild. Native benchmarks require a GCC-compatible C compiler. The existing offline browser bundle requires neither. See [external contributions](EXTERNAL_CONTRIBUTIONS.md) for replay prerequisites.

## Infer with the compact package

```python
from pathlib import Path
from confluence.portable import loads, predict
from confluence.study import dataset
weights, metadata = loads(Path("exports/environment.cfl").read_bytes())
sequence = dataset("environment", "test")[0][0]
logits, final_state = predict(weights, sequence)
print(metadata["domain"], logits[-1].argmax())
```

Original project code uses the MIT licence. Imported PICO and Neon sources carry their own licence files.
