"""Replay released PICO-1 with paired clean/noisy GridWorld episodes.

Example: python scripts/reproduce_pico.py --source ../SONAPSE-PICO
Optionally pass the published ego_consensus_eval.py with --argon-filter.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import runpy
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paired(first, second):
    delta = np.asarray(second, dtype=int) - np.asarray(first, dtype=int)
    gain, loss = int(sum(delta > 0)), int(sum(delta < 0))
    flips = gain + loss
    p = min(1., 2 * sum(math.comb(flips, k) for k in range(min(gain, loss) + 1)) / 2**flips)
    bootstrap = np.random.default_rng(780).choice(delta, (5000, len(delta))).mean(1)
    return dict(gained=gain, lost=loss, difference=float(delta.mean()),
                layout_bootstrap_95=np.quantile(bootstrap, [.025, .975]).tolist(),
                exact_mcnemar_p=p)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=os.getenv("SONAPSE_PICO_ROOT", str(Path(__file__).resolve().parents[1] / "evidence/imported/sonapse-pico")))
    parser.add_argument("--argon-filter", type=Path)
    parser.add_argument("--start", type=int, default=2100000)
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--output", type=Path, default=Path("evidence/pico_replay.json"))
    args = parser.parse_args()
    if not args.source:
        parser.error("Supply --source pointing to a released SONAPSE-PICO checkout or set SONAPSE_PICO_ROOT.")
    if not (1 <= args.count <= 4096 and 2_000_000 <= args.start <= 3_000_000 - args.count):
        parser.error("Choose 1..4096 episodes within the upstream test range [2000000,3000000).")
    root = Path(args.source)
    model = root / "exports/pico-1/model.pico"
    if not model.is_file() or digest(model) != "96d2bff1aaeb945320215af62a3177dcd7e0a8044672be3bb8895ea24dfc12a5":
        parser.error("Released PICO-1 bytes are missing or differ from the frozen model.")
    src = root / "src/sonapse_pico"
    sys.path.insert(0, str(src.resolve()))
    from env import GridWorld
    from runtime import PicoAgent

    wrapper = None
    if args.argon_filter:
        if digest(args.argon_filter) != "c7141d071f46b47b3a0e49c898f6406a4f073bfec8a474102cb26c0e63a23181":
            parser.error("Argon filter differs from audited version.")
        wrapper = runpy.run_path(str(args.argon_filter))["EgoConsensusWrapper"]
    results = {}
    for policy in (["raw", "argon"] if wrapper else ["raw"]):
        for noise in [0., .05]:
            agent = PicoAgent(str(model))
            if policy == "argon":
                agent = wrapper(agent)
            envs = [GridWorld(seed, noise=noise) for seed in range(args.start, args.start + args.count)]
            agent.reset(len(envs))
            for _ in range(60):
                actions = agent.step(np.stack([env.obs() for env in envs]))
                for env, action in zip(envs, actions):
                    if not env.done:
                        env.step(int(action))
            results[f"{policy}_{noise}"] = [int(env.success) for env in envs]
    counts = {k: sum(v) for k,v in results.items()}
    contrasts = {"raw_noise_minus_clean": paired(results["raw_0.0"], results["raw_0.05"])}
    if wrapper:
        for level in [0., .05]:
            contrasts[f"argon_minus_raw_{level}"] = paired(results[f"raw_{level}"], results[f"argon_{level}"])
    receipt = dict(experiment="PICO1-paired-v1", start=args.start, count=args.count, model_sha256=digest(model),
                   filter_sha256=digest(args.argon_filter) if wrapper else None, 
                   source_sha256={p.name:digest(p) for p in [src/"env.py", src/"runtime.py"]},
                   python=platform.python_version(), numpy=np.__version__, hardware=platform.machine(),
                   noise="independent map-bit flips on both 5x5 planes; action and pickup bits intact",
                   model_bytes=model.stat().st_size, counts=counts, contrasts=contrasts, outcomes=results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf8")
    print(json.dumps(counts))


if __name__ == "__main__":
    main()

