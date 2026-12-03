"""Paired GRU study on instruction memory at a single simulated junction."""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

TOKENS = ["collect", "recall", "blue", "amber", "blue-left", "amber-left",
          "junction", "answer"] + [f"marker-{i}" for i in range(16)]
SPLITS = {"train": 0, "validation": 1, "calibration": 2, "test": 3}
SEEDS = [11, 23, 37, 53, 71]


def make_data(split, domain):
    """Partition ordered marker pairs by a fixed permutation before training."""
    pairs = np.random.default_rng(381).permutation(256)
    pairs = np.array_split(pairs, [160, 192, 224])[SPLITS[split]]
    cases = []
    for pair in pairs:
        for goal in range(2):
            for layout in range(2):
                sequence = [domain, goal + 2, 8 + pair // 16, 8 + pair % 16,
                            4 + layout, 6 + domain]
                cases.append((sequence, goal ^ layout if domain == 0 else goal))
    return (torch.tensor([s for s, _ in cases]), torch.tensor([y for _, y in cases]))


class Junction(nn.Module):
    def __init__(self, width, shared):
        super().__init__()
        self.cores = nn.ModuleList(nn.GRU(len(TOKENS), width, batch_first=True)
                                   for _ in range(1 if shared else 2))
        self.heads = nn.ModuleList(nn.Linear(width, 2) for _ in range(2))

    def forward(self, x, domain):
        x = nn.functional.one_hot(x, len(TOKENS)).float()
        state = self.cores[min(domain, len(self.cores)-1)](x)[1][0]
        return self.heads[domain](state)


def scores(model, split):
    with torch.no_grad():
        result = []
        for d in range(2):
            x, y = make_data(split, d)
            result.append(float((model(x, d).argmax(1) == y).float().mean()))
        return result


def run(profile="pilot", output=Path("reports/grounded.json")):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    steps = {"smoke": 4, "pilot": 100, "standard": 220}[profile]
    rows = []
    for seed in SEEDS[:1 if profile == "smoke" else 5]:
        for name, width, shared in [("separate", 12, False), ("shared", 12, True),
                                    ("separate-byte-control", 7, False)]:
            start = time.perf_counter()
            torch.manual_seed(seed)
            model = Junction(width, shared)
            rng = torch.Generator().manual_seed(seed + 811)
            optimizer = torch.optim.Adam(model.parameters(), lr=.015)
            data = [make_data("train", d) for d in range(2)]
            trajectory = []
            for step in range(steps):
                loss = 0
                for d, (x, y) in enumerate(data):
                    idx = torch.randint(len(y), (32,), generator=rng)
                    loss += nn.functional.cross_entropy(model(x[idx], d), y[idx]) / 2
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                if step % 10 == 0 or step + 1 == steps:
                    trajectory.append([step + 1, float(loss.detach())])
            validation = scores(model, "validation")
            test = scores(model, "test")
            # Language-only continuation measures subsequent environment retention.
            for _ in range(30):
                x, y = data[1]
                idx = torch.randint(len(y), (32,), generator=rng)
                optimizer.zero_grad()
                nn.functional.cross_entropy(model(x[idx], 1), y[idx]).backward()
                optimizer.step()
            rows.append(dict(seed=seed, architecture=name, width=width,
                             parameters=sum(p.numel() for p in model.parameters()),
                             validation=validation, test=test, after_language=scores(model,"test"),
                             training_curve=trajectory, seconds=time.perf_counter()-start))
    receipt = dict(task="single-junction-v1", profile=profile, steps=steps, examples_per_step=64,
                   heldout_cases_per_domain=len(make_data("test",0)[1]),
                   source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   torch=torch.__version__, cpu=platform.processor(), rows=rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(receipt, indent=2))
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=["smoke","pilot","standard"], default="pilot")
    parser.add_argument("--output", type=Path, default=Path("reports/grounded.json"))
    args = parser.parse_args()
    run(args.profile, args.output)
