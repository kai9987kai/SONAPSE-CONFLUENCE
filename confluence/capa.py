"""Measured one-tensor interventions and exact multiple-choice budget allocation."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .portable import MODES, NAMES, decode_tensor, dumps, encode_tensor, json_bytes, loads


def options(weights, objective):
    """A candidate's local price includes its mode string inside the manifest."""
    reference = objective(weights)
    table = {}
    for k in NAMES:
        choices = []
        for mode in MODES:
            encoded = encode_tensor(weights[k], mode)
            candidate = dict(weights)
            candidate[k] = decode_tensor(encoded, weights[k].shape, mode)
            choices.append({"mode": mode, "bytes": len(encoded)+len(json_bytes(mode)),
                            "delta_loss": objective(candidate) - reference})
        table[k] = choices
    return table


def frontier(states):
    """Remove states dominated in both size and estimated loss."""
    best = float("inf")
    keep = []
    for cost, loss, path in sorted(states):
        if loss < best:
            keep.append((cost, loss, path))
            best = loss
    return keep


def allocate(table, available, algorithm):
    menus = [frontier((c["bytes"], c["delta_loss"], c["mode"]) for c in table[k]) for k in NAMES]
    if sum(menu[0][0] for menu in menus) > available:
        raise ValueError("budget too small even for the minimum package")
    if algorithm == "dp":
        states = [(0, 0., ())]
        for menu in menus:
            states = frontier((cost + extra, loss + penalty, modes + (mode,))
                              for cost, loss, modes in states for extra, penalty, mode in menu
                              if cost + extra <= available)
        chosen = min(states, key=lambda row: (row[1], row[0]))[2]
    elif algorithm == "greedy":
        indices = [0] * len(menus)
        remaining = available - sum(menu[0][0] for menu in menus)
        while True:
            upgrades = []
            for i, menu in enumerate(menus):
                old_cost, old_loss, _ = menu[indices[i]]
                for j in range(indices[i]+1, len(menu)):
                    new_cost, new_loss, _ = menu[j]
                    price = new_cost - old_cost
                    if price <= remaining:
                        upgrades.append(((old_loss-new_loss)/price, -price, i, j))
            if not upgrades:
                break
            _, negative_price, i, j = max(upgrades)
            indices[i] = j
            remaining += negative_price
        chosen = [menu[j][2] for menu, j in zip(menus, indices)]
    else:
        raise ValueError("unknown allocation algorithm")
    return dict(zip(NAMES, chosen))


def run(root, domain, budget_kib):
    from . import study
    src = root / "exports" / (domain + ".npz")
    with np.load(src, allow_pickle=False) as archive:
        weights = {k: archive[k] for k in NAMES}
    metadata = {"domain": domain, "adapter": study.domain_metadata(domain)}
    noise_values = [0., 0.2] if domain == "environment" else [0.]
    sets = {split: [(p, *study.dataset(domain, split, noise=p)) for p in noise_values]
            for split in ("calibration", "test")}

    def evaluate(candidate, split):
        return {str(p): study.metrics(study.forward(candidate, x)[0], y)
                for p, x, y in sets[split]}

    def objective(candidate):
        return float(np.mean([v["loss"] for v in evaluate(candidate, "calibration").values()]))

    table = options(weights, objective)
    rows = []
    packages = {}
    def record(label, modes, budget):
        pkg = dumps(weights, modes, metadata)
        decoded, _ = loads(pkg)
        if budget is not None and len(pkg) > budget:
            raise AssertionError("package exceeds budget")
        row = {"method": label, "budget_bytes": budget, "package_bytes": len(pkg),
               "sha256": hashlib.sha256(pkg).hexdigest(), "modes": modes,
               "calibration_loss": objective(decoded), "test": evaluate(decoded, "test")}
        rows.append(row)
        packages[label] = pkg
        return row

    uniform = {}
    for mode in MODES[1:]:
        uniform[mode] = record(mode, dict.fromkeys(NAMES, mode), None)
    zero = dict.fromkeys(NAMES, "zero")
    fixed = len(dumps(weights, zero, metadata)) - len(NAMES)*len(json_bytes("zero"))
    budgets = {"row4": uniform["row4"]["package_bytes"], "int8": uniform["int8"]["package_bytes"],
               "deployment": int(budget_kib*1024)}
    for label, budget in budgets.items():
        for algo in ("greedy", "dp"):
            modes = allocate(table, budget-fixed, algo)
            record(label+"_"+algo, modes, budget)
    comparisons = []
    # Bootstrap whole paired sequences to retain dependence among token targets.
    for control in ("row4", "int8"):
        controls = [r for r in uniform.values() if r["package_bytes"] <= budgets[control]]
        matched = min(controls,key=lambda r:(r["calibration_loss"],r["package_bytes"]))
        baseline,_ = loads(packages[matched["method"]])
        adapted,_ = loads(packages[control+"_dp"])
        for noise,x,y in sets["test"]:
            def case_metrics(w):
                logits = study.forward(w,x)[0].astype("f8")
                logits -= logits.max(axis=-1,keepdims=True)
                labels = np.maximum(y,0)
                loss = np.log(np.exp(logits).sum(-1))-np.take_along_axis(logits,labels[...,None],-1)[...,0]
                valid = y>=0
                return np.column_stack(((loss*valid).sum(1)/valid.sum(1),
                                        ((logits.argmax(-1)==y)*valid).sum(1)/valid.sum(1)))
            delta = case_metrics(adapted)-case_metrics(baseline)
            rng = np.random.default_rng(801)
            draws = delta[rng.integers(len(y),size=(2000,len(y)))].mean(1)
            comparisons.append({"budget":control,"baseline":matched["method"],"candidate":control+"_dp",
                                "noise":noise,"metrics":["loss_nats","accuracy"],
                                "paired_mean_delta":delta.mean(0).tolist(),
                                "paired_interval_95":np.quantile(draws,[.025,.975],axis=0).tolist()})
    eligible = [row for row in rows if row["package_bytes"] <= budgets["deployment"]]
    selected = min(eligible, key=lambda r: (r["calibration_loss"],r["package_bytes"],r["method"]))
    dest = root / "exports" / (domain+".cfl")
    dest.write_bytes(packages[selected["method"]])
    return {"domain": domain, "checkpoint_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
            "fixed_bytes": fixed, "paired_comparisons": comparisons, "options": table, "methods": rows, "budgets": budgets,
            "selected_by_calibration": selected["method"], "export": dest.name,
            "noise_probabilities": noise_values}


def main(args=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--budget-kib", type=float, default=256)
    parser.add_argument("--method", choices=["capa"], default="capa")
    opts = parser.parse_args(args)
    reports = opts.root/"reports"
    reports.mkdir(exist_ok=True)
    results = [run(opts.root, domain, opts.budget_kib) for domain in ("environment", "language")]
    out = {"schema": 1, "objective": "mean held-in calibration cross entropy in nats",
           "trials": results}
    (reports/"compression.json").write_text(json.dumps(out, indent=2, allow_nan=False)+"\n", encoding="utf8")
    for result in results:
        print(result["domain"],result["selected_by_calibration"],result["export"])


if __name__ == "__main__":
    main()

