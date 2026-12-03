"""Explicit associative memory for the generated two-fact dialogue task.

At a question mark use the preceding token as query. Any previous pair of tokens
at distance two supplies a key/value, including irrelevant pairs. Training fits
only a query/key compatibility table using answer likelihood.
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from .study import INDEX, VOCAB, language_rows, paired, save_json


def memory_distribution(table, prefix):
    if prefix.shape[1] < 4:
        raise ValueError("The memory requires at least four prefix tokens")
    keys = prefix[:, :-3]
    values = prefix[:, 2:-1]
    query = prefix[:, -2]
    scores = table[query[:, None], keys].astype("d")
    scores -= scores.max(1,keepdims=True)
    attention = np.exp(scores)
    attention /= attention.sum(1,keepdims=True)
    probs = np.zeros((len(query),len(VOCAB)))
    np.add.at(probs, (np.arange(len(query))[:,None],values),attention)
    return probs


def fit(rows,seed,steps=150):
    import torch
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    table = torch.nn.Parameter(.02*torch.randn(len(VOCAB),len(VOCAB)))
    opt = torch.optim.Adam([table],lr=.20)
    rng = np.random.default_rng(seed)
    ids = torch.tensor(rows,dtype=torch.long)
    for _ in range(steps):
        mini = ids[rng.choice(len(rows),64,replace=False)]
        # Full rows end with '? answer <end>'.
        prefix,answer = mini[:,:-2],mini[:,-2]
        weights = table[prefix[:,-2,None],prefix[:,:-3]].softmax(1)
        correct = prefix[:,2:-1] == answer[:,None]
        loss = -((weights*correct).sum(1).clamp_min(1e-20).log()).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return table.detach().numpy()


def run(root):
    train,test = (language_rows(s) for s in ("train","test"))
    prefix,truth = test[:,:-2],test[:,-2]
    swap = prefix.copy()
    swap[:,[5,11]] = swap[:,[11,5]]
    alt = np.where(truth==prefix[:,5],prefix[:,11],prefix[:,5])
    masked = prefix.copy()
    masked[:,-2] = INDEX["?"]
    results=[]
    for seed in (11,23,37,53,71):
        w = fit(train,seed)
        prob = memory_distribution(w,prefix)
        pred = prob.argmax(1)
        alt_pred = memory_distribution(w,swap).argmax(1)
        ctrl = memory_distribution(w,masked).argmax(1)
        results.append({"seed":seed,"answer_accuracy":float((pred==truth).mean()),
                        "answer_bits":float(-np.log2(prob[np.arange(len(truth)),truth]).mean()),
                        "swap_both_correct":float(((pred==truth)&(alt_pred==alt)).mean()),
                        "masked_query_accuracy":float((ctrl==truth).mean()),
                        "query_effect":paired(pred==truth,ctrl==truth)})
        if seed==11:
            folder=root/"exports"
            folder.mkdir(parents=True,exist_ok=True)
            np.savez(folder/"language-pointer.npz",query_key=w)
    model=root/"exports/language-pointer.npz"
    report={"protocol":"Structured question suffix, learned lookup table, key/value lag two. Scores only answer slot.",
            "seeds":results,"model_sha256":hashlib.sha256(model.read_bytes()).hexdigest(),
            "package_npz_bytes":model.stat().st_size,
            "runtime_requires_vocab":True,"train_steps":150,"batch_size":64}
    save_json(root/"reports/language-pointer.json",report)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,default=Path("."))
    run(p.parse_args().output)
