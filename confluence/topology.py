"""Compare locally parameterised sparse recurrence with a standard GRU."""
import argparse
import hashlib
import io
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .study import dataset, save_json


class Controller(nn.Module):
    def __init__(self,kind,width):
        super().__init__()
        self.kind=kind
        self.h=width
        if kind=="gru":
            self.gru=nn.GRU(8,width,batch_first=True)
        else:
            # Four directed inputs per neuron. Offset one guarantees that every
            # neuron can reach every other neuron even at the smallest width.
            edge=torch.stack([(torch.arange(width)-k)%width for k in (1,3,5,7)],1)
            self.register_buffer("edges",edge)
            self.edge_weights=nn.Parameter(torch.randn(width,4)*.25)
            self.encoder=nn.Linear(8,width*(2 if kind=="compartment" else 1))
        self.head=nn.Linear(width,2)

    def forward(self,x):
        if self.kind=="gru":
            seq,_=self.gru(x)
            return self.head(seq[:,-1])
        h=x.new_zeros((len(x),self.h))
        adaptation=h
        for u in self.encoder(x).unbind(1):
            messages=h[:,self.edges]*self.edge_weights
            if self.kind=="compartment":
                dendrite,gate=u.chunk(2,dim=1)
                # Two dendritic compartments integrate signed incoming signals.
                exc=torch.tanh(messages[:,:,:2].sum(2)+dendrite)
                inh=torch.tanh(messages[:,:,2:].sum(2)-adaptation)
                gate=gate.sigmoid()
                h=gate*h+(1-gate)*torch.tanh(exc+inh)
                adaptation=.8*adaptation+.2*h
            else:
                h=torch.tanh(messages.sum(2)+u)
        return self.head(h)


def package(model):
    buf=io.BytesIO()
    arrays={k:v.detach().numpy() for k,v in model.state_dict().items()}
    if "edges" in arrays:
        arrays["edges"]=arrays["edges"].astype("uint16")
    np.savez(buf,**arrays)
    return buf.getvalue()


def costs(kind,h):
    model=Controller(kind,h)
    # Count only weight multiplies, once at each timestep, then terminal readout.
    # Distinguish extra elementwise gating, nonlinearities, and sparse gathers
    # using separately measured end-to-end latency.
    if kind=="gru":
        weighted_ops=3*h*(8+h)
    else:
        weighted_ops=h*(4+(16 if kind=="compartment" else 8))
    return {"parameters":sum(p.numel() for p in model.parameters()),
            "npz_bytes":len(package(model)),"weight_multiplications":12*weighted_ops+2*h}


def tensors(split,noise=0):
    x,y=dataset("environment",split,noise)
    return torch.from_numpy(x),torch.tensor(y[:,-1],dtype=torch.long)


def measure(model,test):
    with torch.inference_mode():
        return [float((model(x).argmax(1)==y).float().mean()) for x,y in test]


def fit(kind,h,seed,steps,train,validation,tests):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    model=Controller(kind,h)
    optimizer=torch.optim.Adam(model.parameters(),lr=.012)
    curve=[]
    x,y=train
    start=time.perf_counter()
    for step in range(1,steps+1):
        ids=rng.choice(len(x),64,replace=False)
        logits=model(x[ids])
        loss=nn.functional.cross_entropy(logits,y[ids])
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        optimizer.step()
        if step%50==0:
            curve.append({"step":step,"loss":float(loss.detach()),"validation":measure(model,[validation])[0]})
    elapsed=time.perf_counter()-start
    with torch.inference_mode():
        one=tests[0][0][:1]
        for _ in range(8):
            model(one)
        times=[]
        for _ in range(41):
            tic=time.perf_counter_ns()
            model(one)
            times.append((time.perf_counter_ns()-tic)/1000)
    return {"seed":seed,"training_seconds":elapsed,"curve":curve,"accuracy":measure(model,tests),
            "sequence_us_p50":float(np.median(times)),"sequence_us_p95":float(np.quantile(times,.95))},model


def run(root,steps):
    torch.set_num_threads(1)
    train=tensors("train")
    validation=tensors("validation")
    noise=[0,.05,.2]
    tests=[tensors("test",n) for n in noise]
    ref=costs("gru",12)
    choices={("gru",12):["reference"]}
    for kind in ("sparse","compartment"):
        candidates={h:costs(kind,h) for h in range(8,120)}
        for metric in ref:
            best=min(candidates,key=lambda h:abs(candidates[h][metric]-ref[metric]))
            choices.setdefault((kind,best),[]).append(metric)
    results=[]
    for (kind,h),matched in choices.items():
        record={"kind":kind,"width":h,"matching":matched,"cost":costs(kind,h),"runs":[]}
        for seed in (11,23,37,53,71):
            run,model=fit(kind,h,seed,steps,train,validation,tests)
            record["runs"].append(run)
            if seed==11:
                path=root/"exports"/f"topology-{kind}-{h}.npz"
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_bytes(package(model))
                record["model_sha256"]=hashlib.sha256(path.read_bytes()).hexdigest()
        results.append(record)
        save_json(root/"reports/topology.json",{"noise":noise,"steps":steps,"batch":64,
                  "single_thread":True,"runtime":"torch "+torch.__version__,"platform":platform.platform(),"results":results})
    by_metric=[]
    for item in results:
        runs=item["runs"]
        average=np.mean([r["accuracy"] for r in runs],axis=0)
        latency=np.median([r["sequence_us_p50"] for r in runs])
        c=item["cost"]
        by_metric.append(f"| {item['kind']} {item['width']} | {', '.join(item['matching'])} | {c['parameters']} | {c['npz_bytes']} | {c['weight_multiplications']} | "+" | ".join(f"{p:.3f}" for p in average)+f" | {latency:.0f} |")
    report="""# Recurrent topology comparison

Five independently trained seeds per configuration saw the same 64 trajectories at each optimisation step. Only the recurrent initialisation and minibatch seed varied across replicates. The clean-only training task supplies three repeated sign cues followed by eight distractor frames and a binary choice. The test set contains 384 held-out trajectories reused across noise levels. Noise flips each sign observation independently. Both models and widths were fixed without using validation or test outcomes.

| Core and width | Closest budget | Parameters | NPZ bytes | Weight multiplies/episode | Clean | 5% | 20% | Median latency (µs) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
"""+"\n".join(by_metric)+"""

Accuracy is the mean across seeds. Each latency is the median across seeds of 41 warmed, single-episode forward passes through the local single-threaded PyTorch CPU runtime. The dense GRU uses a fused implementation. The sparse and two-compartment models use indexed tensor operations. Multiplication counts cover weights. Gates, additions, gathers, nonlinearities and runtime overhead also affect deployment cost. NPZ bytes include tensor headers and explicit 16-bit edge indices. Runtime code and the PyTorch installation are excluded.

For each candidate architecture we searched widths 8 through 119 for the closest parameter count, complete weight-file size or weight multiplies to the reference width-12 GRU. The selected widths can differ across objectives. Model topologies are engineering abstractions. The study measures a synthetic delayed binary decision and does not establish general navigation performance or biological fidelity.

Reproduce with `python -m confluence.topology`. Raw seed outcomes, timing samples summarised per seed, validation curves and export hashes are in `reports/topology.json`.
"""
    (root/"reports/TOPOLOGY_REPORT.md").write_text(report,encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=Path("."))
    parser.add_argument("--steps",type=int,default=150)
    args=parser.parse_args()
    if args.steps<1:
        parser.error("positive step count required")
    run(args.output,args.steps)
