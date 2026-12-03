"""CPU experiments for two original, generated sequence tasks.

All runtimes use row vectors. Torch is imported only while training.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess
import time

import numpy as np

SPLITS = {"train": (3101, 1536), "validation": (5101, 192),
          "calibration": (7101, 256), "test": (9101, 384)}
VOCAB = "<start> ada bo cy di eli flo gus hal put red blue gold jade pearl pink gray teal in left right north south . where is ? <end>".split()
INDEX = {v: i for i, v in enumerate(VOCAB)}
NAMES = VOCAB[1:9]
OBJECTS = VOCAB[10:18]
PLACES = ["left", "right", "north", "south"]



def domain_metadata(domain):
    if domain == "language":
        return {"domain": domain, "vocabulary": VOCAB, "input_labels": VOCAB,
                "output_labels": VOCAB, "tokenization": "lowercase, whitespace-delimited",
                "start_token": "<start>", "end_token": "<end>"}
    if domain == "environment":
        return {"domain": domain,
                "input_labels": ["left sign", "right sign", "corridor", "junction",
                                 "light 1", "light 2", "light 3", "light 4"],
                "output_labels": ["left", "right"], "steps": 12}
    raise ValueError("Unknown domain")


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def language_rows(split):
    # A complete semantic pair (both objects and both locations) stays in one
    # partition across names and query choices. Hash canonical object ordering.
    import itertools
    rows = []
    choices = []
    for a, b in itertools.combinations(OBJECTS, 2):
        for p, q in itertools.product(PLACES, repeat=2):
            if p == q:
                continue
            key = " ".join((a, p, b, q)).encode()
            bucket = hashlib.sha256(key).digest()[0] % 16
            owner = "train" if bucket < 10 else list(SPLITS)[1 + (bucket-10)//2]
            if owner == split:
                choices.append((a, b, p, q))
    rng = np.random.default_rng(SPLITS[split][0])
    seen = set()
    while len(rows) < SPLITS[split][1]:
        a,b,p,q = choices[rng.integers(len(choices))]
        if rng.random() < .5:
            a,b,p,q = b,a,q,p
        names = rng.choice(NAMES, size=2, replace=False)
        obj, answer = (a,p) if rng.random() < .5 else (b,q)
        line = f"<start> {names[0]} put {a} in {p} . {names[1]} put {b} in {q} . where is {obj} ? {answer} <end>"
        if line not in seen:
            seen.add(line)
            rows.append([INDEX[w] for w in line.split()])
    return np.asarray(rows)


def dataset(domain, split, noise=0.0):
    if split not in SPLITS or not 0 <= noise <= 1:
        raise ValueError("Invalid split or noise probability")
    seed, count = SPLITS[split]
    if domain == "language":
        tokens = language_rows(split)
        return np.eye(len(VOCAB), dtype="f")[tokens[:, :-1]], tokens[:, 1:]
    if domain != "environment":
        raise ValueError("Expected environment or language")
    rng = np.random.default_rng(seed)
    target = rng.integers(2, size=count)
    x = np.zeros((count, 12, 8), dtype="f")
    # First three ticks show a persistent sign. Only the final tick requires a choice.
    # Independent corridor light patterns encode the individual trajectory.
    x[:, :, 4:] = rng.uniform(-1, 1, (count, 12, 4))
    x[:, -1, 3] = 1
    x[:, 3:-1, 2] = 1
    flips = np.random.default_rng(seed+100000).random((count, 3)) < noise
    x[np.arange(count)[:,None], np.arange(3), target[:,None] ^ flips] = 1
    labels = np.full((count, 12), -100)
    labels[:, -1] = target
    return x, labels


def causal_filter(x):
    """Running vote during contiguous sign readings, retaining current reading on ties."""
    out = x.copy()
    votes = np.zeros((len(x), 2))
    for t in range(x.shape[1]):
        sign = x[:, t, :2]
        active = sign.sum(1) > 0
        votes[~active] = 0
        votes += sign
        decisive = active & (votes[:,0] != votes[:,1])
        out[decisive,t,:2] = np.eye(2)[votes[decisive].argmax(1)]
    return out


def forward(weights, x):
    h = np.zeros((len(x), len(weights["bh"])), dtype=x.dtype)
    history = []
    for obs in x.transpose(1,0,2):
        h = np.tanh(obs @ weights["Wx"] + h @ weights["Wh"] + weights["bh"])
        history.append(h)
    states = np.stack(history, axis=1)
    return states @ weights["Wo"] + weights["bo"], states


def metrics(logits, labels):
    valid = labels >= 0
    z = logits[valid].astype("d")
    target = labels[valid]
    z -= z.max(1,keepdims=True)
    loss = (np.log(np.exp(z).sum(1)) - z[np.arange(len(z)),target]).mean()
    return {"loss": float(loss), "accuracy": float((z.argmax(1)==target).mean())}


def train(domain, seed, steps, hidden=32):
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    x,y = dataset(domain, "train")
    vx,vy = dataset(domain, "validation")
    outdim = 2 if domain=="environment" else len(VOCAB)
    shapes = {"Wx":(x.shape[2],hidden),"Wh":(hidden,hidden),"bh":(hidden,),
              "Wo":(hidden,outdim),"bo":(outdim,)}
    params = torch.nn.ParameterDict({
        k:torch.nn.Parameter(torch.randn(shape)*(.7/math.sqrt(shape[0])) if len(shape)==2 else torch.zeros(shape))
        for k,shape in shapes.items()})
    opt = torch.optim.Adam(params.parameters(),lr=.012)
    tx,ty = torch.from_numpy(x),torch.from_numpy(y).long()
    rng = np.random.default_rng(seed)
    curve = []
    start = time.perf_counter()
    for step in range(1,steps+1):
        ids = rng.choice(len(x),64,replace=False)
        h = torch.zeros((64,hidden))
        hist = []
        for obs in tx[ids].unbind(1):
            h = torch.tanh(obs @ params["Wx"] + h @ params["Wh"] + params["bh"])
            hist.append(h)
        logits = torch.stack(hist,1) @ params["Wo"] + params["bo"]
        loss = torch.nn.functional.cross_entropy(logits.flatten(0,1), ty[ids].flatten())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params.parameters(),1.)
        opt.step()
        if step in {1,steps} or step%50==0:
            w = {k:v.detach().numpy() for k,v in params.items()}
            curve.append({"step":step,"batch_loss":float(loss.detach()),
                          "validation":metrics(forward(w,vx)[0],vy)})
    return {k:v.detach().numpy() for k,v in params.items()},curve,time.perf_counter()-start


def save_json(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def paired(a,b,seed=223):
    diff = a.astype(float)-b.astype(float)
    draws = np.random.default_rng(seed).choice(diff,(2000,len(diff))).mean(1)
    return {"delta":float(diff.mean()),"ci95_episode_bootstrap":np.quantile(draws,[.025,.975]).tolist(),
            "wins":int((diff>0).sum()),"losses":int((diff<0).sum())}


def robustness(weights):
    rows = []
    for noise in (0,.01,.025,.05,.1,.2):
        x,y = dataset("environment","test",noise)
        truth = y[:,-1]
        def correct(obs):
            return forward(weights,obs)[0][:,-1].argmax(1)==truth
        raw,filtered = correct(x),correct(causal_filter(x))
        vote = x[:,:3,1].sum(1)>=2
        rows.append({"noise":noise,"raw":float(raw.mean()),"filtered":float(filtered.mean()),
                     "majority_oracle_free":float((vote==truth).mean()),"filter_minus_raw":paired(filtered,raw)})
    return rows


def transfer(source,target):
    x,y = dataset("environment","calibration")
    test,ty = dataset("environment","test")
    a,b = [forward(w,x)[1][:,-1].astype("d") for w in (source,target)]
    test_a = forward(source,test)[1][:,-1].astype("d")
    mean_a,mean_b = a.mean(0),b.mean(0)
    aa,bb = a-mean_a,b-mean_b
    u,s,vt = np.linalg.svd(aa.T @ bb,full_matrices=False)
    head = lambda hidden: hidden @ target["Wo"] + target["bo"]
    actual = ty[:,-1]
    outputs = {"unaligned":head(test_a),"full":head((test_a-mean_a)@(u@vt)+mean_b),
               "rank2":head((test_a-mean_a)@(u[:,:2]@vt[:2])+mean_b),
               "ridge_adapter":head((test_a-mean_a)@np.linalg.solve(aa.T@aa+.01*np.eye(a.shape[1]),aa.T@bb)+mean_b),
               "native":forward(target,test)[0][:,-1]}
    labels = np.eye(2)[y[:,-1]]
    ridge = np.linalg.solve(aa.T@aa+.01*np.eye(a.shape[1]),aa.T@(labels-labels.mean(0)))
    outputs["refit_readout"] = (test_a-mean_a)@ridge+labels.mean(0)
    return {"accuracy":{k:float((z.argmax(1)==actual).mean()) for k,z in outputs.items()},
            "full_minus_unaligned":paired(outputs["full"].argmax(1)==actual,outputs["unaligned"].argmax(1)==actual),
            "singular_values":s.tolist()}


def generate(w,prompt,limit=6):
    words = prompt.lower().split()
    if not words or any(token not in INDEX for token in words):
        raise ValueError("Use space-delimited words from exports/language-vocab.json")
    ids = [INDEX[token] for token in words]
    result = []
    for _ in range(limit):
        x = np.eye(len(VOCAB),dtype="f")[np.array(ids)[None,:]]
        token = int(forward(w,x)[0][0,-1].argmax())
        result.append(VOCAB[token])
        if VOCAB[token]=="<end>":
            break
        ids.append(token)
    return result


def language_eval(w):
    x,y = dataset("language","test")
    logits,_ = forward(w,x)
    train_x,train_y = dataset("language","train")
    counts = np.full((len(VOCAB),len(VOCAB)),.1)
    np.add.at(counts,(train_x.argmax(2).ravel(),train_y.ravel()),1)
    prob = np.log(counts/counts.sum(1,keepdims=True))
    answer_logits = logits[:,-2]
    prompts = x.argmax(2)
    swapped = prompts.copy()
    swapped[:,[5,11]] = swapped[:,[11,5]]
    alt = forward(w,np.eye(len(VOCAB),dtype="f")[swapped])[0][:,-2].argmax(1)
    other = np.where(y[:,-2]==prompts[:,5],prompts[:,11],prompts[:,5])
    examples=[]
    for idx in range(8):
        prompt=" ".join(VOCAB[t] for t in prompts[idx,:-1])
        examples.append({"prompt":prompt,"expected":VOCAB[y[idx,-2]],"generation":generate(w,prompt)})
    m=metrics(logits,y)
    return {"next_token":m,"bits_per_token":m["loss"]/math.log(2),"bigram":metrics(prob[prompts],y),
            "answer_exact_match":float((answer_logits.argmax(1)==y[:,-2]).mean()),
            "context_swap_both_correct":float(((alt==other)&(answer_logits.argmax(1)==y[:,-2])).mean()),
            "examples":examples}


def run(root=Path("."),steps=300,seeds=(11,23,37,53,71)):
    import torch
    root=Path(root)
    exports=root/"exports"
    exports.mkdir(parents=True,exist_ok=True)
    manifest={}
    for domain in ("language","environment"):
        manifest[domain]={}
        for split in SPLITS:
            x,y=dataset(domain,split)
            manifest[domain][split]={"seed":SPLITS[split][0],"examples":len(x),"input_sha256":digest(x),"label_sha256":digest(y)}
    save_json(root/"datasets/manifests/sequence-v1.json",manifest)
    save_json(exports/"language-vocab.json",VOCAB)
    try:
        commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True,stderr=subprocess.DEVNULL).strip()
    except (OSError,subprocess.CalledProcessError):
        commit=None
    config={"seeds":list(seeds),"steps":steps,"hidden":32,"batch_size":64,"optimizer":"Adam","lr":.012}
    report={"source_commit":commit,"source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "configuration":config,"configuration_sha256":hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest(),
            "python":platform.python_version(),"numpy":np.__version__,"torch":torch.__version__,
            "hardware":platform.processor(),"threads":1,"domains":{}}
    for domain in ("environment","language"):
        runs=[]
        first=None
        for seed in seeds:
            w,curve,seconds=train(domain,seed,steps)
            if first is None:
                first=w
                np.savez(exports/f"{domain}.npz",**w)
            x,y=dataset(domain,"test")
            r={"seed":seed,"training_seconds":seconds,"steps":steps,"examples_seen":steps*64,
               "parameters":sum(v.size for v in w.values()),"curve":curve,"test":metrics(forward(w,x)[0],y)}
            if domain=="environment":
                r["robustness"]=robustness(w)
                if seed!=seeds[0]:
                    r["alignment_to_first_seed"]=transfer(w,first)
            else:
                r["language"]=language_eval(w)
            runs.append(r)
        model=exports/f"{domain}.npz"
        report["domains"][domain]={"runs":runs,"export_seed":seeds[0],"npz_bytes":model.stat().st_size,
                                 "export_sha256":hashlib.sha256(model.read_bytes()).hexdigest()}
    save_json(root/"reports/study.json",report)
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--steps",type=int,default=300)
    p.add_argument("--seeds",type=int,nargs="+",default=[11,23,37,53,71])
    p.add_argument("--output",type=Path,default=Path("."))
    args=p.parse_args()
    if args.steps<1 or len(set(args.seeds))!=len(args.seeds):
        p.error("steps must be positive and seeds must be unique")
    run(args.output,args.steps,args.seeds)
