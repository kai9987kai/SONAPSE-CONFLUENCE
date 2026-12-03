"""Paired held-out replay of PICO-1 under controlled, independent sensor noise."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np

from confluence.perception import LocalBelief
from confluence.study import paired


def run(root=Path("."),start=2200000,count=128,source=None):
    upstream=source or root/"evidence/imported/sonapse-pico"
    sys.path.insert(0,str((upstream/"src/sonapse_pico").resolve()))
    from env import GridWorld
    from runtime import PicoAgent
    model=upstream/"exports/pico-1/model.pico"
    rows=[]
    for noise in (0,.01,.025,.05,.1,.2):
        results={}
        for condition in ("raw","belief"):
            envs=[GridWorld(s,noise=noise) for s in range(start,start+count)]
            policy=PicoAgent(str(model))
            policy.reset(count)
            belief=LocalBelief(count)
            started=time.perf_counter()
            for _ in range(60):
                obs=np.stack([e.obs() for e in envs])
                a=policy.step(belief.step(obs) if condition=="belief" else obs)
                for e,i in zip(envs,a):
                    if not e.done: e.step(int(i))
            results[condition]=dict(success=[int(e.success) for e in envs],
                                     collected=[int(e.collected) for e in envs],seconds=time.perf_counter()-started)
        wins=np.array(results["belief"]["success"],bool)
        baseline=np.array(results["raw"]["success"],bool)
        rows.append(dict(noise=noise,conditions=results,paired=paired(wins,baseline)))
    receipt=dict(seeds=[start,start+count-1],primary_noise=.05,model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
                 source_sha256=hashlib.sha256(Path(__file__).with_name("perception.py").read_bytes()).hexdigest(),rows=rows)
    (root/"reports/pico_fresh.json").write_text(json.dumps(receipt,indent=2))
    return receipt


if __name__=="__main__":
    run()
