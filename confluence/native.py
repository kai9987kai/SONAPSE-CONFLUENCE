"""Build one trusted model into a C99 executable and check sequential inference."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np

from confluence.study import dataset, forward


def run(domain="environment"):
    root = Path(__file__).resolve().parents[1]
    build = root / "build" / domain
    build.mkdir(parents=True, exist_ok=True)
    compiler = os.getenv("CC") or shutil.which("gcc") or shutil.which("clang")
    if not compiler and os.name == "nt":
        compiler = next((str(p) for p in (Path("C:/msys64/ucrt64/bin/gcc.exe"),
                          Path("C:/msys64/mingw64/bin/gcc.exe")) if p.exists()), None)
    if not compiler:
        raise SystemExit("Set CC to a C99 compiler path")
    model = root / "exports" / (domain+".npz")
    with np.load(model, allow_pickle=False) as archive:
        w = dict(archive)
    dims = [len(w["Wx"]),len(w["bh"]),len(w["bo"])]
    lines = [f"#define {k} {v}" for k,v in zip("DHK",dims)]
    for k in ["Wx","Wh","bh","Wo","bo"]:
        values = ",".join(float(v).hex()+"f" for v in w[k].ravel())
        lines.append(f"static const float {k}[]={{"+values+"};")
    (build/"model.h").write_text("\n".join(lines))
    binary = build/("runner.exe" if os.name=="nt" else "runner")
    env = dict(os.environ)
    env["PATH"] = str(Path(compiler).parent) + os.pathsep + env["PATH"]
    subprocess.run([compiler,"-std=c99","-O2","-Wall","-Wextra","-I",str(build),
                    str(root/"native/runner.c"),"-lm","-o",str(binary)],check=True,env=env)
    x = dataset(domain,"test")[0][:32]
    target = forward(w,x)[0]
    feed = "\n".join(str(int(t==0))+" "+" ".join(map(str,row))
                     for seq in x for t,row in enumerate(seq))
    proc = subprocess.run([str(binary)],input=feed,text=True,capture_output=True,check=True,env=env)
    actual = np.fromstring(proc.stdout,sep=" ").reshape(target.shape)
    np.testing.assert_allclose(actual,target,rtol=1e-4,atol=2e-5)
    timings=[float(subprocess.check_output([str(binary),"--benchmark"],env=env).split()[0])
             for _ in range(5)]
    receipt=dict(domain=domain, compiler=subprocess.check_output([compiler,"--version"],text=True,env=env).splitlines()[0],
                 model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(), shapes=list(target.shape),
                 max_logit_error=float(np.max(np.abs(actual-target))),weight_bytes=sum(a.nbytes for a in w.values()),
                 state_bytes=dims[1]*4,scratch_next_state_bytes=dims[1]*4,
                 executable_bytes=binary.stat().st_size, seconds_per_step=timings,iterations_per_trial=100000)
    path=root/"reports"/("native_"+domain+".json")
    path.write_text(json.dumps(receipt,indent=2))
    return receipt


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("domain",choices=["environment","language"],nargs="?",default="environment")
    print(run(p.parse_args().domain))
