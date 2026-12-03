"""Run the release experiments from the repository root."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def read(file):
    return json.loads(Path(file).read_text(encoding="utf-8-sig"))


def verify():
    records=read("evidence/release_manifest.json")
    for name,record in records["artifacts"].items():
        data=Path(name).read_bytes()
        if len(data)!=record["bytes"] or hashlib.sha256(data).hexdigest()!=record["sha256"]:
            raise SystemExit(f"Artifact integrity failure: {name}")
    print(f"Verified {len(records['artifacts'])} artifacts.")


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    sub.add_parser("inspect-sources")
    rep=sub.add_parser("reproduce")
    rep.add_argument("experiment",choices=["pico"])
    train=sub.add_parser("train")
    train.add_argument("--config",default="configs/recurrent.json")
    comp=sub.add_parser("compress")
    comp.add_argument("--method",choices=["capa"],default="capa")
    comp.add_argument("--budget-kib",type=float,default=256)
    ev=sub.add_parser("evaluate")
    ev.add_argument("--suite",choices=["robustness","language","grounded"],required=True)
    sub.add_parser("align")
    exp=sub.add_parser("export")
    exp.add_argument("--format",choices=["confluence","browser","pico"],default="confluence")
    bench=sub.add_parser("benchmark")
    bench.add_argument("--runtime",choices=["c99","browser"],default="c99")
    sub.add_parser("report")
    sub.add_parser("verify")
    serv=sub.add_parser("serve")
    serv.add_argument("--port",type=int,default=8765)
    args=p.parse_args(argv)
    cmd=args.command
    if cmd=="inspect-sources":
        print(json.dumps(read("evidence/source_registry.json"),indent=2))
    elif cmd=="reproduce":
        subprocess.run([sys.executable,"scripts/reproduce_pico.py","--output","build/pico_replay.json"],check=True)
    elif cmd=="train":
        from confluence.study import run
        cfg=read(args.config)
        if set(cfg)!={"steps","seeds"} or type(cfg["steps"])!=int or cfg["steps"]<=0 or not cfg["seeds"] or any(type(s)!=int for s in cfg["seeds"]) or len(set(cfg["seeds"]))!=len(cfg["seeds"]):
            p.error("config requires positive integer steps and distinct integer seeds")
        run(steps=cfg["steps"],seeds=cfg["seeds"])
    elif cmd=="compress" or (cmd=="export" and args.format=="confluence"):
        from confluence.capa import main as compress
        compress(["--budget-kib",str(getattr(args,"budget_kib",256))])
    elif cmd=="export" and args.format=="pico":
        p.error("PICO v1 requires the upstream supported architecture. Use reproduce pico for the bundled PICO baseline or export --format confluence for trained Elman models.")
    elif (cmd=="export" and args.format=="browser") or (cmd=="benchmark" and args.runtime=="browser"):
        from confluence.workbench import build
        print(build())
    elif cmd=="benchmark":
        from confluence.native import run
        for domain in ("environment","language"):
            print(run(domain))
    elif cmd=="evaluate":
        if args.suite=="grounded":
            from confluence.grounded import run
            run("standard")
        else:
            import numpy as np
            from confluence.study import robustness, language_eval
            lang=args.suite=="language"
            w=dict(np.load("exports/"+("language" if lang else "environment")+".npz"))
            print(json.dumps((language_eval if lang else robustness)(w),indent=2))
    elif cmd=="align":
        from confluence.study import train,transfer
        target=train("environment",11,300)[0]
        source=train("environment",23,300)[0]
        print(json.dumps(transfer(source,target),indent=2))
    elif cmd=="verify":
        verify()
    elif cmd=="report":
        from confluence.publication import build
        build()
    elif cmd=="serve":
        from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
        from functools import partial
        with ThreadingHTTPServer(("127.0.0.1",args.port),partial(SimpleHTTPRequestHandler,directory="web")) as http:
            print(f"Workbench on http://127.0.0.1:{http.server_port}",flush=True)
            http.serve_forever()


if __name__=="__main__":
    main()
