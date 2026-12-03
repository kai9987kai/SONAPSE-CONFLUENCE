"""Inventory bounded, existing checkouts without downloading source or weights."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def git(p,*args):
    return subprocess.check_output(["git","-C",str(p),*args],text=True).strip()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("collection",type=Path)
    args=p.parse_args()
    rows=[]
    for repo in sorted(args.collection.iterdir()):
        if not (repo/".git").exists(): continue
        readme=repo/"README.md"
        if not readme.is_file(): continue
        revision=git(repo,"rev-parse","HEAD")
        url=git(repo,"remote","get-url","origin").removesuffix(".git")
        files=[readme]+list(repo.glob("RESEARCH_INDEX.md"))+list(repo.glob("LICENSE*"))
        for name in ["exports/pico-1/manifest.json","exports/pico-1/model.pico"]:
            if (repo/name).exists():files.append(repo/name)
        body=readme.read_text(encoding="utf8",errors="replace")
        inventory=git(repo,"ls-tree","-r","--name-only","HEAD").splitlines()
        rows.append(dict(name=repo.name,url=url,commit=revision,
                         files={f.relative_to(repo).as_posix():sha(f) for f in files if f.is_file()},
                         license=next((f.name for f in files if f.name.startswith("LICENSE")),None),
                         class_="Exploratory evidence",scope="README and tracked artifact inventory; experiment claims require replay",
                         artifact_examples=[n for n in inventory if n.endswith((".npz",".safetensors",".pico",".jsonl",".pt",".sqlite",".parquet"))][:30],
                         hf_references=sorted(set(re.findall(r"https://huggingface\.co/[\w./-]+",body)))))
    Path("evidence/source_registry.json").write_text(json.dumps(rows,indent=2))
if __name__=="__main__":main()
