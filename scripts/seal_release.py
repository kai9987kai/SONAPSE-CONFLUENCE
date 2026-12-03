from pathlib import Path
import hashlib,json
root=Path(".")
folders=["exports","datasets","reports","native","web","evidence"]
records={}
for folder in folders:
    for p in sorted(Path(folder).rglob("*")):
        if not p.is_file() or "__pycache__" in p.parts or p.name=="release_manifest.json":continue
        d=p.read_bytes()
        records[p.as_posix()]={"sha256":hashlib.sha256(d).hexdigest(),"bytes":len(d)}
Path("evidence/release_manifest.json").write_text(json.dumps({"schema":1,"artifacts":records},indent=2)+"\n")
