"""Build offline data and compare JS logits with the NumPy trajectory."""
import json
from pathlib import Path
import shutil
import subprocess
import numpy as np
from confluence.study import dataset, forward, VOCAB


def build(root=Path(".")):
    bundle = {"models": {}, "reports": {}}
    parity = {}
    for domain in ("environment", "language"):
        w = dict(np.load(root/"exports"/(domain+".npz"), allow_pickle=False))
        x,y = dataset(domain,"test")
        inputs = VOCAB if domain=="language" else ["left sign","right sign","corridor","junction"]+[f"light {i+1}" for i in range(4)]
        outputs = VOCAB if domain=="language" else ["left","right"]
        item=dict(weights={k:v.tolist() for k,v in w.items()}, inputs=inputs, outputs=outputs,
                  description="FP32 exported weights evaluated one observation at a time.",
                  examples=[dict(x=a.tolist(),y=b.tolist()) for a,b in zip(x[:8],y[:8])])
        bundle["models"][domain]=item
        if not shutil.which("node"):
            raise SystemExit("Node.js is needed to verify the offline bundle")
        runner = """
const api=require('./web/runtime.js'),p=JSON.parse(require('fs').readFileSync(0,'utf8'));
console.log(JSON.stringify(p.examples.map(e=>{let h=p.weights.bh.map(()=>0);
return e.x.map(x=>{const z=api.step(p.weights,x,h);h=z.hidden;return z.logits})})));
"""
        r=subprocess.run(["node","-e",runner],cwd=root,input=json.dumps(item),text=True,capture_output=True,check=True)
        actual=np.asarray(json.loads(r.stdout))
        expected=forward(w,x[:8])[0]
        np.testing.assert_allclose(actual,expected,atol=2e-5,rtol=1e-4)
        parity[domain]=dict(shape=list(actual.shape),max_logit_error=float(np.max(np.abs(actual-expected))))
    (root/"reports/browser.json").write_text(json.dumps(parity,indent=2))
    for path in sorted((root/"reports").glob("*.json")):
        bundle["reports"][path.stem]=json.loads(path.read_text(encoding="utf-8-sig"))
    bundle["reports"]["argon_fresh"]=json.loads((root/"evidence/argon_fresh.json").read_text())
    (root/"web/data.js").write_text("globalThis.studyBundle="+json.dumps(bundle,separators=(",",":"))+";\n",encoding="utf-8")
    return parity
