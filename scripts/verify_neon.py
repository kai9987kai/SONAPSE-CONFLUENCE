"""Build the audited MIT Neon runtime and compare two modes on recurrent traces."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import struct
import tempfile
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "native/neon"
PICO = ROOT / "evidence/imported/sonapse-pico"
sys.path.insert(0, str(PICO/"src/sonapse_pico"))
from runtime import PicoAgent


def with_half_biases(model, target):
    """Re-encode the four known bias tensors into portable FP16 for a regression."""
    raw = model.read_bytes()
    size = struct.unpack_from("<I",raw,8)[0]
    header = json.loads(raw[12:12+size])
    payload = bytearray(raw[(12+size+7)//8*8:-32])
    for tensor in header["tensors"]:
        if tensor["name"] in {"b_in","b_ih","b_hh","head_b"}:
            assert tensor["dtype"] == "f32"
            start = tensor["offset"]
            blob = np.frombuffer(payload[start:start+tensor["nbytes"]],"<f4").astype("<f2").tobytes()
            tensor.update(dtype="f16",offset=len(payload),nbytes=len(blob))
            payload.extend(blob)
    h = json.dumps(header,separators=(",",":")).encode()
    prefix = struct.pack("<4sHHI",b"PICO",1,0,len(h))+h
    body = prefix + bytes((-len(prefix))%8) + payload
    target.write_bytes(body + hashlib.sha256(body).digest())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cc", default=os.environ.get("CC","gcc"))
    ap.add_argument("--output", type=Path, default=ROOT/"evidence/neon_parity.json")
    args = ap.parse_args()
    compiler = shutil.which(args.cc)
    if not compiler:
        ap.error("A C99 compiler is needed. Set --cc or CC.")
    receipt = dict(compiler=subprocess.check_output([compiler,"--version"],text=True).splitlines()[0],
                   host=platform.platform(), timings="wall time includes process startup, load and I/O", models={})
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        executable = d/("verify.exe" if os.name == "nt" else "verify")
        subprocess.run([compiler,"-std=c99","-O2","-I",str(VENDOR/"src"),str(VENDOR/"verify.c"),
                        str(VENDOR/"src/pico_runtime.c"),"-lm","-o",str(executable)],check=True)
        released = PICO/"exports/pico-1/model.pico"
        half = d/"gru_half_biases.pico"
        with_half_biases(released, half)
        for model in [released, VENDOR/"fixtures/connectome_mixed.pico", half]:
            agent = PicoAgent(str(model))
            rows = {}
            for mode in ["packed","fp32"]:
                max_error = 0.
                matched = 0
                times = []
                for seed in range(3):
                    x = np.random.default_rng(seed).integers(0,2,(96, agent.cfg["in_dim"])).astype("f4")
                    agent.reset(1)
                    expected = []
                    for row in x:
                        agent.step(row)
                        expected.append(agent.logits[0].copy())
                    x.tofile(d/"input")
                    start = time.perf_counter()
                    output = subprocess.check_output([str(executable),str(model),mode,str(d/"input"),str(d/"output")],text=True)
                    times.append(time.perf_counter()-start)
                    count, weight, state = map(int, output.split())
                    if count != len(x): raise ValueError("Native trace has wrong length")
                    actual = np.fromfile(d/"output","f4").reshape(np.shape(expected))
                    np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-5)
                    max_error = max(max_error,float(abs(actual-expected).max()))
                    matched += int(sum(actual.argmax(1) == np.argmax(expected,axis=1)))
                if matched != 288: raise ValueError("Native/Python argmax mismatch")
                rows[mode] = dict(steps=288, action_matches=matched, max_abs_logit_error=max_error,
                                  weight_bytes=weight, state_bytes=state, seconds_per_96_steps=times)
            receipt["models"][model.name] = dict(sha256=hashlib.sha256(model.read_bytes()).hexdigest(), modes=rows)
    args.output.write_text(json.dumps(receipt,indent=2)+"\n")
    print(json.dumps(receipt["models"]))


if __name__ == "__main__":
    main()
