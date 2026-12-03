"""Compile and exercise the C99 mixed-precision kernel with a validated host loader."""
import argparse
import ctypes as ct
import hashlib
import json
import os
import platform
from pathlib import Path
import shutil
import subprocess
from time import perf_counter_ns

import numpy as np

from .portable import MODES, NAMES, decode_tensor, dumps, loads, predict, sections

FLOATP = ct.POINTER(ct.c_float)


class Tensor(ct.Structure):
    _fields_ = [("data", ct.c_void_p), ("mode", ct.c_int), ("rows", ct.c_int), ("cols", ct.c_int)]


def compile_kernel(output, source):
    compiler = os.environ.get("CC") or shutil.which("gcc") or shutil.which("clang")
    if not compiler and os.name == "nt":
        compiler = next((str(p) for p in (Path("C:/msys64/ucrt64/bin/gcc.exe"),
                         Path("C:/Program Files/LLVM/bin/clang.exe")) if p.is_file()), None)
    if not compiler:
        raise RuntimeError("Set CC to a GCC-compatible C99 compiler")
    flags = ["-std=c99","-O2","-fno-fast-math","-ffp-contract=off","-shared"]
    if os.name != "nt":
        flags.append("-fPIC")
    env = os.environ.copy()
    env["PATH"] = str(Path(compiler).parent)+os.pathsep+env.get("PATH","")
    subprocess.run([compiler,*flags,str(source),"-o",str(output),"-lm"], check=True,env=env)
    version = subprocess.check_output([compiler,"--version"],text=True,env=env).splitlines()[0]
    return version,flags


class Packed:
    def __init__(self, blob, lib):
        if not isinstance(blob,bytes):
            raise ValueError("immutable package required")
        tensors,self.metadata = sections(blob)
        # Validate values transiently one tensor at a time. The C kernel retains
        # the original immutable package as its only backing weight allocation.
        self.blob = blob
        self.refs = ct.c_char_p(blob)
        address = ct.cast(self.refs,ct.c_void_p).value
        self.desc = (Tensor*len(NAMES))()
        offset = len(blob)-32-sum(len(t[2]) for t in tensors.values())
        for i,k in enumerate(NAMES):
            shape,mode,raw = tensors[k]
            decode_tensor(raw,shape,mode)
            rows,cols = (1,shape[0]) if len(shape)==1 else shape
            self.desc[i] = Tensor(address+offset,MODES.index(mode),rows,cols)
            offset += len(raw)
        self.step = lib.confluence_step
        self.step.argtypes = [ct.POINTER(Tensor),FLOATP,FLOATP,FLOATP,FLOATP]
        self.step.restype = None

    def predict(self, x):
        x = np.ascontiguousarray(x,dtype="f4")
        if x.ndim!=2 or x.shape[1]!=self.desc[0].rows:
            raise ValueError("input width mismatch")
        states = [np.zeros(self.desc[0].cols,dtype="f4") for _ in range(2)]
        pointers = [s.ctypes.data_as(FLOATP) for s in states]
        out = np.empty((len(x),self.desc[3].cols),dtype="f4")
        for t,obs in enumerate(x):
            self.step(self.desc,obs.ctypes.data_as(FLOATP),pointers[t%2],pointers[(t+1)%2],
                      out[t].ctypes.data_as(FLOATP))
        return out,states[len(x)%2]


def timings(fn, x):
    fn(x)
    samples = []
    for _ in range(41):
        start = perf_counter_ns()
        fn(x)
        samples.append(perf_counter_ns()-start)
    return {"median_sequence_us":float(np.median(samples)/1000),
            "p90_sequence_us":float(np.percentile(samples,90)/1000),"samples":len(samples)}


def main(args=None):
    from . import study
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("."))
    opts = parser.parse_args(args)
    root = opts.root
    source = Path(__file__).resolve().parents[1]/"native/src/step.c"
    receipt = {"schema":1, "hardware":platform.processor(),"platform":platform.platform(),
               "numpy":np.__version__, "source_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),
               "timing":"batch-one sequence including Python wrapper and output allocation; one warmup",
               "comparisons":[]}
    build = root/"build"/"native"
    build.mkdir(parents=True,exist_ok=True)
    libfile = build/("step.dll" if os.name=="nt" else "step.so")
    receipt["compiler"],receipt["flags"] = compile_kernel(libfile,source)
    lib = ct.CDLL(str(libfile.resolve()))
    for domain in ("environment","language"):
        with np.load(root/"exports"/(domain+".npz"),allow_pickle=False) as f:
            weights = dict(f)
        x,_ = study.dataset(domain,"test")
        for mode in (*MODES,"selected"):
            if mode=="selected":
                blob = (root/"exports"/(domain+".cfl")).read_bytes()
            else:
                blob = dumps(weights,dict.fromkeys(NAMES,mode),
                             {"domain":domain,"adapter":study.domain_metadata(domain)})
            packed = Packed(blob,lib)
            decoded,_ = loads(blob)
            worst = 0.
            for seq in x[:12]:
                ref,h = predict(decoded,seq)
                pred,hp = packed.predict(seq)
                np.testing.assert_allclose(pred,ref,rtol=2e-5,atol=4e-5)
                np.testing.assert_allclose(hp,h,rtol=2e-5,atol=4e-5)
                worst = max(worst,float(np.abs(pred-ref).max()))
            receipt["comparisons"].append({"domain":domain,"mode":mode,
                "package_sha256":hashlib.sha256(blob).hexdigest(),"checked_sequences":12,
                "sequence_length":len(x[0]),"max_abs_logit_error":worst,
                "retained_package_bytes":len(blob),
                "decoded_tensor_bytes":sum(a.nbytes for a in decoded.values()),
                "packed_c99":timings(packed.predict,x[0]),
                "decoded_numpy":timings(lambda s:predict(decoded,s),x[0])})
    output = root/"reports/packed-runtime.json"
    output.write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf8")
    print(output)


if __name__=="__main__":
    main()

