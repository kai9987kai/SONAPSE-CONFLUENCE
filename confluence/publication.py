"""Render scientific figures directly from saved experimental receipts."""
import json
from pathlib import Path
import numpy as np


def read(name):
    return json.loads(Path("reports",name+".json").read_text())


def build():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out=Path("reports/figures")
    out.mkdir(exist_ok=True)
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,
                         "grid.alpha":.18,"font.size":10,"figure.figsize":(7.4,4.4)})
    def save(name,x,y):
        plt.xlabel(x)
        plt.ylabel(y)
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(out/(name+".png"),dpi=150)
        plt.close()
    study=read("study")["domains"]
    fresh=read("pico_fresh")["rows"]
    for condition in ("raw","belief"):
        plt.plot([r["noise"]*100 for r in fresh],[np.mean(r["conditions"][condition]["success"])*100 for r in fresh],"o-",label=condition)
    save("robustness","Sensor-bit flip probability (%)","Completed layouts (%)")
    for domain,record in study.items():
        curves=[r["curve"] for r in record["runs"]]
        plt.plot([r["step"] for r in curves[0]],np.mean([[r["validation"]["loss"] for r in c] for c in curves],axis=0),label=domain)
    plt.yscale("log")
    save("learning","Optimization step","Validation cross-entropy (nats)")
    alignment=[r["alignment_to_first_seed"]["accuracy"] for r in study["environment"]["runs"][1:]]
    keys=list(alignment[0])
    plt.bar(range(len(keys)),[np.mean([a[k] for a in alignment]) for k in keys],label="4 donor seeds")
    plt.xticks(range(len(keys)),keys,rotation=20,ha="right")
    save("alignment","Frozen-head method","Accuracy")
    for trial in read("compression")["trials"]:
        rows=trial["methods"]
        plt.scatter([r["package_bytes"] for r in rows],[r["test"]["0.0"]["accuracy"] for r in rows],label=trial["domain"],alpha=.7)
    save("size","Complete package (bytes)","Clean test accuracy")
    for i,trial in enumerate(read("compression")["trials"]):
        row=next(r for r in trial["methods"] if r["method"]==trial["selected_by_calibration"])
        modes=["zero","int4","row4","group4","int8","fp16","fp32"]
        plt.bar(np.arange(len(modes))+i*.36,[list(row["modes"].values()).count(k) for k in modes],width=.35,label=trial["domain"])
    plt.xticks(range(len(modes)),modes)
    save("allocation","Tensor encoding","Number of selected tensors")
    grounded=read("grounded")["rows"]
    groups=sorted({g["architecture"] for g in grounded})
    for field,title in [("test","Joint training"),("after_language","After language continuation")]:
        plt.plot(groups,[np.mean([g[field][0] for g in grounded if g["architecture"]==a]) for a in groups],"o--",label=title)
    plt.ylim(.9,1.02)
    save("retention","Model","Environment accuracy")
    for i,d in enumerate(["Action","Recall"]):
        plt.bar(np.arange(len(groups))+i*.36,[np.mean([g["test"][i] for g in grounded if g["architecture"]==a]) for a in groups],width=.35,label=d)
    plt.xticks(range(len(groups)),groups)
    save("sharing","Architecture","Test accuracy")
    runtime=read("packed-runtime")["comparisons"]
    for domain in ("environment","language"):
        rows=[r for r in runtime if r["domain"]==domain]
        plt.plot([r["mode"] for r in rows],[r["packed_c99"]["median_sequence_us"] for r in rows],"o-",label=domain)
    save("latency","Kernel encoding","Batch-one median sequence time (µs)")
    for domain in ("environment","language"):
        rows=[r for r in runtime if r["domain"]==domain]
        plt.scatter([r["retained_package_bytes"] for r in rows],[r["packed_c99"]["median_sequence_us"] for r in rows],label=domain)
    save("memory","Retained package bytes (excludes scratch and process RSS)","Median sequence time (µs)")
    print(f"Rendered nine figures in {out}")
