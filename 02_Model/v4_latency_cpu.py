"""CPU timing of every model as reported in the paper: batch 1 and 32, 1-12 threads, median of three runs.

    python v4_latency_cpu.py                # writes <FITS_ROOT>/_latency/latency_cpu_labpc.csv

Run it on the computer that decodes live, with no other load. Timing depends on the hardware, so other
computers give other values; the paper used an Intel Core i7-12700 (the table reports four threads).
Weights do not change the speed, so no trained model is needed.
"""
from __future__ import annotations

import argparse
import statistics
from pathlib import Path

import pandas as pd
import torch

import v4_common as C
import v4_latency as L
import v4_train as TR

MODELS = ["V4", "EMG_ET_CT", "GatedFusion_CT", "MeanFusion_CT", "LateFusion_CT", "TMC_CT", "EarlyFusion_CT"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--threads", default="1,2,4,8,12")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--out", default=str(C.OUT_ROOT / "_latency" / "latency_cpu_labpc.csv"))
    args = ap.parse_args()
    dims = C.get_dims()
    dev = torch.device("cpu")
    rows = []
    for th in [int(t) for t in args.threads.split(",")]:
        torch.set_num_threads(th)
        for name in [m.strip() for m in args.models.split(",") if m.strip()]:
            model = TR.build_model(name, dims).to(dev)
            diag = TR.has_diag(name)
            b1 = [L.bench(model, dims, dev, 1, 100, diag) for _ in range(args.runs)]
            b32 = [L.bench(model, dims, dev, 32, 20, diag) for _ in range(args.runs)]
            r = {"model": name, "threads": th, "b1_ms": statistics.median(b1), "b1_min": min(b1), "b1_max": max(b1),
                 "b32_ms": statistics.median(b32), "b32_min": min(b32), "b32_max": max(b32)}
            rows.append(r)
            print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
