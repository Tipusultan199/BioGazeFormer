"""
STEP 6 — latency: can one model keep up with the 248 ms decision stride?

Run it on the machine that will decode live (the lab PC), and optionally on the
HPC GPU. Weights do not change the speed, so trained weights are optional.

    python v4_latency.py                       # CPU, batch 1 and 32, writes <OUT_ROOT>/_latency/latency.csv
    python v4_latency.py --device cuda         # GPU timing and GFLOPs of the paper (NVIDIA L40S)
    python v4_latency_cpu.py                   # CPU timing of the paper (1-12 threads, median of 3 runs)
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import v4_common as C
import v4_models as Mo
import v4_train as TR

STRIDE_MS = 248.0


def bench(model, dims, device, batch: int, reps: int, diagnostics: bool) -> float:
    b = {}
    for m in C.MODALITIES:
        b[f"X_{m}"] = torch.randn(batch, 500, dims[m], device=device)
        b[f"M_{m}"] = torch.ones(batch, 500, dims[m], device=device)
    model.eval()
    with torch.inference_mode():
        for _ in range(5):
            model(b, diagnostics=True) if diagnostics else model(b)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps):
            model(b, diagnostics=True) if diagnostics else model(b)
        if device.type == "cuda":
            torch.cuda.synchronize()
    return 1000.0 * (time.perf_counter() - t0) / (reps * batch)


def flops_per_window(model, dims, device, diagnostics: bool) -> float:
    """Forward-pass GFLOPs for one window (torch FlopCounterMode; counts matmul/conv, as is usual)."""
    try:
        from torch.utils.flop_counter import FlopCounterMode
    except ImportError:                       # torch < 2.1
        return float("nan")
    b = {}
    for m in C.MODALITIES:
        b[f"X_{m}"] = torch.randn(1, 500, dims[m], device=device)
        b[f"M_{m}"] = torch.ones(1, 500, dims[m], device=device)
    model.eval()
    with torch.inference_mode(), FlopCounterMode(display=False) as fc:
        model(b, diagnostics=True) if diagnostics else model(b)
    return fc.get_total_flops() / 1e9


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="V4,TMC_CT,MeanFusion_CT,LateFusion_CT,GatedFusion_CT,EarlyFusion_CT,EMG_ET_CT")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--root", default=str(C.OUT_ROOT))
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    dims = C.get_dims()
    rows = []
    for name in [s.strip() for s in args.models.split(",") if s.strip()]:
        model = TR.build_model(name, dims).to(device)
        diag = TR.has_diag(name)
        r = {"model": name, "params": Mo.n_params(model), "device": str(device), "threads": torch.get_num_threads(),
             "gflops_per_window": flops_per_window(model, dims, device, diag)}
        pre = "cpu" if device.type == "cpu" else "gpu"
        r[f"{pre}_ms_per_window_b1"] = bench(model, dims, device, 1, args.reps, diag)
        r[f"{pre}_ms_per_window_b32"] = bench(model, dims, device, 32, max(5, args.reps // 5), diag)
        r["members_within_stride_b1"] = int(STRIDE_MS // r[f"{pre}_ms_per_window_b1"])
        rows.append(r)
        print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})
    out = Path(args.root) / "_latency"
    out.mkdir(parents=True, exist_ok=True)
    p = out / "latency.csv"
    df = pd.DataFrame(rows).set_index("model")
    if p.exists():  # keep earlier CPU/GPU columns; new values win where both exist
        df = df.combine_first(pd.read_csv(p).set_index("model"))
    df.reset_index().to_csv(p, index=False)
    print("wrote", p)


if __name__ == "__main__":
    main()
