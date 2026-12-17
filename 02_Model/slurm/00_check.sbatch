#!/bin/bash
#SBATCH --job-name=v4_check
#SBATCH --output=%x_%j.out
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu          # EDIT: the GPU partition of your cluster
set -euo pipefail
source "$SLURM_SUBMIT_DIR/slurm/env.sh"        # submit from the code folder
"$PY" - <<'PYCODE'
import torch, numpy, pandas, scipy, sklearn, matplotlib
import v4_common as C
print("torch", torch.__version__, "| cuda", torch.cuda.is_available())
for p in (C.PHASE5_ROOT, C.SPLIT_MAP, C.FOLD_STATS_DIR, C.SKIPPED_WINDOWS, C.WINDOW_MANIFEST):
    print("OK " if p.exists() else "MISSING", p)
C.check_et_schema(); print("ET schema OK")
# Step 1 (01_extra_windows) reads the Phase-4 caches named in these CSVs; if they moved, set CACHE_REMAP first.
import pandas as pd, v4_extra_windows as XW
paths = pd.concat([pd.read_csv(f, usecols=["output_npz"], low_memory=False).output_npz
                   for f in (C.WINDOW_MANIFEST, C.SKIPPED_WINDOWS)]).dropna().astype(str).unique()
miss = []
for p in paths:
    try:
        XW._resolve_cache(p)
    except FileNotFoundError:
        miss.append(p)
print(("OK " if not miss else "MISSING ") + f"Phase-4 caches: {len(paths) - len(miss)}/{len(paths)} found"
      + (f"; first missing: {miss[0]}" if miss else ""))
PYCODE
"$PY" v4_train.py --list
# ~5-minute end-to-end smoke test on fold 1, incl. the new v4.1 models (separate folder, never mixed with real results)
"$PY" v4_train.py --fold 1 --smoke --allow-missing-extra --models V4,V4_NoTrans,MeanFusion_CT,TMC_CT,ET_Clean --seeds 42 --out "$BGF_MODEL_OUTPUT_ROOT/phase7_v4_SMOKE"
