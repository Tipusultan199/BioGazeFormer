#!/bin/bash
#SBATCH --job-name=v4_external
#SBATCH --output=%x_%j.out
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu          # EDIT: the GPU partition of your cluster
# Step 5: the 8 unseen participants (skipped cleanly if their windows are not there).
# Step 6: GPU latency and GFLOPs (always).
set -euo pipefail
source "$SLURM_SUBMIT_DIR/slurm/env.sh"        # submit from the code folder
if ls "$EXTERNAL_ROOT"/exports_*_Sub-* >/dev/null 2>&1; then
    "$PY" v4_external.py --external "$EXTERNAL_ROOT" --subjects 1,10,11,12,15,34,35,37 --models V4,TMC_CT,MeanFusion_CT,LateFusion_CT,GatedFusion_CT,EarlyFusion_CT,EMG_ET_CT --seeds 42
else
    echo "No windows of the unseen participants under $EXTERNAL_ROOT - external test skipped."
fi
"$PY" v4_latency.py --device cuda --models V4,TMC_CT,MeanFusion_CT,LateFusion_CT,GatedFusion_CT,EarlyFusion_CT,EMG_ET_CT
