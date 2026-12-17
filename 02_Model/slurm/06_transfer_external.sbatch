#!/bin/bash
#SBATCH --job-name=v4_transfer_ext
#SBATCH --output=%x_%j.out
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu          # EDIT: the GPU partition of your cluster
# Step 5c: transfer learning on the 8 unseen participants (skipped if their windows are not there).
set -euo pipefail
source "$SLURM_SUBMIT_DIR/slurm/env.sh"        # submit from the code folder
if ls "$EXTERNAL_ROOT"/exports_*_Sub-* >/dev/null 2>&1; then
    "$PY" v4_transfer.py --mode external --external "$EXTERNAL_ROOT" --subjects 1,10,11,12,15,34,35,37
else
    echo "No windows of the unseen participants under $EXTERNAL_ROOT - external transfer skipped."
fi
