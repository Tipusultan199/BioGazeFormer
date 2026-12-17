#!/bin/bash
#SBATCH --job-name=v4_negctrl
#SBATCH --output=%x_%A_%a.out
#SBATCH --array=0-21
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu          # EDIT: the GPU partition of your cluster
# Step 5d: negative control for the evaluation protocol. Per fold, V4 (seed 42) is retrained with half of the
# held-out subject's trials (trial split) or windows (window split) added to training and compared with the
# LOSO model on the same test windows. Needs the V4 seed-42 fits (Step 4). Resumable: finished folds are skipped.
set -euo pipefail
source "$SLURM_SUBMIT_DIR/slurm/env.sh"        # submit from the code folder
"$PY" v4_negctrl.py --array-index "$SLURM_ARRAY_TASK_ID"
