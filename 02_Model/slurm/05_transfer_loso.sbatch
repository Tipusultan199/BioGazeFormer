#!/bin/bash
#SBATCH --job-name=v4_transfer
#SBATCH --output=%x_%A_%a.out
#SBATCH --array=0-21
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu          # EDIT: the GPU partition of your cluster
# Step 5b: transfer learning to each LOSO subject (few-shot + label-free reliability calibration).
# Needs the trained V4 models (Step 4). Resumable: finished folds are skipped.
set -euo pipefail
source "$SLURM_SUBMIT_DIR/slurm/env.sh"        # submit from the code folder
"$PY" v4_transfer.py --mode loso --array-index "$SLURM_ARRAY_TASK_ID"
