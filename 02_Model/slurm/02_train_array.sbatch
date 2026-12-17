#!/bin/bash
#SBATCH --job-name=v4_train
#SBATCH --output=%x_%A_%a.out
#SBATCH --array=0-21
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu          # EDIT: the GPU partition of your cluster
# One array task = one LOSO fold. GROUP selects which models (default: all).
#   sbatch --export=ALL,GROUP=proposed+ablation slurm/02_train_array.sbatch
#   sbatch --export=ALL,GROUP=baseline+reference slurm/02_train_array.sbatch
# Resumable: finished fits are skipped, so just resubmit after a time-out.
set -euo pipefail
source "$SLURM_SUBMIT_DIR/slurm/env.sh"        # submit from the code folder
GROUP="${GROUP:-all}"
nvidia-smi || true
"$PY" v4_train.py --array-index "$SLURM_ARRAY_TASK_ID" --group "$GROUP"
