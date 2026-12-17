#!/bin/bash
#SBATCH --job-name=v4_analysis
#SBATCH --output=%x_%j.out
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
set -euo pipefail
source "$SLURM_SUBMIT_DIR/slurm/env.sh"        # submit from the code folder
"$PY" reproduce_paper.py
