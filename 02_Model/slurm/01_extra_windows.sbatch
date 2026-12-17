#!/bin/bash
#SBATCH --job-name=v4_extra
#SBATCH --output=%x_%j.out
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
# CPU only. Exports the 24k windows Phase 5 skipped (+ trial timing + real ET masks).
set -euo pipefail
source "$SLURM_SUBMIT_DIR/slurm/env.sh"        # submit from the code folder
"$PY" v4_extra_windows.py --out "$EXTRA_ROOT"
