#!/bin/bash
# Add the follow-up steps (transfer learning + negative control) to a study that is ALREADY running or
# finished, then re-run the analysis.
# Usage:  bash slurm/submit_transfer.sh                 (training already finished)
#         bash slurm/submit_transfer.sh <JOBID>         (wait for the running proposed+ablation training array)
set -euo pipefail
cd "$(dirname "$0")/.."          # the code folder (SLURM_SUBMIT_DIR)
DEP=""
if [ $# -ge 1 ]; then DEP="--dependency=afterok:$1"; fi
J6=$(sbatch --parsable $DEP slurm/05_transfer_loso.sbatch)
J7=$(sbatch --parsable $DEP slurm/06_transfer_external.sbatch)
J8=$(sbatch --parsable $DEP slurm/07_negctrl.sbatch)
J5=$(sbatch --parsable --dependency=afterany:$J6:$J7:$J8 slurm/04_analysis.sbatch)
echo "submitted: transfer=$J6 transfer_ext=$J7 negative_control=$J8 analysis=$J5"
