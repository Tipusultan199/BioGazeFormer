#!/bin/bash
# Submit the whole V4 study with dependencies:
#   extra windows -> two training arrays (in parallel) -> external + latency, transfer learning,
#   negative control -> analysis
# Usage:  bash slurm/submit_all.sh          (from the code folder, after editing slurm/env.sh)
set -euo pipefail
cd "$(dirname "$0")/.."          # the code folder (SLURM_SUBMIT_DIR)
J1=$(sbatch --parsable slurm/01_extra_windows.sbatch)
J2=$(sbatch --parsable --dependency=afterok:$J1 --export=ALL,GROUP=proposed+ablation slurm/02_train_array.sbatch)
J3=$(sbatch --parsable --dependency=afterok:$J1 --export=ALL,GROUP=baseline+reference slurm/02_train_array.sbatch)
J4=$(sbatch --parsable --dependency=afterok:$J2:$J3 slurm/03_external.sbatch)
J6=$(sbatch --parsable --dependency=afterok:$J2 slurm/05_transfer_loso.sbatch)
J7=$(sbatch --parsable --dependency=afterok:$J2 slurm/06_transfer_external.sbatch)
J8=$(sbatch --parsable --dependency=afterok:$J2 slurm/07_negctrl.sbatch)
J5=$(sbatch --parsable --dependency=afterany:$J4:$J6:$J7:$J8 slurm/04_analysis.sbatch)
echo "submitted: extra=$J1 train_proposed=$J2 train_baselines=$J3 external=$J4 transfer=$J6 transfer_ext=$J7"
echo "           negative_control=$J8 analysis=$J5"
echo "monitor:   squeue -u $USER      logs: *.out in this folder"
