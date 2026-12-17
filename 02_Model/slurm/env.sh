#!/bin/bash
# ---------------------------------------------------------------------------
# Shared environment for every job in slurm/. Submit the jobs from the code folder:
#     cd <this code folder>
#     bash slurm/submit_all.sh
#
# EDIT THESE THREE LINES:
#   PY                             a Python with torch, numpy, pandas, scipy, scikit-learn and matplotlib
#   BGF_PREPROCESSING_OUTPUT_ROOT  the folder with Phase2A_Output, Phase3_Output and Phase5_Output
#   BGF_MODEL_OUTPUT_ROOT          the folder for everything the model code writes
# Also set the GPU partition in the #SBATCH lines of the job scripts.
# ---------------------------------------------------------------------------
export PY="python3"
export BGF_PREPROCESSING_OUTPUT_ROOT="$HOME/BioGazeFormer_Preprocessing_Output"
export BGF_MODEL_OUTPUT_ROOT="$HOME/BioGazeFormer_Model_Output"

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
# The job scripts use these two folders; config.py derives the same ones.
export EXTERNAL_ROOT="${EXTERNAL_ROOT:-$BGF_PREPROCESSING_OUTPUT_ROOT/Phase5_Output/_dataset_v1_adaptation/phase5A_adaptation_supervised}"
export EXTRA_ROOT="${EXTRA_ROOT:-$BGF_MODEL_OUTPUT_ROOT/phase5x_extra_v1}"

# --- sanity check: stop with a clear message instead of failing later -------
"$PY" -c "import torch, numpy, pandas, scipy, sklearn, matplotlib; print('python', __import__('sys').version.split()[0], '| torch', torch.__version__, '| cuda', torch.cuda.is_available())" || {
    echo "ERROR: '$PY' is not a Python with torch, numpy, pandas, scipy, scikit-learn and matplotlib. Edit slurm/env.sh."; exit 1; }
mkdir -p "$BGF_MODEL_OUTPUT_ROOT"
cd "$SLURM_SUBMIT_DIR"
