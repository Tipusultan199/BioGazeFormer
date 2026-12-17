"""
Folder settings for the model code (training, evaluation, tables and figures).

Edit the two folders below. Every script in this folder reads this file.
Check the settings with:   python config.py

On a cluster you can leave this file unchanged and set the environment variables
BGF_PREPROCESSING_OUTPUT_ROOT and BGF_MODEL_OUTPUT_ROOT instead (they take priority).
"""
import os
from pathlib import Path


def _folder(env_name, default):
    value = os.environ.get(env_name, "").strip()
    return Path(value) if value else Path(default)


# -----------------------------------------------------------------------------
# 1) The preprocessing outputs: the folder that holds Phase2A_Output, Phase3_Output and
#    Phase5_Output. Either your own run of the preprocessing code, or
#    BioGazeFormer_Preprocessing_Output from the shared OneDrive folder "Information Fusion 2026".
# -----------------------------------------------------------------------------
PREPROCESSING_OUTPUT_ROOT = _folder("BGF_PREPROCESSING_OUTPUT_ROOT", r"C:\BGF\BioGazeFormer_Preprocessing_Output")

# -----------------------------------------------------------------------------
# 2) The model outputs: everything the model code writes (extra windows, one folder per
#    trained model with its predictions, tables and figures). To reproduce the tables and
#    figures of the paper without training, download BioGazeFormer_Model_Output from the
#    OneDrive folder and set this to it. On Windows use a short path on a local disk.
# -----------------------------------------------------------------------------
MODEL_OUTPUT_ROOT = _folder("BGF_MODEL_OUTPUT_ROOT", r"C:\BGF\BioGazeFormer_Model_Output")

# -----------------------------------------------------------------------------
# Normally nothing below needs to change. Each folder can also be set with the
# environment variable named in its first argument.
# -----------------------------------------------------------------------------
PHASE5_ROOT = _folder("PHASE5_ROOT", PREPROCESSING_OUTPUT_ROOT / "Phase5_Output" / "_dataset_v1" / "phase5_windows_v1")
CALIB_SPLITS = _folder("CALIB_SPLITS", PREPROCESSING_OUTPUT_ROOT / "Phase3_Output" / "_dataset_v1"
                       / "calibration_splits_v2_multidraw.csv")
EXTERNAL_ROOT = _folder("EXTERNAL_ROOT", PREPROCESSING_OUTPUT_ROOT / "Phase5_Output" / "_dataset_v1_adaptation"
                        / "phase5A_adaptation_supervised")
PHASE4_CACHE_ROOT = _folder("PHASE4_CACHE_ROOT", PREPROCESSING_OUTPUT_ROOT / "Phase2A_Output")
EXTRA_ROOT = _folder("EXTRA_ROOT", MODEL_OUTPUT_ROOT / "phase5x_extra_v1")
FITS_ROOT = _folder("V4_OUT_ROOT", MODEL_OUTPUT_ROOT / "phase7_v4")
RESULTS_ROOT = _folder("BGF_RESULTS_ROOT", MODEL_OUTPUT_ROOT / "results")

UNSEEN_SUBJECTS = (1, 10, 11, 12, 15, 34, 35, 37)      # the 8 participants that never took part in training


if __name__ == "__main__":
    def show(label, path, ok, detail=""):
        print(f"  [{'OK' if ok else '--'}] {label:24s} {path}" + (f"  ({detail})" if detail else ""))

    print(f"PREPROCESSING_OUTPUT_ROOT = {PREPROCESSING_OUTPUT_ROOT}")
    print(f"MODEL_OUTPUT_ROOT         = {MODEL_OUTPUT_ROOT}\n")
    print("Inputs from the preprocessing (needed for training and evaluation):")
    shards = list((PHASE5_ROOT / "shards").glob("*.npz")) if PHASE5_ROOT.is_dir() else []
    show("Phase-5 windows", PHASE5_ROOT, bool(shards), f"{len(shards)} shards")
    show("calibration splits", CALIB_SPLITS, CALIB_SPLITS.is_file())
    subs = sorted(p.name.rsplit("_", 1)[-1] for p in EXTERNAL_ROOT.glob("exports_*_Sub-*")) if EXTERNAL_ROOT.is_dir() else []
    show("8 unseen participants", EXTERNAL_ROOT, len(subs) == len(UNSEEN_SUBJECTS), ", ".join(subs) or "none")
    caches = PHASE4_CACHE_ROOT / "_phase2A_publication_ready"
    show("Phase-4 caches", caches, caches.is_dir(), "only for v4_extra_windows.py")
    print("\nModel outputs (written by the model code, or downloaded):")
    show("extra windows", EXTRA_ROOT, (EXTRA_ROOT / "extra_window_manifest.csv").is_file())
    fits = list(FITS_ROOT.glob("*/fold_*_seed*/metrics.csv")) if FITS_ROOT.is_dir() else []
    models = sorted({p.parent.parent.name for p in fits})
    show("fits (predictions)", FITS_ROOT, bool(fits), f"{len(fits)} fits, {len(models)} models")
    lat = FITS_ROOT / "_latency" / "latency_cpu_labpc.csv"
    show("CPU timing table", lat, lat.is_file())
    show("results", RESULTS_ROOT, True, "written by reproduce_paper.py")
    ready = bool(fits) and (EXTRA_ROOT / "extra_window_manifest.csv").is_file() and (PHASE5_ROOT /
                                                                                     "phase5_window_manifest.csv").is_file()
    print("\nreproduce_paper.py can run." if ready else "\nreproduce_paper.py needs the items marked -- above.")
    if os.name == "nt" and len(str(MODEL_OUTPUT_ROOT)) > 100:
        print(f"[CHECK] MODEL_OUTPUT_ROOT is {len(str(MODEL_OUTPUT_ROOT))} characters long; keep it under about 100")
