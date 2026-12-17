"""
Folder settings for the preprocessing code (Phase 1A to Phase 5).

Edit the two folders below. Every notebook in this folder reads this file.
Check the settings with:   python config.py

On a cluster you can leave this file unchanged and set the environment variables
BGF_RAW_DATA_ROOT and BGF_OUTPUT_ROOT instead (they take priority).
"""
import os
from pathlib import Path


def _folder(env_name, default):
    value = os.environ.get(env_name, "").strip()
    return Path(value) if value else Path(default)


# -----------------------------------------------------------------------------
# 1) The raw-data folder BioGazeFormer_RawData, downloaded from the shared OneDrive
#    folder "Information Fusion 2026". It holds the two folders Data and
#    Adaptation_Data.
# -----------------------------------------------------------------------------
RAW_DATA_ROOT = _folder("BGF_RAW_DATA_ROOT", r"C:\BGF\BioGazeFormer_RawData")

# -----------------------------------------------------------------------------
# 2) Where the outputs are written (about 17 GB). Use a local disk, not a folder
#    that OneDrive or another cloud service syncs. On Windows keep this path short
#    (under about 100 characters): the deepest output file adds about 135 characters
#    and Windows limits a full path to 260 characters.
# -----------------------------------------------------------------------------
OUTPUT_ROOT = _folder("BGF_OUTPUT_ROOT", r"C:\BGF\outputs")

# -----------------------------------------------------------------------------
# Normally nothing below needs to change.
# -----------------------------------------------------------------------------
MAIN_RAW_DIR = RAW_DATA_ROOT / "Data"                    # 22 cross-validation participants
ADAPTATION_RAW_DIR = RAW_DATA_ROOT / "Adaptation_Data"   # 8 unseen participants

# Number of main-cohort trials that Phase 3 produces from the full dataset.
# Phases 4 and 5 stop if the count is different (a guard against reading the
# wrong folder). Change it only if you run on a subset of the participants.
EXPECTED_MAIN_TRIALS = 1811


if __name__ == "__main__":
    import re
    import shutil

    # Participants and raw CSV files (one file per trial) expected in each folder
    expected = {
        MAIN_RAW_DIR: ({4, 5, 6, 8, 9, 16, 17, 18, 19, 20, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33},
                       1824),
        ADAPTATION_RAW_DIR: ({1, 10, 11, 12, 15, 34, 35, 37}, 663),
    }
    print(f"RAW_DATA_ROOT = {RAW_DATA_ROOT}")
    problems = 0
    for folder, (subjects, n_expected) in expected.items():
        if not folder.is_dir():
            print(f"  [MISSING] {folder}")
            problems += 1
            continue
        found = {int(m.group(1)) for p in folder.glob("Sub-*") if p.is_dir()
                 for m in [re.fullmatch(r"Sub-0*(\d+)", p.name)] if m}
        files = list(folder.glob("Sub-*/*.csv"))
        bad_names = [f"{p.parent.name}/{p.name}" for p in files
                     if not re.fullmatch(r"\d+_T\d{2,}\.csv", p.name)]
        ok = found == subjects and len(files) == n_expected and not bad_names
        problems += not ok
        print(f"  [{'OK' if ok else 'CHECK'}] {folder.name}: {len(found)} participants, {len(files)} CSV files "
              f"(expected {len(subjects)} and {n_expected})")
        if found - subjects:
            print(f"      participants that should not be here: {sorted(found - subjects)}")
        if subjects - found:
            print(f"      missing participants: {sorted(subjects - found)}")
        for name in bad_names:
            print(f"      unexpected file name: {name}  (expected NNN_T<task><trial>.csv, e.g. 074_T19.csv)")

    print(f"\nOUTPUT_ROOT = {OUTPUT_ROOT}")
    probe = OUTPUT_ROOT
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    free_gb = shutil.disk_usage(probe).free / 1e9
    print(f"  free disk space: {free_gb:.0f} GB (about 20 GB needed)")
    if free_gb < 20:
        problems += 1
    if os.name == "nt" and len(str(OUTPUT_ROOT)) > 100:
        print(f"  [CHECK] the path is {len(str(OUTPUT_ROOT))} characters long; keep it under about 100")
        problems += 1
    if "onedrive" in str(OUTPUT_ROOT).lower():
        print("  [CHECK] OUTPUT_ROOT is inside a OneDrive folder; the outputs would be uploaded to the cloud")
        problems += 1

    print("\nAll checks passed." if problems == 0 else f"\n{problems} item(s) to check (see above).")
