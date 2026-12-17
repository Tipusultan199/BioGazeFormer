"""run_preprocessing.py -- the validated preprocessing notebooks, as the live decoder runs them.

The model was trained on windows made by one specific preprocessing chain: the notebooks in preprocessing/notebooks,
the same files as in the preprocessing code. A reimplementation would silently diverge from them, so the live decoder
reimplements nothing: realtime_pipeline.py executes the notebooks' own code cells (Phase 1A, 1B, 4 and 5) once and
then calls their functions on every live buffer. Normalisation statistics are never computed on live data: each fold
model applies its own training statistics (v4_decoder.py).

Two parts of the notebooks are not run as written, because they only set up a full offline run:
  * the first code cell (input and output folders, read from config.py) is replaced by LIVE_CELL0: the same imports
    and placeholder folders, which are never read or written;
  * Phase 4's switch RUN_MAIN (process the whole training cohort) is set to False. The cell still records the
    training cohort's signal parameters, which realtime_pipeline.py checks against the parameters used for new data.
"""
from __future__ import annotations

import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]              # the repository root
NOTEBOOKS = PROJECT / "preprocessing" / "notebooks"
#: Folder of phase5_feature_schema.json: the channel schema (EEG 8 / EMG 4 / ET 33) that live data are aligned to.
MAIN_P5 = PROJECT / "model" / "weights"

LIVE_CELL0 = '''
from pathlib import Path
import importlib.util
import os, re, sys

# Placeholder folders for the cells that set up a full offline run (never read or written by the live decoder).
_LIVE = Path(".")
OUTPUT_ROOT = _LIVE
PATHS = dict(main_root=_LIVE, main_manifest=_LIVE / "manifest_v2.csv", main_split=_LIVE / "foldwise_splits_v2.csv",
             main_policy=_LIVE / "phase3_feature_policy_no_leakage.json", main_out=_LIVE,
             adapt_root=_LIVE, adapt_manifest=_LIVE / "manifest_v1.csv", adapt_out=_LIVE)
MAIN_EXPECTED_ROWS = 1810      # as in the study's live runs; a trial count, not a signal parameter
'''


def _fresh_globals() -> dict:
    g = {"__name__": "__main__"}
    g["display"] = lambda *a, **k: [print(x) for x in a]
    # Some library cells use a notebook-level `cfg` as a DEFAULT argument, which fails at def-time outside the
    # notebook. Every call passes config explicitly, so None is never read.
    g["cfg"] = None
    return g


def _notebook_cells(name: str) -> list[str]:
    """The code cells of a notebook, as the live decoder runs them (see the module docstring)."""
    nb = json.loads((NOTEBOOKS / name).read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    cells[0] = LIVE_CELL0
    if name.startswith("Phase-4"):
        if cells[2].count("RUN_MAIN = True") != 1:
            raise RuntimeError(f"{name}: the RUN_MAIN switch of the training-cohort cell was not found")
        cells[2] = cells[2].replace("RUN_MAIN = True", "RUN_MAIN = False")
    return cells
