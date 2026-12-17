"""Reproduce every model table and figure of the paper from the saved predictions, with one command.

    python reproduce_paper.py

Runs on the CPU (no GPU, no training):
  1. v4_analysis.py        statistics, tables (CSV), figures (PDF, PNG) and the success criteria SC1-SC11
  2. v4_subset_details.py  clean-data details of the sensor-subset models (lower block of the details table)
  3. make_paper_tables.py  the LaTeX rows of the model tables of the paper
Inputs (folders in config.py):
  FITS_ROOT     one folder per fit with logits.npz, diag.npz and metrics.csv, plus _fold_quality, _external,
                _latency, _transfer and _negctrl (made by the steps in the README, or downloaded)
  PHASE5_ROOT   phase5_window_manifest.csv (preprocessing output)
  EXTRA_ROOT    extra_window_manifest.csv and trial_timing.csv (v4_extra_windows.py)
Outputs in RESULTS_ROOT: tables/, figures/, paper_tables/, verdicts_v4.txt, paper_numbers.md,
integrity.txt and analysis_errors.txt.
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import v4_common as C

# figures used in the paper, in the order they appear
PAPER_FIGURES = ["F12_new_subject_outputs", "F3_reliability_detection", "F5_separation_2x2",
                 "F14_uncertainty_selectivity", "F9_evolving_intent", "F15_replay_clean_vs_gaze_loss", "F9b_precue",
                 "F13_modality_contribution", "F7_fallback", "F11_transfer_learning"]


def run(script: str, *args: str) -> None:
    t0 = time.time()
    print(f"\n>> python {script} {' '.join(args)}", flush=True)
    r = subprocess.run([sys.executable, str(C.HERE / script), *args], cwd=str(C.HERE))
    if r.returncode != 0:
        sys.exit(f"\nstopped: {script} failed (exit code {r.returncode})")
    print(f"   {script} finished in {(time.time() - t0) / 60:.1f} min", flush=True)


def main() -> None:
    need = {"fits (FITS_ROOT)": C.OUT_ROOT, "window manifest (PHASE5_ROOT)": C.WINDOW_MANIFEST,
            "extra-window manifest (EXTRA_ROOT)": C.EXTRA_ROOT / "extra_window_manifest.csv",
            "trial timing (EXTRA_ROOT)": C.EXTRA_ROOT / "trial_timing.csv"}
    missing = [f"{k}: {v}" for k, v in need.items() if not Path(v).exists()]
    if missing:
        sys.exit("missing inputs (see config.py and the README):\n  " + "\n  ".join(missing))
    out = C.RESULTS_ROOT
    print(f"fits    : {C.OUT_ROOT}\nresults : {out}")
    t0 = time.time()
    run("v4_analysis.py", "--root", str(C.OUT_ROOT), "--out", str(out))
    run("v4_subset_details.py", "--root", str(C.OUT_ROOT), "--out", str(out))
    run("make_paper_tables.py", "--results", str(out))

    print("\n" + "=" * 78)
    errors = (out / "analysis_errors.txt").read_text(encoding="utf-8").strip()
    integrity = (out / "integrity.txt").read_text(encoding="utf-8").strip() if (out / "integrity.txt").exists() else ""
    print(f"analysis sections : {errors.splitlines()[0] if errors else '?'}")
    print(f"integrity checks  : {integrity.splitlines()[0] if integrity else '?'}")
    print((out / "verdicts_v4.txt").read_text(encoding="utf-8"))
    missing_figs = [f for f in PAPER_FIGURES if not (out / "figures" / f"{f}.pdf").exists()]
    print(f"\nfigures used in the paper: {len(PAPER_FIGURES) - len(missing_figs)} of {len(PAPER_FIGURES)} written"
          + (f"; missing: {missing_figs}" if missing_figs else ""))
    print(f"paper tables: {sorted(p.name for p in (out / 'paper_tables').glob('*.tex'))}")
    print(f"total {(time.time() - t0) / 60:.1f} min -> {out}")
    if errors != "no section failed" or missing_figs:
        sys.exit(1)


if __name__ == "__main__":
    main()
