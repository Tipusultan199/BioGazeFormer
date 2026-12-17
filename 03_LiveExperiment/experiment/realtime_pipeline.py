"""realtime_pipeline.py -- the validated Phase 1A-5A chain, in memory, on a data table.

The offline preprocessing runs the notebooks trial by
trial through files on disk: raw CSV -> 1A cleaned CSV -> 1B synchronised CSV ->
2A labels CSV -> 4 cache .npz -> 5A window shards. That is correct and slow
(~2-5 s a trial) and needs the finished trial.

This module runs THE SAME notebook functions, exec'd from the same notebooks, on a
DataFrame shaped like an iMotions export. Nothing is reimplemented: where the
offline chain passes a file between phases, this passes a CSV round-trip through
memory, so dtypes and float formatting match too. The live decoder builds that
DataFrame from the streams and calls `windows()` on a rolling buffer.

Three things differ from the offline chain on purpose, and all three are
measured against the offline chain rather than assumed harmless:
  * Phase 2A labels are replaced by zeros. 2A adds label columns only; it changes
    no signal column (verified on Sub-35: identical values and NaN pattern).
  * Filters (zero-phase) and the EEG artifact z-score (whole-trial median/MAD)
    see a rolling buffer instead of the whole trial, so the newest window sits
    near the buffer's edge.
  * No input-gate rejection ends the stream; a failed gate is reported per update.
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
PIPE = Path(__file__).resolve().parent
sys.path.insert(0, str(PIPE))

import run_preprocessing as R                                    # noqa: E402

MODALITIES = ("EEG", "EMG", "ET")
WINDOW = 500                      # 2 s at 250 Hz
STRIDE = int(round(0.25 * 250))   # 62 samples = 0.248 s, as Phase 5A computes it


def _csv_roundtrip(df: pd.DataFrame) -> pd.DataFrame:
    """What happens to a table when the offline chain writes it and the next phase reads it."""
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    buf.seek(0)
    return pd.read_csv(buf, low_memory=False)


class ValidatedChain:
    """Loads the Phase 1A/1B/4/5A libraries once; `windows()` runs them on a table."""

    def __init__(self, quiet: bool = True):
        out = io.StringIO()
        with contextlib.redirect_stdout(out if quiet else sys.stdout):
            self._load()

    def _load(self):
        def cells(name):
            return R._notebook_cells(name)

        g = R._fresh_globals()
        c = cells("Phase-1A_Cleaning.ipynb")
        for i in (0, 1):
            exec(compile(c[i], f"p1a_cell{i}", "exec"), g)
        self.g1a = g

        g = R._fresh_globals()
        c = cells("Phase-1B_Synchronization.ipynb")
        for i in (0, 1, 2):                       # config, library, CFG_SYNC + policy asserts
            exec(compile(c[i], f"p1b_cell{i}", "exec"), g)
        self.g1b = g

        # Same sequence as run_preprocessing.run_phase4, including the parity check.
        g = R._fresh_globals()
        c = cells("Phase-4_Filtering.ipynb")
        for i in (0, 1, 2):
            exec(compile(c[i], f"p4_cell{i}", "exec"), g)
        main_params = dict(g["MAIN_SIGNAL_PARAMS"])
        exec(compile(c[3], "p4_cell3", "exec"), g)
        self.cfg4 = g["Phase4Config"]()
        new_params = g["_signal_params"](self.cfg4)
        bad = {k: (main_params[k], new_params[k]) for k in set(main_params) & set(new_params)
               if main_params[k] != new_params[k]}
        assert not bad, f"Phase-4 signal parameters diverged from the main cohort: {bad}"
        self.g4 = g

        g = R._fresh_globals()
        c = cells("Phase-5_Windowing.ipynb")
        for i in (0, 3):
            exec(compile(c[i], f"p5_cell{i}", "exec"), g)
        self.g5 = g
        fa = json.loads((R.MAIN_P5 / "phase5_feature_schema.json").read_text())["feature_arrays"]
        self.schema = {"EEG": fa["X_EEG"], "EMG": fa["X_EMG"], "ET": fa["X_ET"]}
        self.cfg5 = g["Phase5AAdaptationConfig"](normalization_mode="none", clip_z=None)

    # ------------------------------------------------------------------ phases
    def phase1a(self, raw: pd.DataFrame, subject_id: int, task: int, trial: int) -> pd.DataFrame:
        g = self.g1a
        meta = {"subject_id": subject_id, "task": task, "trial": trial,
                "source_file": "live", "original_filename": f"001_T{task}{trial}.csv"}
        context = {"header_row": 0, "csv_path": "live"}
        raw = raw.copy()
        raw.columns = [g["_clean_name"](x) for x in raw.columns]
        df, _, _ = g["clean_dataframe"](raw, meta, context, g["CFG"])
        return df

    def phase1b(self, cleaned: pd.DataFrame) -> pd.DataFrame:
        """synchronize_trial() minus its file I/O and diagnostic plots."""
        g, cfg = self.g1b, self.g1b["CFG_SYNC"]
        df = _csv_roundtrip(cleaned)
        df["Timestamp_seconds"] = pd.to_numeric(df["Timestamp_seconds"], errors="coerce")
        df = (df.dropna(subset=["Timestamp_seconds"]).sort_values("Timestamp_seconds")
                .drop_duplicates("Timestamp_seconds", keep="first").reset_index(drop=True))

        cols = g["detect_modality_columns"](df)
        check = g["validate_phase1a_cleaned_input"](df, cols, cfg)
        if not check["passed"]:
            raise ValueError(f"Phase-1A input validation failed: {check['errors']}")
        streams = g["split_modality_streams"](df, cols)
        t_grid, _ = g["build_time_grid"](streams, cfg)

        out = {}
        for k in ("subject_id", "task", "trial", "source_file", "original_filename"):
            if k in df.columns:
                out[k] = [g["_constant_value"](df, k)] * len(t_grid)
        out["Timestamp_seconds"] = t_grid
        out["Timestamp_ms"] = t_grid * 1000.0
        # Lags are estimated but never applied (CFG_SYNC.apply_accepted_lags is False
        # and asserted), so the offline chain always passes lag_s=0.0 here.
        out["EEG_available"] = g["_availability_mask"](streams["eeg"], t_grid, cfg, "eeg", lag_s=0.0)
        out["EMG_available"] = g["_availability_mask"](streams["emg"], t_grid, cfg, "emg", lag_s=0.0)
        out["ET_available"] = g["_availability_mask"](streams["et"], t_grid, cfg, "et", lag_s=0.0)
        out.update(g["resample_continuous_columns"](streams["eeg"], cols["eeg"], t_grid, cfg, "eeg", lag_s=0.0)[0])
        out.update(g["resample_continuous_columns"](streams["emg"], cols["emg"], t_grid, cfg, "emg", lag_s=0.0)[0])
        out.update(g["resample_continuous_columns"](streams["et"], cols["et_continuous"], t_grid, cfg, "et", lag_s=0.0)[0])
        out.update(g["resample_discrete_columns"](streams["et"], cols["et_discrete"], t_grid, cfg, "et", lag_s=0.0))
        synced = pd.DataFrame(out)
        synced, _ = g["fix_availability_from_values"](synced, cols)
        for k in ("subject_id", "task", "trial"):
            if k in synced.columns:
                synced[k] = pd.to_numeric(synced[k], errors="coerce").astype("Int64")
        for k in ["EEG_available", "EMG_available", "ET_available"] + cols["et_discrete"]:
            if k in synced.columns:
                synced[k] = pd.to_numeric(synced[k], errors="coerce").round().clip(lower=0).astype("UInt8")
        meta = [k for k in ["subject_id", "task", "trial", "source_file", "original_filename",
                            "Timestamp_seconds", "Timestamp_ms", "EEG_available",
                            "EMG_available", "ET_available"] if k in synced.columns]
        order = [k for k in meta + cols["eeg"] + cols["emg"] + cols["et_continuous"] + cols["et_discrete"]
                 if k in synced.columns]
        return synced[order + [k for k in synced.columns if k not in order]]

    def phase4(self, synced: pd.DataFrame) -> dict:
        g = self.g4
        df = _csv_roundtrip(synced)
        # Phase 2A's contribution: label columns only. Zeros are never read as input.
        for k in ("label_action", "task_target", "active"):
            df[k] = 0
        df.columns = [str(x).replace("﻿", "").strip() for x in df.columns]
        df = g["sort_and_deduplicate_by_time"](df)
        cache, _ = g["build_preproc_cache"](df, Path("live_consensus_labels.csv"), self.cfg4)
        return cache

    def phase5a(self, cache: dict, starts=None):
        """Windows exactly as Phase 5A slices and exports them (normalization 'none')."""
        g, cfg = self.g5, self.cfg5
        c = {"EEG": np.asarray(cache["EEG"], np.float32), "EEG_mask": np.asarray(cache["EEG_mask"], np.float32),
             "EEG_ch": [str(x) for x in cache["EEG_ch"]],
             "EMG_env": np.asarray(cache["EMG_env"], np.float32), "EMG_mask": np.asarray(cache["EMG_mask"], np.float32),
             "EMG_ch": [str(x) for x in cache["EMG_ch"]],
             "ET": np.asarray(cache["ET"], np.float32), "ET_mask": np.asarray(cache["ET_mask"], np.float32),
             "ET_ch": [str(x) for x in cache["ET_ch"]],
             "ET_valid": np.asarray(cache["ET_valid"], np.uint8)}
        a = g["aligned_cache_arrays"](c, self.schema)
        t = np.asarray(cache["t"], float)
        T = len(t)
        if starts is None:
            starts = list(range(0, T - WINDOW + 1, STRIDE)) if T >= WINDOW else [0]
        X = {m: [] for m in MODALITIES}
        M = {m: [] for m in MODALITIES}
        kept = []
        for s in starts:
            e = min(T, s + WINDOW)
            cov = {m: float(np.mean(a[f"{k}_mask"][s:e] > 0.5)) if e > s else 0.0
                   for m, k in (("EEG", "EEG"), ("EMG", "EMG"), ("ET", "ET"))}
            if cov["EEG"] < cfg.min_eeg_cov or cov["EMG"] < cfg.min_emg_cov or cov["ET"] < cfg.min_et_cov:
                continue
            for m, xk, mk in (("EEG", "EEG", "EEG_mask"), ("EMG", "EMG_env", "EMG_mask"), ("ET", "ET", "ET_mask")):
                x, _ = g["fix_window_length"](a[xk][s:e], cfg.fixed_window_len, 0.0)
                mm, _ = g["fix_window_length"](a[mk][s:e], cfg.fixed_window_len, 0.0)
                # apply_normalization with identity stats: invalid samples -> 0
                x = np.where((mm > 0.5) & np.isfinite(x), x, 0.0).astype(np.float32)
                X[m].append(x)
                M[m].append(mm.astype(np.float32))
            kept.append(s)
        if not kept:
            return None, None, np.array([]), t
        X = {m: np.stack(v) for m, v in X.items()}
        M = {m: np.stack(v) for m, v in M.items()}
        return X, M, t[np.array(kept)], t

    # ------------------------------------------------------------------ all
    def windows(self, raw: pd.DataFrame, subject_id: int = 99, task: int = 0, trial: int = 1,
                starts=None, quiet: bool = True):
        """Export-shaped table -> (X, M, window start times, cache time axis)."""
        out = io.StringIO()
        with contextlib.redirect_stdout(out if quiet else sys.stdout):
            cleaned = self.phase1a(raw, subject_id, task, trial)
            synced = self.phase1b(cleaned)
            cache = self.phase4(synced)
            return self.phase5a(cache, starts)


def separate_duplicate_timestamps(df: pd.DataFrame, col: str = "Timestamp") -> pd.DataFrame:
    """Nudge repeated timestamps apart by 1 microsecond each, keeping row order.

    Phase 1A merges rows that share a timestamp with a pure-Python groupby over the
    WHOLE table, which costs ~40 s on a 6 s buffer as soon as one duplicate exists.
    Merged EEG+EMG rows are also what its input gate rejects. Live samples from
    different sensors only collide by rounding, so separating them loses nothing.
    """
    ts = pd.to_numeric(df[col], errors="coerce")
    dup = ts.duplicated(keep="first").to_numpy() & ts.notna().to_numpy()
    if not dup.any():
        return df
    df = df.copy()
    v = ts.to_numpy(copy=True)
    # a run of k equal values becomes v, v+0.001, v+0.002, ... (ms)
    order = pd.Series(v).groupby(v).cumcount().to_numpy()
    v[dup] = v[dup] + 1e-3 * order[dup]
    df[col] = v
    return df.sort_values(col, kind="mergesort").reset_index(drop=True)


def read_export(path) -> pd.DataFrame:
    """An iMotions export CSV as the table `windows()` expects (header rows skipped)."""
    lines = Path(path).read_text(encoding="utf-8-sig").splitlines()[:60]
    hdr = next(i for i, l in enumerate(lines) if not l.startswith("#"))
    return pd.read_csv(path, skiprows=hdr, encoding="utf-8-sig", low_memory=False)
