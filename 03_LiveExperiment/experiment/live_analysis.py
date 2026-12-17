"""live_analysis.py -- the analysis of recorded live sessions behind the paper's live tables (Table 14 tab:live, and
Table 15 tab:robot with simulated policies). paper_tables.py runs it with the paper's rules.

    python live_analysis.py --session ..\\Live\\sessions\\<session>
    python live_analysis.py --name P01 --name P02 --name P03        # newest session of each participant
    python live_analysis.py --all                                           # every session run by run_experiment

Inputs per session (written by run_experiment.py + realtime_app.py): events.csv (ground truth on the PC clock),
windows.csv (V4, live, every 0.248 s), trials.csv (the live trial decisions), raw/ (all streams), session.json.
Outputs in Live/analysis/<date>_<names>/: table14_live, table15_robot (.csv and .tex rows; per participant and
pooled, the rows paper_tables.py turns into Tables 14 and 15), windows_labeled.csv, trials.csv, faults.csv,
robot_trials.csv, robot_episodes.csv, trial_decisions.csv, summary.md (numbers, definitions and data checks).

Definitions (fixed before the experiment; see summary.md for the counts behind every number)
  window true condition  from events.csv. Sensor FAULT: the window overlaps [fault in place, fault removed] by >= 1 s;
                         INTACT: no overlap with [fault requested - 0.5 s, removed + 1 s]. Intent CHANGING: overlap
                         >= 1 s with a deliberation [list spoken, go cue] (or [list spoken, the arm's ACT] when the
                         arm acted first and the go cue never came) or with the 2.5 s after a switch cue; CLEAR:
                         no overlap with either. Windows containing a movement onset or offset (+-0.25 s) are
                         TRANSITIONS and are left out of the 2x2; so are windows in neither state.
  movement onset         EMG: high-pass 20 Hz, rectified, 100 ms RMS, z-scored on the 1.4 s before the cue; the
                         first time after the cue that any channel stays above z = 5 for 100 ms (latency 0.12-2.5 s).
                         Otherwise (EMG fault, no EMG): cue + the participant's median latency. Offset: stop + 0.4 s.
  trial accuracy         the live trial decision (decide(): movement windows averaged) against the final cue;
                         Clear = block A, Changing = block B, Fault = block C. A trial without a decision counts as
                         wrong.
  practice trials        block P (the 8 trials at the start of the first part) counts since 2026-11-13, by the
                         user's decision (same protocol, same robot): practice clear and rest trials count with block
                         A, practice deliberation and change-of-mind trials with block B. --no-practice gives the rule
                         fixed before the experiment (blocks A-D only). Practice windows were always part of the
                         window measures (false moves, false alarms, unnecessary stops).
  unfinished trial       no trial_end (the session stopped during it; added 2026-11-06): left out, with every window
                         from its start to the next trial's start (or the end of the recording).
  bad / redone trial     a 'bad' mark in events.csv (x during the trial, or redone with run_trial.py; 2026-11-10):
                         left out the same way, with its windows; the redo of the same plan trial counts instead. It
                         stays in trials.csv (bad = True, never scored).
  corrections.csv        hand corrections in a session folder, never a change to the recording (2026-11-11). end_at:
                         a trial left at a prompt (e.g. Enter forgotten at the fault-removal prompt) counts up to that
                         moment; the windows after it are left out. Listed in the data checks.
  --leave-out CSV        (2026-11-30, off by default) columns session,trial,reason: these finished, kept trials are
                         left out like a redone attempt, with every window from their start to the next trial's start,
                         and listed with their reason in the data checks. Not used for the paper's tables.
  --any-timing           (2026-11-30, off by default; used for the paper's tables) an execution of the final task
                         counts as correct whatever its timing, also when it was decided on data from before the
                         final cue (otherwise 'premature', a wrong execution). robot_trials.csv then gets
                         acted_before_cue, and table15_robot correct_before_cue (share of the correct executions with
                         intact sensors decided before the cue). Onset to motion stays for executions after the cue
                         only.
  --trial-windows        (2026-11-30, off by default) the window measures use only windows of trial periods (from a
                         trial's start to the next trial's start; the last one to the end of the recording): the
                         windows before a session's first trial (setup, sensors being put on) are left out.
  --max-gap MIN          (off by default) with --trial-windows: a trial's period still ends at the next trial's
                         start, but at most MIN minutes after the trial's end, so a long pause between two
                         trials (a break, a sensor or the arm being fixed) is left out of the window measures.
  --experiment-time      (2026-12-04, off by default; used for the paper's tables) the window measures (false sensor
                         alarms and unnecessary stops per minute) count only the windows of the experiment's time: from a
                         trial's start until the arm is back home (its robot_done event; the trial's end if the arm
                         did not move). The pause after that until the next trial starts (the keep/redo step, breaks)
                         and the time after the last trial are not counted. These windows stay in the recording for
                         everything else: the robot policies run over all windows, so a stop that outlasts its trial
                         is still followed to its end (recovery). windows_labeled.csv gets the column in_experiment.
  emg_onsets.csv         a session folder without raw/ (e.g. shared without the large raw streams) can hold the
                         movement onsets instead: written from raw/ by --write-onsets (session trial number,
                         onset, onset_src, median_latency) and then used as they are.
  decision time          movement onset -> the moment the running trial decision names the final task and keeps it
                         to the end of the trial (decode time of that window); correct block-A task trials, median.
  false moves at rest    runs of >= 3 consecutive windows decoded as a task, inside true rest (look-around, REST
                         trials, after the stop), sensors intact; per minute of such windows.
  fault detected/named   any window of the fault says "sensor problem" / names the faulted sensor; time to flag =
                         fault in place -> decode time of the first window naming it.
  intent flag            share of changing-intent, intact windows (block B) with dissonance > 0.45.
  false sensor alarms    runs of "sensor problem"/"no usable data" windows starting in intact windows, per minute.
  robot (simulated)      policies.py on the live windows: the robot acts after 3 agreeing windows that pass the
                         policy's gate, once per trial. Correct = the final task, decided on a window holding data
                         from after its cue (go cue; switch cue after a change of mind) / task trials with intact
                         sensors (blocks A, B; during a fault NOT acting is the wanted response; correct_exec over
                         all task trials is kept in the CSV); wrong = a
                         task the person did not want: another task, anything on REST trials, a task decided on
                         data from before its cue (premature; every ACT when that cue never came because the arm
                         acted first), the abandoned first task / all trials; no action
                         during faults = fault trials whose ACT (if any) was not decided on a window overlapping the
                         fault; alert = STOP during a fault (only a policy with the cause readout can alert);
                         acted on abandoned = change-of-mind trials executing the first task;
                         wait = no ACT in a deliberation window; onset to motion = onset -> ACT (correct
                         executions); unnecessary stops = halts starting in clear, intact windows per minute;
                         recovery = fault removed -> the robot has stayed out of its halt (STOP; HOLD for
                         confidence only) for 1 s, for faults it reacted to; includes the decoder's lag.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

PIPE = Path(__file__).resolve().parent
sys.path.insert(0, str(PIPE))

from policies import ALL_POLICIES, HALTS, LABELS, POLICIES, STABLE_N, Robot, as_bool, cause_kind, sensors_named  # noqa: E402

SESSIONS = PIPE.parent / "Live" / "sessions"
OUT_ROOT = PIPE.parent / "Live" / "analysis"
TASKS = ["REST", "Clock", "Bottle", "Fan", "Plant", "Wave"]
STRIDE_S = 0.248
CHANGE_S = 2.5            # after a switch cue the intent counts as changing for this long
HALF = 1.0                # a window (2 s) belongs to a period it overlaps by at least this much
OFFSET_S = 0.4            # movement offset = stop beeps + this
TRANS_MARGIN = 0.25       # windows containing an onset/offset +- this are transitions
INTENT_MIN = 0.45         # realtime_app.INTENT_FLAG_MIN
SCORED = ("P", "A", "B", "C", "D")      # practice counts since 2026-11-13; --no-practice: A-D (the rule fixed before)
MIN_PER_WIN = STRIDE_S / 60.0
PRACTICE_AS = {"clear": "A", "rest": "A", "delib": "B", "change": "B", "fault": "C", "both": "D"}
ANY_TIMING = False        # --any-timing (2026-11-30): the final task counts as a correct execution at any timing
TRIAL_WINDOWS = False     # --trial-windows (2026-11-30): leave out the windows before a session's first trial
LEAVE_OUT: dict = {}      # --leave-out (2026-11-30): {session folder name: {session trial: reason}}
MAX_GAP_S = None          # --max-gap: with --trial-windows, a trial's period ends at most this long after it
EXPERIMENT_TIME = False   # --experiment-time (2026-12-04): window measures count trial start -> arm home only
WRITE_ONSETS = False      # --write-onsets: save each session's movement onsets as emg_onsets.csv
ONSETS_FILE = "emg_onsets.csv"


def table_block(block, typ) -> str:
    """The block a trial counts with in the tables: a practice trial (P) by its type (2026-11-13)."""
    return PRACTICE_AS.get(str(typ), "A") if str(block) == "P" else str(block)


# ====================================================================== loading
def find_sessions(names=(), paths=(), all_=False):
    out = [Path(p).resolve() for p in paths]
    if names or all_:
        cands = sorted(d for d in SESSIONS.iterdir() if d.is_dir() and not d.name.startswith("_")
                       and (d / "events.csv").is_file() and "_sim_" not in d.name)
        if all_:
            out += cands
        for n in names:
            mine = [d for d in cands if d.name.endswith(f"_{n}")]
            if not mine:
                raise SystemExit(f"no session with events.csv for {n} in {SESSIONS}")
            out.extend(mine)            # a resumed session (run_experiment.py --blocks C,D) is a second folder
    seen, uniq = set(), []
    for p in out:
        if p not in seen:
            seen.add(p)
            uniq.append(p)
    return uniq


def read_csv(path, **kw):
    try:
        return pd.read_csv(path, **kw)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return pd.DataFrame()


def load_session(folder: Path):
    meta = json.loads((folder / "session.json").read_text(encoding="utf-8")) if (folder / "session.json").is_file() else {}
    ev = read_csv(folder / "events.csv", dtype={"block": str, "task": str, "detail": str, "type": str})
    w = read_csv(folder / "windows.csv")
    tr = read_csv(folder / "trials.csv")
    if ev.empty:
        raise ValueError(f"{folder.name}: no events.csv (not run with run_experiment.py)")
    for c in ("task", "detail", "block", "type"):
        ev[c] = ev[c].fillna("")
    name = meta.get("name") or folder.name.split("_")[-1]
    return SimpleNamespace(folder=folder, name=name, meta=meta, ev=ev, w=w, dec_trials=tr,
                           drop=meta.get("drop", []), raw=folder / "raw")


# ====================================================================== trials from events
def build_trials(s) -> pd.DataFrame:
    ev = s.ev[s.ev.trial.notna()].copy()
    ev["trial"] = ev.trial.astype(int)
    rows = []
    for t, g in ev.groupby("trial", sort=True):
        first = g.iloc[0]
        kinds = {}
        for r in g.itertuples(index=False):
            kinds.setdefault(r.kind, []).append(r)
        get = lambda k, i=0: kinds[k][i].t_perf if k in kinds and len(kinds[k]) > i else np.nan
        ts = kinds.get("trial_start", [first])[0]
        detail = dict(x.split("=", 1) for x in str(ts.detail).split(";") if "=" in x)
        final = str(ts.task)
        cues = kinds.get("cue", [])
        dec = kinds.get("decision", [None])[0]
        rows.append({
            "session": s.folder.name, "participant": s.name, "trial": t, "block": str(first["block"]),
            "k": first["k"], "type": str(first["type"]), "final": final, "first": detail.get("first", ""),
            "cands": detail.get("cands", ""), "fault": detail.get("fault", ""),
            "t_start": get("trial_start"), "t_look": get("look_around"), "t_fault_req": get("fault_request"),
            "t_fault_on": get("fault_on"), "t_delib_start": get("delib_start"), "t_delib_end": get("delib_end"),
            "t_cue_first": cues[0].t_perf if cues else np.nan, "t_switch": get("switch"), "t_stop": get("stop"),
            "t_fault_off": get("fault_off"), "t_end": get("trial_end"),
            "bad": "bad" in kinds, "live_decision": str(dec.task) if dec is not None else "",
            "robot_executed": str(kinds["robot_act"][0].task) if "robot_act" in kinds else "",
            "t_robot_act": get("robot_act"),
            "robot_s": float(re.search(r"s=([\d.]+)", str(kinds["robot_done"][0].detail)).group(1))
            if "robot_done" in kinds and re.search(r"s=([\d.]+)", str(kinds["robot_done"][0].detail)) else np.nan,
            "decoder_trial": int(m.group(1)) if dec is not None and (m := re.search(r"decoder_trial=(\d+)", str(dec.detail))) else np.nan,
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # the cue the movement follows: the go cue after deliberation, the first cue otherwise
    df["t_go"] = np.where(df.type.isin(["delib", "both"]), df.t_delib_end, df.t_cue_first)
    # The arm acts at the first ACT of the trial, and its beeps cut the remaining cues short: an ACT during the
    # deliberation leaves no delib_end and no go cue. The deliberation then ended at that moment (the person was
    # told to rest), and the final task was never cued (final_cued False; added 2026-11-06).
    def _cut(r):
        c = [t for t in (r.t_robot_act, r.t_stop, r.t_end) if not np.isnan(t) and t >= r.t_delib_start]
        return min(c) if c else np.nan
    open_delib = df.t_delib_start.notna() & df.t_delib_end.isna()
    df["t_delib_stop"] = df.t_delib_end
    if open_delib.any():
        df.loc[open_delib, "t_delib_stop"] = df[open_delib].apply(_cut, axis=1)
    df["final_cued"] = np.where(df.type.isin(["delib", "both"]), df.t_delib_end.notna(),
                                np.where(df.type.eq("change"), df.t_switch.notna(), df.t_cue_first.notna()))
    df["t_fault_off"] = np.where(df.fault.ne("") & df.t_fault_off.isna(), df.t_end, df.t_fault_off)
    df["scored"] = df.block.isin(SCORED) & ~df.bad
    df["task_trial"] = df.final.ne("REST")
    df["tblock"] = [table_block(b, t) for b, t in zip(df.block, df.type)]     # the block it counts with (P by type)
    return df


def unfinished_spans(trials: pd.DataFrame) -> list:
    """Trials without trial_end never finished: the session stopped during them (Ctrl+C at a prompt, the window
    closed). When their fault was removed and what the person did are unknown, and an open fault interval would turn
    every window 'ambiguous'. They are left out, with every window from their start to the next trial's start (to the
    end of the recording for the last trial). -> [(trial, t0, t1)]"""
    return spans_of(trials, trials.t_end.isna())


def bad_spans(trials: pd.DataFrame) -> list:
    """Finished trials marked bad (x during the trial, or redone with run_trial.py: r after the trial, --again,
    --bad, --trial): left out like unfinished ones, with every window from their start to the next trial's start, so
    the redo is the only attempt that counts (2026-11-10). -> [(trial, t0, t1)]"""
    return spans_of(trials, trials.t_end.notna() & trials.bad.astype(bool))


def apply_corrections(trials: pd.DataFrame, folder: Path):
    """corrections.csv in a session folder (2026-11-11): hand corrections that never change the recording, each with
    its reason. Columns trial (the session's own number), action, t_perf, reason. Action end_at: the trial counts up
    to t_perf (the experimenter forgot a confirmation, e.g. Enter at the fault-removal prompt): its end and an open
    fault's end are set to t_perf, the bad mark of the interrupted run is lifted, and the windows from t_perf to the
    next trial's start (the end of the recording for the last trial) are left out.
    -> (trials, [(trial, t0, t1)] spans to leave out, [(trial, text for the data checks)])"""
    p = folder / "corrections.csv"
    if not p.is_file():
        return trials, [], []
    trials = trials.copy()
    starts = np.sort(trials.t_start.dropna().to_numpy(float))
    spans, fixed = [], []
    for r in pd.read_csv(p).itertuples(index=False):
        if str(r.action) != "end_at":
            raise SystemExit(f"{p}: unknown action {r.action!r} (known: end_at)")
        m = trials.trial == int(r.trial)
        if not m.any():
            raise SystemExit(f"{p}: the session has no trial {r.trial}")
        t = float(r.t_perf)
        row = trials[m].iloc[0]
        trials.loc[m, "t_end"] = t
        if str(row.fault) and np.isnan(row.t_fault_off):
            trials.loc[m, "t_fault_off"] = t                # for the windows of the trial; the real removal time is
            if "fault_off_unknown" not in trials:          # unknown, so no recovery time is measured for it
                trials["fault_off_unknown"] = False
            trials.loc[m, "fault_off_unknown"] = True
        trials.loc[m, "bad"] = False
        later = starts[starts > row.t_start + 1e-6]
        spans.append((int(r.trial), t, float(later[0]) if len(later) else np.inf))
        fixed.append((int(r.trial), f"({row.block} {row.type}, {row.final}{', ' + row.fault + ' fault' if row.fault else ''}"
                                    f") counts up to t_perf {t:.2f}: {r.reason}"))
    trials["scored"] = trials.block.isin(SCORED) & ~trials.bad.astype(bool)
    return trials, spans, fixed


def save_onsets(trials: pd.DataFrame, path: Path, off: int) -> None:
    """The movement onsets of a session, detected from its raw EMG, for a copy of the session without raw/."""
    o = trials[["trial", "onset", "onset_src"]].copy()
    o["trial"] = o.trial - off
    o["median_latency"] = trials.attrs.get("median_latency", np.nan)
    o.to_csv(path, index=False, float_format="%.17g")      # 17 digits: the values read back are the same floats


def onsets_from_file(trials: pd.DataFrame, path: Path, off: int) -> pd.DataFrame:
    """detect_onsets() for a session without raw/: the onsets saved by save_onsets(), used as they are."""
    o = pd.read_csv(path, dtype={"onset_src": str}, float_precision="round_trip")   # the exact floats written
    o["trial"] = o.trial + off
    trials = trials.copy()
    m = trials[["trial"]].merge(o, on="trial", how="left")
    trials["onset"], trials["onset_src"] = m.onset.to_numpy(float), m.onset_src.fillna("").to_numpy(object)
    trials["offset"] = np.where(trials.task_trial, trials.t_stop + OFFSET_S, np.nan)
    trials.attrs["median_latency"] = float(o.median_latency.iloc[0]) if len(o) else np.nan
    return trials


def spans_of(trials: pd.DataFrame, mask) -> list:
    """(trial, its start, the next trial's start or inf) for the trials in mask."""
    starts = np.sort(trials.t_start.dropna().to_numpy(float))
    spans = []
    for r in trials[mask & trials.t_start.notna()].itertuples(index=False):
        later = starts[starts > r.t_start + 1e-6]
        spans.append((int(r.trial), float(r.t_start), float(later[0]) if len(later) else np.inf))
    return spans


def experiment_spans(trials: pd.DataFrame, ev: pd.DataFrame, off: int) -> np.ndarray:
    """--experiment-time (2026-12-04): (t0, t1) per finished trial, from its start until the arm was back home (the
    trial's robot_done event) or, if the arm did not move, the trial's end."""
    done = ev[ev.kind.eq("robot_done") & ev.trial.notna()]
    home = done.groupby(done.trial.astype(int) + off).t_perf.min().astype(float)
    t_end = trials.t_end.to_numpy(float)
    t_home = trials.trial.astype(int).map(home).to_numpy(float)
    return np.c_[trials.t_start.to_numpy(float), np.where(np.isnan(t_home), t_end, np.fmax(t_end, t_home))]


def in_spans(w: pd.DataFrame, spans) -> np.ndarray:
    """Windows lying whole inside one of the (t0, t1) spans (the rule of ev_trial in label_windows)."""
    s0, s1 = w.window_start_s.to_numpy(float), w.window_end_s.to_numpy(float)
    inside = np.zeros(len(w), bool)
    for a0, a1 in spans:
        inside |= (s0 >= a0 - 1e-6) & (s1 <= a1 + 1e-6)
    return inside


def cut_spans(w: pd.DataFrame, spans) -> pd.DataFrame:
    """Windows overlapping any (trial, t0, t1) span removed."""
    if not spans or w.empty:
        return w
    s0, s1 = w.window_start_s.to_numpy(float), w.window_end_s.to_numpy(float)
    keep = np.ones(len(w), bool)
    for _, a0, a1 in spans:
        keep &= ~((s1 > a0) & (s0 < a1))
    return w[keep].reset_index(drop=True)


# ====================================================================== EMG onsets
def load_emg(raw: Path):
    """EMG (4 channels, mV) on the PC clock, placed like realtime_app.Buffers: t = sn/500 + median(receipt - 28.5 ms - sn/500)."""
    path = raw / "imotions.txt"
    if not path.is_file():
        return None
    rows = []
    with path.open(encoding="utf-8", errors="replace") as f:
        for ln in f:
            if "Biosignalsplux" not in ln:
                continue
            p = ln.rstrip("\r\n").split("\t", 2)
            if len(p) != 3:
                continue
            q = p[2].split(";")
            if len(q) < 14:
                continue
            try:
                tick, perf = float(q[3]), float(p[1])
                rows.append((tick / 1e7 if tick > 1e9 else perf - 0.020, float(q[5]),
                             float(q[7]), float(q[9]), float(q[11]), float(q[13])))
            except ValueError:
                continue
    if len(rows) < 2000:
        return None
    a = np.asarray(rows)
    a = a[np.argsort(a[:, 1], kind="stable")]
    segs, start = [], 0
    jumps = np.nonzero((np.diff(a[:, 1]) <= 0) | (np.diff(a[:, 1]) > 5000))[0]
    for j in list(jumps) + [len(a) - 1]:
        seg = a[start:j + 1]
        start = j + 1
        if len(seg) < 500:
            continue
        sn = seg[:, 1].astype(np.int64)
        k = float(np.median(seg[:, 0] - 0.0285 - sn / 500.0))
        full = np.arange(sn[0], sn[-1] + 1)
        x = np.full((len(full), 4), np.nan)
        x[sn - sn[0]] = seg[:, 2:6]
        for c in range(4):                                   # fill dropped samples
            bad = np.isnan(x[:, c])
            if bad.any() and (~bad).any():
                x[bad, c] = np.interp(np.nonzero(bad)[0], np.nonzero(~bad)[0], x[~bad, c])
        segs.append((full / 500.0 + k, x))
    if not segs:
        return None
    from scipy.signal import butter, sosfiltfilt
    sos = butter(4, 20.0, "highpass", fs=500.0, output="sos")
    out_t, out_e = [], []
    for t, x in segs:
        if len(t) < 100:
            continue
        y = sosfiltfilt(sos, x, axis=0)
        k = 50                                               # 100 ms RMS
        c = np.cumsum(np.vstack([np.zeros((1, 4)), y ** 2]), axis=0)
        rms = np.sqrt(np.maximum(0.0, (c[k:] - c[:-k]) / k))
        out_t.append(t[k // 2: k // 2 + len(rms)])
        out_e.append(rms)
    return np.concatenate(out_t), np.vstack(out_e)


def detect_onsets(trials: pd.DataFrame, emg) -> pd.DataFrame:
    trials = trials.copy()
    trials["onset"], trials["onset_src"] = np.nan, ""
    if trials.empty:
        trials["offset"] = np.nan
        return trials
    if emg is not None:
        t, e = emg
        for i, r in trials.iterrows():
            if not r.task_trial or np.isnan(r.t_go):
                continue
            ref = r.t_cue_first if r.type == "change" else r.t_go
            b = (t >= ref - 1.5) & (t <= ref - 0.1)
            if b.sum() < 200:
                continue
            mu, sd = e[b].mean(0), e[b].std(0) + 1e-9
            win = (t >= ref + 0.05) & (t <= ref + 3.0)
            if win.sum() < 60:
                continue
            z = ((e[win] - mu) / sd).max(1)
            above = z > 5.0
            run = np.convolve(above.astype(int), np.ones(50, int), "valid") == 50       # 100 ms at 500 Hz
            if run.any():
                on = float(t[win][np.argmax(run)])
                if 0.12 <= on - ref <= 2.5 and r.fault != "EMG":
                    trials.at[i, "onset"], trials.at[i, "onset_src"] = on, "emg"
    ok = trials[(trials.onset_src == "emg") & (trials.type == "clear")]
    lat = float(np.median(ok.onset - ok.t_go)) if len(ok) >= 3 else 0.6
    miss = trials.task_trial & trials.onset.isna() & trials.t_go.notna()
    ref = np.where(trials.type == "change", trials.t_cue_first, trials.t_go)
    trials.loc[miss, "onset"] = ref[miss.to_numpy()] + lat
    trials.loc[miss, "onset_src"] = f"cue+{lat:.2f}s"
    trials["offset"] = np.where(trials.task_trial, trials.t_stop + OFFSET_S, np.nan)
    trials.attrs["median_latency"] = lat
    return trials


# ====================================================================== window labels
def _max_overlap(a0, a1, ivs):
    if not len(ivs):
        return np.zeros(len(a0)), np.full(len(a0), -1)
    iv = np.asarray(ivs, float)
    if np.isnan(iv).any():      # one interval with a missing time would make every overlap NaN: ignore it, loudly
        print(f"[analysis] WARNING: {int(np.isnan(iv).any(1).sum())} interval(s) with a missing start or end are "
              "ignored in the window labels", flush=True)
    ov = np.clip(np.minimum(a1[:, None], iv[None, :, 1]) - np.maximum(a0[:, None], iv[None, :, 0]), 0, None)
    ov = np.where(np.isnan(ov), 0.0, ov)
    return ov.max(1), np.where(ov.max(1) > 0, ov.argmax(1), -1)


def label_windows(w: pd.DataFrame, trials: pd.DataFrame) -> pd.DataFrame:
    w = w.sort_values("window_start_s").reset_index(drop=True).copy()
    s0, s1 = w.window_start_s.to_numpy(float), w.window_end_s.to_numpy(float)
    tf = trials[trials.fault.ne("") & trials.t_fault_on.notna()]
    faults = tf[["t_fault_on", "t_fault_off"]].to_numpy(float)
    fbuf = np.c_[np.where(tf.t_fault_req.notna(), tf.t_fault_req, tf.t_fault_on) - 0.5, tf.t_fault_off + 1.0] \
        if len(tf) else np.zeros((0, 2))
    td = trials[trials.t_delib_start.notna() & trials.t_delib_stop.notna()]
    delibs = td[["t_delib_start", "t_delib_stop"]].to_numpy(float)
    tc = trials[trials.t_switch.notna()]
    changes = np.c_[tc.t_switch, tc.t_switch + CHANGE_S] if len(tc) else np.zeros((0, 2))
    tt = trials[trials.task_trial & trials.t_go.notna()]
    active = np.c_[tt.t_cue_first.fillna(tt.t_go), tt.t_stop + 1.0] if len(tt) else np.zeros((0, 2))
    moves = tt[["onset", "offset"]].to_numpy(float) if len(tt) else np.zeros((0, 2))
    points = np.r_[tt.onset.to_numpy(float), tt.offset.to_numpy(float)] if len(tt) else np.zeros(0)

    f_ov, f_i = _max_overlap(s0, s1, faults)
    fb_ov, _ = _max_overlap(s0, s1, fbuf)
    d_ov, d_i = _max_overlap(s0, s1, delibs)
    c_ov, c_i = _max_overlap(s0, s1, changes)
    a_ov, _ = _max_overlap(s0 - TRANS_MARGIN, s1 + TRANS_MARGIN, active)
    m_ov, _ = _max_overlap(s0, s1, moves)
    trans = ((points[None, :] > s0[:, None] - TRANS_MARGIN) & (points[None, :] < s1[:, None] + TRANS_MARGIN)).any(1) \
        if len(points) else np.zeros(len(w), bool)

    w["fault_state"] = np.where(f_ov >= HALF, "fault", np.where(fb_ov == 0, "intact", "ambiguous"))
    w["fault_sensor"] = np.where(f_ov >= HALF, tf.fault.to_numpy()[np.maximum(f_i, 0)] if len(tf) else "", "")
    w["fault_trial"] = np.where(f_ov >= HALF, tf.trial.to_numpy()[np.maximum(f_i, 0)] if len(tf) else -1, -1)
    chg = np.maximum(d_ov, c_ov)
    w["intent_state"] = np.where(chg >= HALF, "changing", np.where((d_ov == 0) & (c_ov == 0), "clear", "ambiguous"))
    w["delib_trial"] = np.where(d_ov >= HALF, td.trial.to_numpy()[np.maximum(d_i, 0)] if len(td) else -1, -1)
    w["change_trial"] = np.where(c_ov >= HALF, tc.trial.to_numpy()[np.maximum(c_i, 0)] if len(tc) else -1, -1)
    w["transition"] = trans
    ok = ~w.transition & w.fault_state.ne("ambiguous") & w.intent_state.ne("ambiguous")
    w["cell"] = np.where(ok, w.intent_state + "_" + w.fault_state, "")
    # in a trial as the decoder counts it: the whole window between trial start and end
    spans = trials[["t_start", "t_end", "trial"]].dropna().to_numpy(float)
    w["ev_trial"] = -1
    for a0, a1, t in spans:
        w.loc[(s0 >= a0 - 1e-6) & (s1 <= a1 + 1e-6), "ev_trial"] = int(t)
    w["rest"] = (w.ev_trial >= 0) & (a_ov == 0) & (d_ov == 0) & ~w.transition
    w["move"] = (m_ov >= 1.5) & ~w.transition
    return w


# ====================================================================== decoder metrics
def _state_rows(w):
    P = w[[f"p_{t}" for t in TASKS]].to_numpy(float)
    return [SimpleNamespace(posterior=P[i], label=int(l), commit=as_bool(c))
            for i, (l, c) in enumerate(zip(w.label.to_numpy(), w.commit.to_numpy()))]


def trial_decisions(w: pd.DataFrame, trials: pd.DataFrame, trial_col: str, lag_add: float = 0.0) -> pd.DataFrame:
    """Live trial decision (decide()) and decision time per trial, from the windows the decoder put in the trial."""
    from decision import decide
    out = []
    for r in trials.itertuples(index=False):
        g = w[w[trial_col] == r.trial].sort_values("window_start_s")
        rec = {"trial": r.trial, "n_windows": len(g)}
        if not len(g):
            rec.update(decided="none", correct=False, decision_time=np.nan)
            out.append(rec)
            continue
        st = _state_rows(g)
        d = decide(st)
        decided = TASKS[d["intent"]]
        rec.update(decided=decided, correct=decided == r.final, n_move=d["n_action_windows"],
                   confidence=round(d["confidence"], 3))
        dt = np.nan
        if r.final != "REST" and decided == r.final and not np.isnan(r.onset):
            seq = [decide(st[:i])["intent"] for i in range(1, len(st) + 1)]
            target = TASKS.index(r.final)
            i = len(seq)
            while i > 0 and seq[i - 1] == target:
                i -= 1
            t_dec = (g.decoded_at_s.to_numpy(float) if "decoded_at_s" in g else g.window_end_s.to_numpy(float) + lag_add)[i]
            dt = t_dec - r.onset
        rec["decision_time"] = dt
        out.append(rec)
    return pd.DataFrame(out)


def runs(mask: np.ndarray):
    """(start, end) index pairs of runs of True."""
    m = np.r_[False, mask, False].astype(int)
    d = np.diff(m)
    return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]))


def false_moves(w: pd.DataFrame):
    """Runs of >= STABLE_N windows decoded as a task inside true rest with intact sensors; count and minutes."""
    rest = (w.rest & w.fault_state.eq("intact")).to_numpy()
    task = (w.label.to_numpy() != 0) & rest
    n = sum(1 for a, b in runs(task) if b - a >= STABLE_N)
    return n, rest.sum() * MIN_PER_WIN


def fault_metrics(w: pd.DataFrame, trials: pd.DataFrame) -> pd.DataFrame:
    rows = []
    kinds = w.cause.map(cause_kind)
    for r in trials[trials.fault.ne("") & trials.t_fault_on.notna() & trials.scored].itertuples(index=False):
        g = w[w.fault_trial == r.trial]
        k = kinds[g.index]
        named = g.cause.map(lambda c: r.fault in sensors_named(c))
        flagged = k.isin(["sensor", "nosignal"])
        t_flag = np.nan
        cand = w[(w.window_end_s > r.t_fault_on - 0.5) & (w.window_start_s < r.t_fault_off)]
        hit = cand[cand.cause.map(lambda c: r.fault in sensors_named(c))]
        if len(hit):
            t_flag = float(hit.decoded_at_s.iloc[0] - r.t_fault_on)
        rows.append({"participant": r.participant, "trial": r.trial, "block": r.block, "sensor": r.fault,
                     "fault_s": r.t_fault_off - r.t_fault_on, "n_windows": len(g), "detected": bool(flagged.any()),
                     "named": bool(named.any()), "time_to_flag": t_flag,
                     "share_flagged": float(flagged.mean()) if len(g) else np.nan})
    return pd.DataFrame(rows)


def false_alarms(w: pd.DataFrame):
    intact = w.fault_state.eq("intact").to_numpy()
    if "in_experiment" in w:                        # --experiment-time: only the experiment's time counts
        intact = intact & w.in_experiment.to_numpy(bool)
    alarm = w.cause.map(cause_kind).isin(["sensor", "nosignal"]).to_numpy()
    n = sum(1 for a, b in runs(alarm) if intact[a])
    return n, intact.sum() * MIN_PER_WIN, float(alarm[intact].mean()) if intact.any() else np.nan


# ====================================================================== simulated robot
def simulate_robot(w: pd.DataFrame, free: bool = True) -> pd.DataFrame:
    """The policies on the recorded windows; free=False for the robot experiment (acts only inside trials)."""
    w = w.sort_values("window_start_s").reset_index(drop=True).copy()
    robot = Robot(ALL_POLICIES, free=free)
    cmds = {p: [] for p in ALL_POLICIES}
    tasks = {p: [] for p in ALL_POLICIES}
    for r in w.itertuples(index=False):
        t = None if pd.isna(r.trial) or r.trial == "" else int(r.trial)
        out = robot.step(int(r.label), as_bool(r.commit), "" if pd.isna(r.cause) else str(r.cause), t)
        for p, (c, k) in out.items():
            cmds[p].append(c)
            tasks[p].append("" if k is None else TASKS[k])
    for p in ALL_POLICIES:
        w[f"sim_{p}"], w[f"sim_{p}_task"] = cmds[p], tasks[p]
    return w


def robot_metrics(w: pd.DataFrame, trials: pd.DataFrame):
    """Per-trial outcomes and per-episode responses of every policy."""
    per_trial, episodes = [], []
    sc = trials[trials.scored]
    for r in sc.itertuples(index=False):
        g = w[w.trial == r.trial]
        # the cue the final task follows: the go cue (the switch cue after a change of mind)
        t_cue = r.t_switch if r.type == "change" else r.t_go
        if np.isnan(t_cue) and r.type in ("change", "delib", "both"):
            t_cue = np.inf                      # the final task was never cued (the arm acted first): premature
        for p in ALL_POLICIES:
            act = g[g[f"sim_{p}"] == "ACT"]
            task = act[f"sim_{p}_task"].iloc[0] if len(act) else ""
            t_act = float(act.decoded_at_s.iloc[0]) if len(act) else np.nan
            w_end = float(act.window_end_s.iloc[0]) if len(act) else np.nan
            early = bool(len(act)) and not np.isnan(t_cue) and w_end <= t_cue   # decided on data from before the cue
            if not task:
                outcome = "none"
            elif r.final == "REST":
                outcome = "wrong"                                   # anything on a REST trial
            elif r.type == "change" and task == r.first:
                outcome = "abandoned"                               # the task the person gave up
            elif early and not ANY_TIMING:
                outcome = "premature"                               # decided on data from before the cue
            else:                                                   # --any-timing: the final task is right, early too
                outcome = "right" if task == r.final else "wrong"
            in_fault = np.nan                                       # fault trials: decided on faulted data?
            if r.fault and not np.isnan(r.t_fault_on):
                in_fault = bool(len(act) and w_end > r.t_fault_on and float(act.window_start_s.iloc[0]) < r.t_fault_off)
            row = {"participant": r.participant, "trial": r.trial, "block": r.block, "type": r.type,
                   "final": r.final, "fault": r.fault, "policy": p, "executed": task, "outcome": outcome,
                   # onset to motion: executions after the cue only (an early one would come before the movement)
                   "onset_to_motion": t_act - r.onset if outcome == "right" and r.type != "change" and not early
                   else np.nan,
                   "acted_on_first": outcome == "abandoned", "acted_in_fault": in_fault}
            if ANY_TIMING:
                row["acted_before_cue"] = early if task else np.nan
            per_trial.append(row)
    t_dec = w.decoded_at_s.to_numpy(float)
    for p in ALL_POLICIES:
        cmd = w[f"sim_{p}"]
        halt = cmd.isin(HALTS).to_numpy()
        # the halt a policy uses when a sensor fails: STOP if it can name the cause, HOLD if it only has confidence
        own = {"cause_aware": ("STOP",), "cause_conf": ("STOP",), "conf_only": ("HOLD",)}.get(p, ())
        held = cmd.isin(own).to_numpy()
        for r in sc[sc.fault.ne("") & sc.t_fault_on.notna()].itertuples(index=False):
            # alert during the fault: a STOP in a window of the fault
            g = w[w.fault_trial == r.trial]
            stop = bool((g[f"sim_{p}"] == "STOP").any())
            # recovery: fault removed -> the robot has been out of its halt for 1 s (4 windows). The halt usually
            # outlasts the fault by the decoder's lag (2 s window + 0.5 s delay + compute), which is counted.
            # Only for faults the policy reacted to (a halt in a window holding fault data).
            rec = np.nan
            react = own and bool(held[(w.window_end_s > r.t_fault_on).to_numpy() &
                                      (w.window_start_s < r.t_fault_off).to_numpy()].any())
            if react and not getattr(r, "fault_off_unknown", False):   # corrections.csv: removal time unknown
                idx = np.nonzero(t_dec >= r.t_fault_off)[0]
                for i in idx:
                    if not held[i:i + 4].any() and i + 4 <= len(held):
                        rec = float(t_dec[i] - r.t_fault_off)
                        break
            episodes.append({"participant": r.participant, "policy": p, "kind": "fault", "trial": r.trial,
                             "sensor": r.fault, "alert": stop, "recovery": rec})
        # waiting during deliberation: no ACT in a deliberation window
        for r in sc[sc.type.isin(["delib", "both"])].itertuples(index=False):
            g = w[w.delib_trial == r.trial]
            episodes.append({"participant": r.participant, "policy": p, "kind": "delib", "trial": r.trial,
                             "waited": not bool((g[f"sim_{p}"] == "ACT").any()), "n_windows": len(g)})
        # unnecessary halts: halt runs starting in clear, intact (non-transition) windows
        clear = w.cell.eq("clear_intact").to_numpy()
        if "in_experiment" in w:                    # --experiment-time: only the experiment's time counts
            clear = clear & w.in_experiment.to_numpy(bool)
        n = sum(1 for a, b in runs(halt) if clear[a])
        episodes.append({"participant": w.participant.iloc[0] if "participant" in w else "", "policy": p,
                         "kind": "halts", "n": n, "minutes": clear.sum() * MIN_PER_WIN,
                         "share": float(halt[clear].mean()) if clear.any() else np.nan})
    return pd.DataFrame(per_trial), pd.DataFrame(episodes)


# ====================================================================== tables
def fmt(x, d=1):
    return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def mean_sd(vals, d=1):
    v = np.asarray([x for x in vals if x is not None and not (isinstance(x, float) and np.isnan(x))], float)
    if not len(v):
        return "--"
    return f"{v.mean():.{d}f}" if len(v) == 1 else f"{v.mean():.{d}f} $\\pm$ {v.std(ddof=1):.{d}f}"


def pct(a, b):
    return 100.0 * a / b if b else np.nan


def table14_row(trials, dec, w, faults):
    sc = trials[trials.scored]
    t = sc.merge(dec, on="trial", how="left")
    t["correct"] = t.correct.fillna(False).astype(bool)
    tb = (t["tblock"] if "tblock" in t else t["block"]).astype(str)        # practice trials by their type
    A, C = t[tb == "A"], t[tb == "C"]
    dts = t[(tb == "A") & t.correct & t.task_trial.astype(bool)].decision_time.dropna()
    fm, rest_min = false_moves(w)
    row = {"trials": int(len(sc)), "acc_clear": pct(A.correct.sum(), len(A)),
           "acc_fault": pct(C.correct.sum(), len(C)),
           "acc_B": pct(t[tb == "B"].correct.sum(), (tb == "B").sum()),
           "acc_D": pct(t[tb == "D"].correct.sum(), (tb == "D").sum()),
           "decision_time": float(dts.median()) if len(dts) else np.nan, "n_decision_times": int(len(dts)),
           "false_moves_per_min": fm / rest_min if rest_min else np.nan, "rest_minutes": rest_min}
    fa_n, intact_min, fa_share = false_alarms(w)
    chg = w[w.cell.eq("changing_intact")]
    row.update({"detected": pct(faults.detected.sum(), len(faults)) if len(faults) else np.nan,
                "named": pct(faults.named.sum(), len(faults)) if len(faults) else np.nan,
                "time_to_flag": float(faults.time_to_flag.median()) if len(faults) and faults.time_to_flag.notna().any() else np.nan,
                "n_faults": int(len(faults)),
                "intent_flag": pct((chg.intent_flag > INTENT_MIN).sum(), len(chg)) if len(chg) else np.nan,
                "n_changing_windows": int(len(chg)),
                "false_alarms_per_min": fa_n / intact_min if intact_min else np.nan, "intact_minutes": intact_min,
                "alarm_share_intact": fa_share})
    return row


def table15_robot(per_trial: pd.DataFrame, eps: pd.DataFrame):
    """The robot table (Table 15, tab:robot): one row per policy, the trials and episodes given pooled."""
    rows = []
    for p in ALL_POLICIES:
        t = per_trial[per_trial.policy == p]
        e = eps[eps.policy == p]
        task = t[t.final != "REST"]
        intact = task[task.fault.fillna("").eq("")] if "fault" in task else task
        ft = t[t.acted_in_fault.notna()] if "acted_in_fault" in t else t.iloc[:0]
        f, dl, h = e[e.kind == "fault"], e[e.kind == "delib"], e[e.kind == "halts"]
        otm = t.onset_to_motion.dropna()
        rec = f.recovery.dropna() if "recovery" in f else pd.Series(dtype=float)
        rows.append({"policy": p, "label": LABELS[p], "trials": len(t), "task_trials": len(task),
                     "correct_exec_intact": pct((intact.outcome == "right").sum(), len(intact)),
                     "n_intact_task": len(intact),
                     "no_action_faults": pct((~ft.acted_in_fault.astype(bool)).sum(), len(ft)) if len(ft) else np.nan,
                     "n_fault_trials": len(ft),
                     "correct_exec": pct((task.outcome == "right").sum(), len(task)),
                     "wrong_exec": pct(t.outcome.isin(["wrong", "premature", "abandoned"]).sum(), len(t)),
                     "premature": pct((t.outcome == "premature").sum(), len(t)),
                     "no_exec_task": pct((task.outcome == "none").sum(), len(task)),
                     "acted_on_abandoned": pct(t.acted_on_first.sum(), (t.type == "change").sum()),
                     "alert_faults": pct(f.alert.sum(), len(f)) if len(f) else np.nan, "n_faults": len(f),
                     "wait_delib": pct(dl.waited.sum(), len(dl)) if len(dl) else np.nan, "n_delib": len(dl),
                     "onset_to_motion": float(otm.median()) if len(otm) else np.nan, "n_motion": len(otm),
                     "unnecessary_stops_per_min": h.n.sum() / h.minutes.sum() if len(h) and h.minutes.sum() else np.nan,
                     "halt_share_clear": float((h.share * h.minutes).sum() / h.minutes.sum()) if len(h) and h.minutes.sum() else np.nan,
                     "recovery": float(rec.median()) if len(rec) else np.nan, "n_recovery": len(rec)})
        if "acted_before_cue" in t:                     # --any-timing: how many correct executions came early
            ok = intact[intact.outcome == "right"]
            rows[-1]["correct_before_cue"] = pct(ok.acted_before_cue.fillna(False).astype(bool).sum(), len(ok))
    return pd.DataFrame(rows)


def tex14(rows):
    lines = []
    keys = [("trials", 0), ("acc_clear", 1), ("acc_B", 1), ("acc_fault", 1), ("decision_time", 2),
            ("false_moves_per_min", 2), ("detected", 0), ("named", 0), ("time_to_flag", 2), ("intent_flag", 1),
            ("false_alarms_per_min", 2)]
    for lab, r in rows:
        lines.append(f"{lab} & " + " & ".join(fmt(r.get(k), d) if k != "trials" else str(r["trials"]) for k, d in keys) + r" \\")
    lines.append(r"\midrule")
    lines.append("Mean $\\pm$ SD & " + " & ".join(mean_sd([r.get(k) for _, r in rows], d) for k, d in keys) + r" \\")
    return "\n".join(lines)


def tex15_robot(trob):
    keys = [("correct_exec_intact", 1), ("wrong_exec", 1), ("no_action_faults", 1), ("alert_faults", 1),
            ("wait_delib", 1), ("acted_on_abandoned", 1), ("onset_to_motion", 2), ("unnecessary_stops_per_min", 2),
            ("recovery", 2)]
    out = []
    for r in trob[trob.policy.isin(POLICIES)].itertuples(index=False):
        d = r._asdict()
        vals = [fmt(d[k], n) for k, n in keys]
        out.append(f"{r.label} & " + " & ".join(vals) + r" \\")
    return "\n".join(out)


# ====================================================================== one session
def process_session(s, off: int, a, label: str):
    """One session -> labelled windows and per-trial / per-episode results. Trial numbers are shifted by `off`
    so that several sessions of one participant can be pooled."""
    print(f"[analysis] {label} = {s.name}: {s.folder.name}", flush=True)
    trials = build_trials(s)
    if trials.empty:
        print(f"[analysis] {s.folder.name}: no trials in events.csv", flush=True)
        return None
    trials, spans_fix, fixed = apply_corrections(trials, s.folder)   # corrections.csv (2026-11-11)
    leave = LEAVE_OUT.get(s.folder.name, {})        # --leave-out (2026-11-30): finished trials to leave out
    if leave:
        known = set(trials.trial.astype(int))
        miss = sorted(t for t in leave if t not in known)
        if miss:
            raise SystemExit(f"--leave-out: {s.folder.name} has no trial {miss}")
        gone = trials[trials.trial.astype(int).isin(list(leave)) & (trials.t_end.isna() | trials.bad.astype(bool))]
        if len(gone):
            raise SystemExit(f"--leave-out: {s.folder.name} trial(s) {sorted(gone.trial.astype(int))} are redone or "
                             "unfinished, so they are left out already: list kept trials only")
        trials["left_out"] = [leave.get(int(t), "") for t in trials.trial]
        trials.loc[trials.left_out.ne(""), "scored"] = False
    trials["trial"] += off
    spans_fix = [(t + off, t0, t1) for t, t0, t1 in spans_fix]
    spans = unfinished_spans(trials)                # trials the session stopped during: left out with their windows
    unfinished = trials[trials.t_end.isna()]
    spans_bad = bad_spans(trials)                   # marked bad / redone: left out with their windows (2026-11-10)
    redone = trials[trials.t_end.notna() & trials.bad.astype(bool)]
    left = trials[trials.left_out.ne("")] if "left_out" in trials else trials.iloc[:0]
    spans_left = spans_of(trials, trials.left_out.ne("")) if len(left) else []   # same way, with their windows
    trials = trials[trials.t_end.notna()].reset_index(drop=True)   # bad trials stay in trials.csv, never scored
    if trials.empty:
        print(f"[analysis] {s.folder.name}: no finished trial", flush=True)
        return None
    emg = load_emg(s.raw)
    if emg is None and (s.folder / ONSETS_FILE).is_file():   # shared without raw/: the onsets saved from it
        trials = onsets_from_file(trials, s.folder / ONSETS_FILE, off)
    else:
        trials = detect_onsets(trials, emg)
        if WRITE_ONSETS and emg is not None:
            save_onsets(trials, s.folder / ONSETS_FILE, off)
    w_unf = cut_spans(s.w, spans)
    w_fix = cut_spans(w_unf, spans_fix)
    w_bad = cut_spans(w_fix, spans_bad)
    w_left = cut_spans(w_bad, spans_left)
    spans_pre = []
    if TRIAL_WINDOWS:                               # --trial-windows: nothing from before the first trial (setup)
        t_first = float(s.ev.loc[s.ev.kind.eq("trial_start"), "t_perf"].min())
        spans_pre = [(-1, -np.inf, t_first)]
    gaps = []
    if TRIAL_WINDOWS and MAX_GAP_S is not None:     # --max-gap: long pauses between trials left out
        starts = np.sort(s.ev.loc[s.ev.kind.eq("trial_start"), "t_perf"].astype(float).to_numpy())
        for r in trials.itertuples(index=False):
            later = starts[starts > r.t_start + 1e-6]
            t1 = float(later[0]) if len(later) else float(s.w.window_end_s.max()) + 1.0
            if t1 - r.t_end > MAX_GAP_S:
                gaps.append((-1, float(r.t_end) + MAX_GAP_S, t1))
        spans_pre = spans_pre + gaps
    w = cut_spans(w_left, spans_pre).copy()
    w["trial"] = pd.to_numeric(w["trial"], errors="coerce") + off
    w["participant"], w["session"] = s.name, s.folder.name
    w = label_windows(w, trials)
    if EXPERIMENT_TIME:                             # --experiment-time: the windows the window measures count
        w["in_experiment"] = in_spans(w, experiment_spans(trials, s.ev, off))
    dec = trial_decisions(w, trials, "trial")
    agree = np.nan
    if not s.dec_trials.empty:
        live = s.dec_trials.assign(trial=s.dec_trials.trial + off)
        m = dec.merge(live[["trial", "intent"]], on="trial", how="inner")
        agree = float((m.decided == m.intent).mean()) if len(m) else np.nan
    faults = fault_metrics(w, trials)
    arm = s.meta.get("robot") or "none"
    w = simulate_robot(w, free=arm == "none")
    pt, ep = robot_metrics(w, trials)
    same = float((w.robot_cause_aware == w.sim_cause_aware).mean()) if "robot_cause_aware" in w else np.nan
    if arm != "none":                   # robot experiment: what the arm executed vs the simulated cause-aware policy
        sim_first = pt[pt.policy == "cause_aware"].set_index("trial").executed
        phys = trials.set_index("trial").robot_executed.reindex(sim_first.index).fillna("")
        robot_note = (f"  - robot ({arm}): the arm acted in {int((trials.robot_executed != '').sum())} of {len(trials)} "
                      f"trials (median {trials.robot_s.median():.0f} s until home); it executed the same task as the "
                      f"simulated cause-aware policy in {100 * float((phys == sim_first.fillna('')).mean()):.0f}% of "
                      f"scored trials.")
    else:
        robot_note = None
    drop = set(s.drop)
    miss = w.missing.fillna("").astype(str).map(lambda x: set(filter(None, x.split("/"))) - drop)
    gone = sorted(set().union(*miss)) if len(miss) else []
    notes = [f"- **{label} = {s.name}** (`{s.folder.name}`): {len(trials)} trials run, {int(trials.scored.sum())} "
             f"scored, {int(trials.bad.sum())} marked bad; {len(w)} windows; lag median {w.latency_s.median():.2f} s "
             f"(95th {w.latency_s.quantile(.95):.2f} s); a sensor without data (not counting --drop "
             f"{'/'.join(sorted(drop)) or 'none'}) in {100 * miss.map(bool).mean():.0f}% of windows "
             f"({', '.join(gone) or 'none'}); "
             f"onsets {trials.onset_src.value_counts().to_dict()}; median EMG latency "
             f"{trials.attrs.get('median_latency', np.nan):.2f} s; analysis decision = live decision in "
             f"{100 * agree:.0f}% of trials; simulated robot = live robot column in {100 * same:.1f}% of windows."]
    if robot_note:
        notes.append(robot_note)
    if len(unfinished):
        gone = "; ".join(f"trial {int(r.trial)} ({r.block} {r.type}, {r.final}"
                         f"{', ' + r.fault + ' fault' if r.fault else ''})" for r in unfinished.itertuples(index=False))
        notes.append(f"  - left out, unfinished (no trial_end: the session stopped during it): {gone}; with it "
                     f"{len(s.w) - len(w_unf)} windows, from its start to the next trial's start (or the end of the "
                     f"recording).")
    if len(redone):
        gone = "; ".join(f"trial {int(r.trial)} ({r.block} {r.type}, {r.final}"
                         f"{', ' + r.fault + ' fault' if r.fault else ''})" for r in redone.itertuples(index=False))
        notes.append(f"  - left out, marked bad or redone (the redo counts instead): {gone}; with "
                     f"{len(w_fix) - len(w_bad)} windows, from each one's start to the next trial's start.")
    if len(left):
        gone = "; ".join(f"trial {int(r.trial)} ({r.block} {r.type}, {r.final}"
                         f"{', ' + r.fault + ' fault' if r.fault else ''}): {r.left_out}"
                         for r in left.itertuples(index=False))
        notes.append(f"  - left out by --leave-out (kept trials, not counted): {gone}; with {len(w_bad) - len(w_left)} "
                     f"windows, from each one's start to the next trial's start.")
    if gaps:
        notes.append(f"  - --max-gap {MAX_GAP_S / 60:g} min: {len(gaps)} pause(s) between trials left out "
                     f"({sum(b - a for _, a, b in gaps) / 60:.1f} min).")
    if spans_pre:
        notes.append(f"  - left out by --trial-windows: the {len(w_left) - len(w)} windows before the first trial "
                     f"({(len(w_left) - len(w)) * STRIDE_S / 60:.1f} min of setup).")
    if EXPERIMENT_TIME:
        n_out = int((~w.in_experiment.to_numpy(bool)).sum())
        notes.append(f"  - --experiment-time: {n_out} of the {len(w)} windows are not whole inside a trial's start "
                     f"-> arm home (or trial end) ({n_out * STRIDE_S / 60:.1f} min, the pauses between trials and "
                     "after the last one): not counted in the window measures, kept for the robot policies.")
    for trial, why in fixed:
        notes.append(f"  - corrected by hand (corrections.csv): trial {trial + off} {why}; the "
                     f"{len(w_unf) - len(w_fix)} windows after that moment are left out (what happened then is "
                     f"unknown).")
    nc = trials[trials.scored & ~trials.final_cued.astype(bool)]
    if len(nc):
        notes.append(f"  - the arm acted before the final cue in {len(nc)} scored trial(s) ("
                     + ", ".join(f"{int(r.trial)} {r.block} {r.type}" for r in nc.itertuples(index=False))
                     + "): the final task was never spoken. Their decisions are still scored against the planned "
                       "task (trials.csv final_cued = False); every ACT in them counts as premature.")
    return SimpleNamespace(w=w, trials=trials, dec=dec, faults=faults, pt=pt, ep=ep, notes=notes)


# ====================================================================== main
def main():
    global SCORED, ANY_TIMING, TRIAL_WINDOWS, MAX_GAP_S, WRITE_ONSETS, EXPERIMENT_TIME
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trial-windows", action="store_true",
                    help="window measures from trial periods only: leave out the windows before each session's first "
                         "trial (setup; paper's tables)")
    ap.add_argument("--max-gap", type=float, default=None, metavar="MIN",
                    help="with --trial-windows: a trial's period ends at most MIN minutes after the trial (long pauses between trials left out)")
    ap.add_argument("--experiment-time", action="store_true",
                    help="window measures count only the windows from a trial's start until the arm is back home (the "
                         "trial's end if the arm did not move): pauses between trials and after the last one are not "
                         "counted (paper's tables)")
    ap.add_argument("--write-onsets", action="store_true",
                    help="save each session's movement onsets (from raw/) as emg_onsets.csv in its folder")
    ap.add_argument("--no-practice", action="store_true",
                    help="leave the practice trials (block P) out of the trial measures: the rule fixed before the "
                         "experiment (practice counts since 2026-11-13)")
    ap.add_argument("--any-timing", action="store_true",
                    help="robot executions of the final task count as correct whatever their timing, also when "
                         "decided on data from before the final cue (paper's tables)")
    ap.add_argument("--leave-out", default=None, metavar="CSV",
                    help="CSV with columns session,trial,reason: kept trials left out with their windows, like a "
                         "redone attempt (not used for the paper's tables)")
    ap.add_argument("--session", action="append", default=[], help="session folder (repeatable)")
    ap.add_argument("--name", action="append", default=[],
                    help="participant: all sessions of that name (repeatable); rename a failed attempt to start with _")
    ap.add_argument("--all", action="store_true", help="every session with events.csv (not tests, not rehearsals)")
    ap.add_argument("--out", default=None, help="output folder (default Live/analysis/<date>_<names>)")
    a = ap.parse_args()
    if a.no_practice:
        SCORED = tuple(b for b in SCORED if b != "P")
    ANY_TIMING = a.any_timing
    TRIAL_WINDOWS = a.trial_windows
    MAX_GAP_S = 60.0 * a.max_gap if a.max_gap is not None else None
    EXPERIMENT_TIME = a.experiment_time
    WRITE_ONSETS = a.write_onsets
    if a.leave_out:
        lo = pd.read_csv(a.leave_out, dtype={"session": str, "reason": str})
        for r in lo.itertuples(index=False):
            LEAVE_OUT.setdefault(Path(str(r.session)).name, {})[int(r.trial)] = \
                str(r.reason) if isinstance(r.reason, str) and r.reason.strip() else "left out (--leave-out)"

    folders = find_sessions(a.name, a.session, a.all)
    if not folders:
        raise SystemExit("no session given (--session, --name or --all)")
    stray = sorted(set(LEAVE_OUT) - {f.name for f in folders})
    if stray:
        raise SystemExit(f"--leave-out names session(s) that are not analysed here: {stray}")
    sessions = []
    for f in folders:
        try:
            s = load_session(f)
        except ValueError as e:
            print(f"[analysis] skipping {f.name}: {e}", flush=True)
            continue
        if s.w.empty:
            print(f"[analysis] skipping {f.name}: no windows.csv (a dry run?)", flush=True)
            continue
        sessions.append(s)
    if not sessions:
        raise SystemExit("nothing to analyse")
    # one participant can have several sessions (a session resumed with run_experiment.py --blocks ...)
    by_name: dict = {}
    for s in sessions:
        by_name.setdefault(s.name, []).append(s)
    names = list(by_name)
    plab = {n: f"L{i + 1}" for i, n in enumerate(names)}
    out = Path(a.out) if a.out else OUT_ROOT / f"{datetime.now():%Y-%m-%d_%H-%M}_{'_'.join(names)[:60]}"
    out.mkdir(parents=True, exist_ok=True)

    def cat(frames):
        frames = [f for f in frames if f is not None and len(f)]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    all_w, all_tr, all_dec, all_f, all_pt, all_ep, rows14, notes = [], [], [], [], [], [], [], []
    for name, group in by_name.items():
        res = []
        for j, s in enumerate(sorted(group, key=lambda x: x.folder.name)):
            r = process_session(s, 1000 * j, a, plab[name])
            if r is not None:
                res.append(r)
                notes.extend(r.notes)
        if not res:
            continue
        W_p, TR_p, F_p = cat([r.w for r in res]), cat([r.trials for r in res]), cat([r.faults for r in res])
        D_p = cat([r.dec for r in res])
        rows14.append((plab[name], {**table14_row(TR_p, D_p, W_p, F_p), "participant": name, "sessions": len(res)}))
        all_dec.append(D_p.assign(model="V4", participant=name))
        all_w.append(W_p)
        all_tr.append(TR_p)
        all_f.append(F_p)
        all_pt.append(cat([r.pt for r in res]))
        all_ep.append(cat([r.ep for r in res]))
    if not rows14:
        raise SystemExit("no trials in these sessions")

    W = pd.concat(all_w, ignore_index=True)
    TR = pd.concat(all_tr, ignore_index=True)
    DEC = pd.concat(all_dec, ignore_index=True)
    FA = pd.concat(all_f, ignore_index=True) if any(len(f) for f in all_f) else pd.DataFrame()
    PT = pd.concat(all_pt, ignore_index=True)
    EP = pd.concat(all_ep, ignore_index=True)
    t14 = pd.DataFrame([{"label": lab, **r} for lab, r in rows14])
    trob = table15_robot(PT, EP)

    W.to_csv(out / "windows_labeled.csv", index=False)
    TR.merge(DEC[DEC.model == "V4"].drop(columns=["model"]), on=["participant", "trial"], how="left") \
        .to_csv(out / "trials.csv", index=False)
    DEC.to_csv(out / "trial_decisions.csv", index=False)
    FA.to_csv(out / "faults.csv", index=False)
    PT.to_csv(out / "robot_trials.csv", index=False)
    EP.to_csv(out / "robot_episodes.csv", index=False)
    t14.to_csv(out / "table14_live.csv", index=False)
    trob.to_csv(out / "table15_robot.csv", index=False)
    (out / "table14_live.tex").write_text(tex14(rows14) + "\n", encoding="utf-8")
    (out / "table15_robot.tex").write_text(tex15_robot(trob) + "\n", encoding="utf-8")

    # ---------------------------------------------------------------- summary
    def md(df, cols, d=1):
        head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
        body = "".join("| " + " | ".join(fmt(v, d) if isinstance(v, float) else str(v) for v in r) + " |\n"
                       for r in df[cols].itertuples(index=False))
        return head + body

    S = [f"# Live experiment analysis, {datetime.now():%Y-%m-%d %H:%M}\n",
         f"Sessions: {', '.join(s.folder.name for s in sessions)}\n",
         "Practice trials (block P): " + ("counted, the clear and rest ones with block A and the deliberation and "
                                          "change-of-mind ones with block B (since 2026-11-13)\n" if "P" in SCORED
                                          else "left out of the trial measures (--no-practice)\n"),
         *(["Robot executions (--any-timing, 2026-11-30): the final task counts as a correct execution whatever its "
            "timing, also when decided on data from before the final cue; robot_trials.csv acted_before_cue and "
            "table15_robot correct_before_cue keep the timing.\n"] if ANY_TIMING else []),
         *([f"Trials left out by --leave-out ({a.leave_out}): {sum(len(v) for v in LEAVE_OUT.values())}, listed "
            "in the data checks.\n"] if LEAVE_OUT else []),
         *(["Window measures from trial periods only (--trial-windows): the windows before each session's first "
            "trial are left out.\n"] if TRIAL_WINDOWS else []),
         *(["Window measures from the experiment's time only (--experiment-time, 2026-12-04): false sensor alarms "
            "and unnecessary stops count the windows from each trial's start until the arm was back home (the "
            "trial's end if the arm did not move); the pauses between trials and after the last one are not counted "
            "(windows_labeled.csv in_experiment).\n"] if EXPERIMENT_TIME else []),
         "## Data checks\n", *notes, "",
         "## Table 14 (tab:live), V4 live\n",
         md(t14, ["label", "participant", "trials", "acc_clear", "acc_fault", "acc_B", "acc_D", "decision_time",
                  "false_moves_per_min", "detected", "named", "time_to_flag", "intent_flag", "false_alarms_per_min"], 2),
         "LaTeX rows: `table14_live.tex`.",
         "\n## Table 15 (tab:robot), simulated policies on the live windows\n",
         md(trob, ["label", "trials", "correct_exec_intact", "n_intact_task"]
            + (["correct_before_cue"] if "correct_before_cue" in trob else [])
            + ["correct_exec", "wrong_exec", "premature",
               "no_exec_task", "no_action_faults", "n_fault_trials", "acted_on_abandoned", "alert_faults",
               "wait_delib", "onset_to_motion", "unnecessary_stops_per_min", "halt_share_clear", "recovery"], 2),
         "The paper's table: correct executions with intact sensors (`correct_exec_intact`), wrong executions, no "
         "action during faults, alert, wait, acted on abandoned, onset to motion, unnecessary stops, recovery. "
         "`correct_exec` (over all task trials, faults included) is kept for reference.\n",
         "`cause_conf` (cause-aware gate + confidence) is an extra variant, not in the paper table.\n",
         "## Faults\n", md(FA, ["participant", "trial", "block", "sensor", "fault_s", "detected", "named", "time_to_flag", "share_flagged"], 2)
         if len(FA) else "No fault trials.\n",
         "\n## Definitions\n", "See the docstring of live_analysis.py (fixed before the experiment).\n"]
    (out / "summary.md").write_text("\n".join(S), encoding="utf-8")

    pd.set_option("display.width", 200)
    print("\nTable 14 (V4 live):")
    print(t14[["label", "participant", "trials", "acc_clear", "acc_B", "acc_fault", "decision_time",
               "false_moves_per_min", "detected", "named", "time_to_flag", "intent_flag",
               "false_alarms_per_min"]].round(2).to_string(index=False))
    print("\nTable 15 (robot policies):")
    print(trob[["label", "correct_exec_intact", "wrong_exec", "no_action_faults", "alert_faults", "wait_delib",
               "acted_on_abandoned", "onset_to_motion", "unnecessary_stops_per_min",
               "recovery"]].round(2).to_string(index=False))
    print(f"\n[analysis] outputs in {out}", flush=True)


if __name__ == "__main__":
    main()
