"""realtime_app.py -- live intent decoding: iMotions (EEG, EMG) + Neon glasses (eye data).

Started by realtime_intent.py.

    python realtime_intent.py                               # live devices
    python realtime_intent.py --replay-export <iMotions export>.csv
    python realtime_intent.py --simulate ../Live/sessions/<session>     # a recorded session, no sensors

Console commands while it runs (type, then Enter):
    s        start a trial            s 1   start a trial, cued task 1 (Clock)
    e        end the trial and print its intent
    q        quit

Where the data comes from
-------------------------
* EEG and EMG: iMotions Event Forwarding (TCP 8088). iMotions only forwards a
  reduced gaze set, so eye data is NOT taken from here.
* Eye data: the Neon Companion phone, over its real-time API. Every sample the
  phone streams is identical to the phone's own recording (checked on three
  trials, 2026-09-16), and the conversion to iMotions' export columns below was
  verified exactly against an iMotions import of the same trial (Sub-38 T110):
  gaze/pupil/eyeball/optical axis unchanged; accel x 9.80665; head rotation from
  the quaternion as scipy extrinsic "xyz" Euler: pitch = e0 + 90, roll = e1 + 7,
  yaw = e2.

Timeline
--------
All samples are placed on this PC's performance-counter clock the way the
iMotions export places them, because that is the timeline the model was
trained on (measured against the export of trial "real Time" T01):
* EEG at its LSL timestamp, shifted so it lands on iMotions' receipt time;
* EMG on its sample-number grid, 28.5 ms before iMotions' receipt time;
* eye data at the phone's capture time, converted with the measured
  phone-to-PC clock offset (the glasses-sync alignment offline).

Each update builds an export-shaped table from the last --buffer seconds and runs
the validated Phase 1A-5A functions on it (realtime_pipeline.ValidatedChain).
Windows are 2 s long every 0.248 s, as in training. A window is decoded once the
data --delay seconds past its end has arrived: validate_realtime.py measures how
much that delay buys against the offline, whole-trial preprocessing.
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import csv
import io
import multiprocessing as mp
import queue
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

PIPE = Path(__file__).resolve().parent
sys.path.insert(0, str(PIPE))

from decision import TASK_NAMES, decide                              # noqa: E402
from policies import POLICIES, Robot                                # noqa: E402
from realtime_pipeline import (ValidatedChain, read_export, STRIDE,  # noqa: E402
                               separate_duplicate_timestamps)
from realtime_streams import (GAZE_COLS, IMU_COLS, Clock, imu_clock_gap, imu_ok,  # noqa: E402
                              neon_gaze_row, neon_imu_row, no_power_throttling,
                              parse_imotions_line, stream_worker)

EMG_EXPORT_SHIFT_S = -0.0285        # export EMG time minus iMotions receipt time
EMG_FS = 500.0
STRIDE_S = STRIDE / 250.0           # 0.248 s
STALE_S = 2.0                       # a stream silent this long is decoded as missing
SESSIONS = PIPE.parent / "Live" / "sessions"
MODS = ("EEG", "EMG", "ET")

# V4 cause readout (why is the model unsure?). Set on V4's outputs for the post-freeze subjects
# Sub-34/35/37 with clean sensors: a present sensor's reliability r < 0.2 occurred in 0 % (EEG),
# 0.2 % (EMG) and 1.1 % (ET) of windows; the intent flag (dissonance) > 0.45 in 0.1 % of pure REST,
# 7 % of pure movement and 31 % of transition windows.
SENSOR_R_MIN = 0.2
INTENT_FLAG_MIN = 0.45


def make_system(model: str, folds, seeds):
    """The decoder behind the live loop: BioGazeFormer ('v4', the paper's model)."""
    if model != "v4":
        raise ValueError(f"unknown model {model!r}: only 'v4' (BioGazeFormer) is available")
    from v4_decoder import V4System                                 # noqa: E402  (imports torch + V4 code)
    return V4System(folds=folds, seed=(seeds or [42])[0])


def present_sensors(st, missing=()):
    gone = set(missing) | set(filter(None, str(getattr(st, "absent", "")).split("/")))
    return [m for m in MODS if m not in gone]


def cause_of(st, missing=()) -> str:
    """One line the operator (or robot) can act on: which sensor to check, or 'wait for the person'."""
    if not hasattr(st, "sensor_flag"):
        return ""                                                  # no cause readout
    # a sensor that streams (not missing, not --drop) but delivered no valid sample in the window,
    # e.g. glasses not worn: the model treats it as absent, the operator must still be told
    silent = [m for m in filter(None, str(getattr(st, "absent", "")).split("/")) if m not in missing]
    present = present_sensors(st, missing)
    bad = [m for m in present if st.reliability[MODS.index(m)] < SENSOR_R_MIN]
    if len(bad) == len(present):         # nothing usable left: the belief is vacuous, not "unclear intent"
        return "no usable sensor data"
    if silent or bad:
        return "sensor problem: " + "/".join(bad + [f"{m} (no valid data)" for m in silent])
    if st.intent_flag > INTENT_FLAG_MIN:
        return "intent unclear or changing"
    return "clear"

EEG_COLS = [f"Ch{i}" for i in range(1, 9)]
EMG_COLS = [c for i in range(1, 5) for c in (f"Ch{i} EMG raw", f"Ch{i} EMG")]


class RunningMedian:
    def __init__(self, n=1500):
        self.buf = collections.deque(maxlen=n)
        self.value = None
        self._since = 0

    def add(self, v):
        self.buf.append(v)
        self._since += 1
        if self.value is None and len(self.buf) >= 25 or self._since >= 250:
            self.value = float(np.median(self.buf))
            self._since = 0


class Buffers:
    """Recent samples per modality on the PC performance-counter timeline (seconds)."""

    def __init__(self, horizon_s=20.0):
        self.lock = threading.Lock()
        self.horizon = horizon_s
        # (time key, LSL timestamp, ch1..ch8): the key is the LSL time live (the export
        # time is assigned at build time) and already the export time in export replay
        self.eeg = collections.deque()
        # (time key, sample number, raw1, mV1, ..., raw4, mV4): key is the sample number live
        self.emg = collections.deque()
        self.gaze = collections.deque()    # (t, GAZE_COLS...)
        self.imu = collections.deque()     # (t, IMU_COLS...)
        self.eeg_k = RunningMedian()       # receipt - LSL
        self.emg_k = RunningMedian()       # receipt + shift - sn/fs
        self.fixed_t = False               # export replay: rows already carry export times
        self.replay = False                # capture replay: arrival clocks are not "now"
        self.last_seen = {"EEG": -np.inf, "EMG": -np.inf, "ET": -np.inf}
        self.counts = collections.Counter()
        self.recent = {"EMG": collections.deque(maxlen=1000), "worn": collections.deque(maxlen=400)}

    # -------------------------------------------------------------- ingest
    def add_eeg(self, receipt, lsl, chans):
        with self.lock:
            self.eeg_k.add(receipt - lsl)
            self.eeg.append((lsl, lsl, *chans))
            self.last_seen["EEG"] = receipt
            self.counts["EEG"] += 1

    def add_emg(self, receipt, sn, raw_mv):
        with self.lock:
            self.emg_k.add(receipt + EMG_EXPORT_SHIFT_S - sn / EMG_FS)
            self.emg.append((sn, sn, *raw_mv))
            self.last_seen["EMG"] = receipt
            self.counts["EMG"] += 1
            self.recent["EMG"].append(raw_mv[1])

    def add_gaze(self, t, row):
        with self.lock:
            self.gaze.append((t, *row))
            self.last_seen["ET"] = max(self.last_seen["ET"], t)
            self.counts["ET"] += 1
            self.recent["worn"].append(row[-1] > 0)

    def add_imu(self, t, row):
        with self.lock:
            self.imu.append((t, *row))
            self.counts["IMU"] += 1

    def add_export_rows(self, eeg, emg, et):
        """Export replay: rows already on the export timeline (seconds)."""
        with self.lock:
            self.fixed_t = True
            self.eeg.extend(eeg)
            self.emg.extend(emg)
            self.gaze.extend(et)

    # -------------------------------------------------------------- timeline
    def active(self):
        """Streams that are delivering: data within STALE_S live, or any data in a replay."""
        with self.lock:
            present = {"EEG": bool(self.eeg), "EMG": bool(self.emg), "ET": bool(self.gaze)}
            if self.fixed_t or self.replay:
                return {m for m, p in present.items() if p}
            now = time.perf_counter()
            return {m for m, p in present.items() if p and now - self.last_seen[m] <= STALE_S}

    def frontier(self, need=None):
        """Latest time up to which every active modality has delivered data."""
        need = self.active() if need is None else need
        with self.lock:
            ends = []
            if self.eeg and "EEG" in need:
                ends.append(self._eeg_t(self.eeg[-1]))
            if self.emg and "EMG" in need:
                ends.append(self._emg_t(self.emg[-1]))
            if self.gaze and "ET" in need:
                ends.append(self.gaze[-1][0])
            return min(ends) if ends else None, max(ends) if ends else None

    def _eeg_t(self, r):
        return r[0] if self.fixed_t else r[0] + (self.eeg_k.value or 0.0)

    def _emg_t(self, r):
        return r[0] if self.fixed_t else r[0] / EMG_FS + (self.emg_k.value or 0.0)

    def ready(self, active):
        """Every active EEG/EMG stream has enough samples to place it on the timeline."""
        if self.fixed_t:
            return bool(active)
        return bool(active) and ("EEG" not in active or self.eeg_k.value is not None) \
            and ("EMG" not in active or self.emg_k.value is not None)

    def prune(self, before):
        with self.lock:
            while self.eeg and self._eeg_t(self.eeg[0]) < before:
                self.eeg.popleft()
            while self.emg and self._emg_t(self.emg[0]) < before:
                self.emg.popleft()
            while self.gaze and self.gaze[0][0] < before:
                self.gaze.popleft()
            while self.imu and self.imu[0][0] < before - 1.0:
                self.imu.popleft()

    # -------------------------------------------------------------- table
    def table(self, lo, hi, fill=()) -> pd.DataFrame:
        """Samples in [lo, hi] as an iMotions-export-shaped table (Timestamp in ms).

        `fill` names EEG/EMG streams that are missing. Phase 1A's input gate refuses
        a table without all 8 EEG and 4 EMG channels, so a missing stream gets
        zero-valued placeholder rows here, and the decoder then sets that modality's
        inputs and mask to 0 -- the same "modality absent" encoding the model was
        trained and evaluated with.
        """
        with self.lock:
            eeg = [r for r in self.eeg if lo <= self._eeg_t(r) <= hi]
            emg = [r for r in self.emg if lo <= self._emg_t(r) <= hi]
            gaze = [r for r in self.gaze if lo <= r[0] <= hi]
            imu = [r for r in self.imu if lo - 1.0 <= r[0] <= hi + 1.0]
            eeg_t = [self._eeg_t(r) for r in eeg]
            emg_t = [self._emg_t(r) for r in emg]
        grid = np.arange(lo, hi, 0.002)
        if "EEG" in fill:
            # Phase 1A rejects long runs of identical EEG vectors, so the placeholder is low-level noise
            # (deterministic); the decoder zeroes this modality's inputs and mask afterwards anyway.
            ph = np.random.default_rng(0).normal(0.0, 1.0, (len(grid), 8))
            eeg = [(t, t, *ph[i]) for i, t in enumerate(grid)]
            eeg_t = list(grid)
        if "EMG" in fill:
            emg = [(t, float(i), *([0.0] * 8)) for i, t in enumerate(grid)]
            emg_t = list(grid)
        parts = []
        if eeg:
            a = np.asarray(eeg, float)
            d = pd.DataFrame(a[:, 2:], columns=EEG_COLS)
            d.insert(0, "LSL Timestamp", a[:, 1])
            d.insert(0, "Timestamp", np.asarray(eeg_t) * 1000.0)
            parts.append(d)
        if emg:
            a = np.asarray(emg, float)
            d = pd.DataFrame(a[:, 2:], columns=EMG_COLS)
            d.insert(0, "SampleNumber", a[:, 1])
            d.insert(0, "Timestamp", np.asarray(emg_t) * 1000.0)
            parts.append(d)
        if gaze:
            a = np.asarray(gaze, float)
            cols = GAZE_COLS if a.shape[1] == len(GAZE_COLS) + 1 else GAZE_COLS + IMU_COLS
            d = pd.DataFrame(a[:, 1:], columns=cols)
            if imu and cols is GAZE_COLS:
                b = np.asarray(imu, float)
                tg, ti = a[:, 0], b[:, 0]
                for j, c in enumerate(IMU_COLS, start=1):
                    y = b[:, j]
                    if c == "ET_HeadRotationYaw":           # interpolate an angle across +-180
                        y = np.degrees(np.unwrap(np.radians(y)))
                        v = np.interp(tg, ti, y)
                        d[c] = (v + 180.0) % 360.0 - 180.0
                    else:
                        d[c] = np.interp(tg, ti, y)
            d.insert(0, "Timestamp", a[:, 0] * 1000.0)
            parts.append(d)
        if not parts:
            return pd.DataFrame()
        df = pd.concat(parts, ignore_index=True).sort_values("Timestamp", kind="mergesort")
        return separate_duplicate_timestamps(df.reset_index(drop=True))


class Decoder:
    """Turns buffered data into per-window intent states as windows become complete."""

    def __init__(self, bufs: Buffers, chain: ValidatedChain, system,
                 buffer_s=8.0, delay_s=0.5, subject=99, log_dir=None, print_windows=True, drop=(),
                 robot_free=True):
        self.bufs, self.chain, self.system = bufs, chain, system
        self.buffer_s, self.delay_s = buffer_s, delay_s
        # sensors to decode as absent even while they stream (e.g. EEG when the cap is not worn: its
        # noise would otherwise reach the fused path); same encoding as a lost stream (X = M = 0)
        self.drop = {m.strip().upper() for m in drop if m.strip()}
        self.subject = subject
        self.next_start = None
        self.done_until = None              # start of the last window whose decoding has finished (or failed)
        self.print_windows = print_windows
        self.trial = None
        self.trial_rows = []
        self.lock = threading.Lock()
        self.log_dir = log_dir
        self.stats = collections.Counter()
        self.last_error = None
        # what a robot would do with each window, under the paper's three policies (policies.py)
        self.robot = Robot(free=robot_free)      # robot experiment: acts only inside trials
        if log_dir:
            log_dir.mkdir(parents=True, exist_ok=True)
            self._wf = (log_dir / "windows.csv").open("w", newline="", encoding="utf-8")
            self._ww = csv.writer(self._wf)
            self._ww.writerow(["wall_time", "window_start_s", "window_end_s", "decoded_at_s", "latency_s",
                               "label", "name", "confidence", "margin", "p_action", "commit",
                               "r_EEG", "r_EMG", "r_ET", "trial", "missing"]
                              + [f"p_{TASK_NAMES[i]}" for i in range(6)]
                              + ["model", "sensor_flag", "intent_flag", "u_sensor", "conflict", "cause", "vacuity"]
                              + [c for p in POLICIES for c in (f"robot_{p}", f"robot_{p}_task")])
            self._tf = (log_dir / "trials.csv").open("w", newline="", encoding="utf-8")
            self._tw = csv.writer(self._tf)
            self._tw.writerow(["trial", "started", "ended", "cued", "intent", "confidence", "margin",
                               "p_action", "commit", "basis", "n_windows", "n_action_windows", "correct",
                               "t_start_s", "t_end_s", "model", "mean_r_EEG", "mean_r_EMG", "mean_r_ET",
                               "sensor_note"])

    @property
    def model_name(self) -> str:
        return "V4"

    def say(self, message):
        """Trial messages. Live mode replaces this with a queue printed by the main loop."""
        print(message, flush=True)

    def close(self):
        if self.log_dir:
            self._wf.close()
            self._tf.close()

    # -------------------------------------------------------------- trials
    def start_trial(self, cued=None):
        with self.lock:
            n = (self.trial["n"] + 1) if self.trial else 1
            _, hi = self.bufs.frontier()
            self.trial = {"n": n, "t0": hi if hi is not None else 0.0, "t1": None, "cued": cued,
                          "wall0": datetime.now().strftime("%H:%M:%S")}
            self.trial_rows = []
        cue = f" (cued {TASK_NAMES[cued]})" if cued is not None else ""
        self.say(f"\n>>> trial {n} started{cue}. Type 'e' + Enter when the task is done.\n")

    def end_trial(self):
        with self.lock:
            if not self.trial or self.trial["t1"] is not None:
                self.say(">>> no trial running (type 's' to start one)")
                return
            _, hi = self.bufs.frontier()
            self.trial["t1"] = hi if hi is not None else self.trial["t0"]
        # windows ending up to the stop time still have to be decoded. Wait for their decoding to FINISH: step()
        # moves next_start past a batch before the ~0.4 s chain runs on it, so waiting on next_start alone
        # reported trials without their last one or two windows (found 2026-10-11).
        deadline = time.time() + self.delay_s + 3.0
        while time.time() < deadline and (self.done_until is None or
                                          self.done_until + STRIDE_S + 2.0 <= self.trial["t1"] + 1e-6):
            time.sleep(0.05)
        self.report_trial()

    def report_trial(self):
        tr = self.trial
        if tr is None or tr["t1"] is None:
            return
        states = [s for (start, s) in self.trial_rows if start >= tr["t0"] - 1e-6 and start + 2.0 <= tr["t1"] + 1e-6]
        if not states:
            self.say(f"\n>>> trial {tr['n']}: no complete 2 s window between start and stop "
                     f"(trial lasted {tr['t1'] - tr['t0']:.1f} s)\n")
            return
        d = decide(states)
        cued = tr["cued"]
        ok = "" if cued is None else ("  CORRECT" if d["intent"] == cued else f"  MISS (cued {TASK_NAMES[cued]})")
        # per-sensor mean reliability over the trial (only windows where the sensor had data)
        mean_r, note = {}, ""
        for j, m in enumerate(MODS):
            vals = [s.reliability[j] for s in states if m in present_sensors(s)]
            mean_r[m] = round(float(np.mean(vals)), 3) if vals else ""
        if self.model_name == "V4":
            bad = [m for m in MODS if mean_r[m] != "" and mean_r[m] < SENSOR_R_MIN]
            gone = [m for m in MODS if mean_r[m] == "" and m not in self.drop]   # --drop is intended, not a fault
            note = "; ".join(([f"check {'/'.join(bad)} (unreliable)"] if bad else [])
                             + ([f"no {'/'.join(gone)} data"] if gone else []))
        self.say(f"\n>>> TRIAL {tr['n']}: {d['name'].upper()}  confidence {d['confidence']:.2f}  "
                 f"commit={'yes' if d['commit'] else 'no'}  ({d['n_windows']} windows, "
                 f"{d['n_action_windows']} movement){ok}" + (f"   [sensors: {note}]" if note else "") + "\n")
        if self.log_dir:
            self._tw.writerow([tr["n"], tr["wall0"], datetime.now().strftime("%H:%M:%S"),
                               "" if cued is None else TASK_NAMES[cued], d["name"], round(d["confidence"], 4),
                               round(d["margin"], 4), round(d["p_action"], 4), d["commit"], d["basis"],
                               d["n_windows"], d["n_action_windows"], "" if cued is None else d["intent"] == cued,
                               round(tr["t0"], 4), round(tr["t1"], 4), self.model_name,
                               mean_r["EEG"], mean_r["EMG"], mean_r["ET"], note])
            self._tf.flush()

    # -------------------------------------------------------------- decoding
    def step(self, clock_now=None):
        """Decode every window that became complete. Returns the number decoded."""
        active = self.bufs.active()
        if not self.bufs.ready(active):
            return 0
        lo_f, hi_f = self.bufs.frontier(active)
        if lo_f is None:
            return 0
        fill = [m for m in ("EEG", "EMG") if m not in active or m in self.drop]
        missing = fill + ([] if "ET" in active and "ET" not in self.drop else ["ET"])
        if self.next_start is None:
            self.next_start = lo_f          # first window starts when every stream is flowing
            return 0
        due = []
        while self.next_start + 2.0 + self.delay_s <= lo_f:
            due.append(self.next_start)
            self.next_start += STRIDE_S
        if not due:
            return 0
        if len(due) > 8:                     # fell behind: skip ahead rather than lag further
            self.stats["skipped"] += len(due) - 4
            due = due[-4:]
        try:
            return self._decode(due, lo_f, fill, missing, clock_now)
        finally:
            self.done_until = due[-1]        # end_trial() waits for this, not for next_start

    def _decode(self, due, lo_f, fill, missing, clock_now):
        hi = lo_f
        lo = min(hi - self.buffer_s, due[0] - 0.5)
        tab = self.bufs.table(lo, hi, fill=fill)
        t_run = time.perf_counter()
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                cache = self.chain.phase4(self.chain.phase1b(self.chain.phase1a(tab, self.subject, 0, 1)))
            b0 = float(tab["Timestamp"].iloc[0]) / 1000.0
            t_abs = b0 + np.asarray(cache["t"], float)
            idx, keep = [], []
            for s in due:
                i = int(np.argmin(np.abs(t_abs - s)))
                if abs(t_abs[i] - s) <= 0.004 and i + 500 <= len(t_abs):
                    idx.append(i)
                    keep.append(s)
            if not idx:
                self.stats["no_window"] += len(due)
                return 0
            X, M, st, _ = self.chain.phase5a(cache, starts=idx)
            if X is None:
                self.stats["low_coverage"] += len(idx)
                return 0
            starts = [keep[idx.index(int(np.argmin(np.abs(np.asarray(cache["t"]) - s))))] for s in st]
            for m in fill + (["ET"] if "ET" in self.drop else []):   # placeholder rows / dropped -> absent
                X[m][:] = 0.0
                M[m][:] = 0.0
            states = self.system.decoder.predict(X, M)
        except Exception as e:
            self.stats["errors"] += 1
            self.last_error = f"{type(e).__name__}: {e}"
            return 0
        chain_s = time.perf_counter() - t_run
        now = clock_now if clock_now is not None else time.perf_counter()
        self.stats["windows"] += len(states)
        self.stats["chain_ms_sum"] += chain_s * 1000
        self.stats["cycles"] += 1
        with self.lock:
            trial = self.trial
            for s, stt in zip(starts, states):
                in_trial = trial is not None and s >= trial["t0"] - 1e-6 and (trial["t1"] is None or s + 2.0 <= trial["t1"])
                if in_trial:
                    self.trial_rows.append((s, stt))
                self._emit(s, stt, now, trial["n"] if in_trial else "", missing)
        self.bufs.prune(hi - max(self.buffer_s, 12.0) - 2.0)
        if self.log_dir:
            self._wf.flush()
        return len(states)

    def _emit(self, s, st, now, trial, missing=()):
        latency = now - (s + 2.0)
        r = st.reliability
        miss = f"  [no {'/'.join(missing)}]" if missing else ""
        cause = cause_of(st, missing)
        robot = self.robot.step(st.label, st.commit, cause, trial if trial != "" else None)
        if self.print_windows:
            bar = "#" * int(round(st.p_action * 10))
            cmd, task = robot["cause_aware"]
            print(f"{datetime.now():%H:%M:%S.%f}"[:-3] +
                  f"  {TASK_NAMES[st.label]:6s} conf {st.confidence:.2f}  move {st.p_action:.2f} {bar:10s}"
                  f"  {'COMMIT' if st.commit else '      '}  rel EEG {r[0]:.2f} EMG {r[1]:.2f} ET {r[2]:.2f}"
                  + (f"  {cause}" if cause else "")
                  + (f"  robot {cmd}" + (f" {TASK_NAMES[task]}" if task is not None else "") if cause else "")
                  + f"  lag {latency:.2f}s" + (f"  [trial {trial}]" if trial != "" else "") + miss, flush=True)
        if self.log_dir:
            v4 = hasattr(st, "sensor_flag")
            # stream missing / dropped, plus sensors with no valid sample in this window (dashboard: "no data")
            gone = [m for m in MODS if m in missing or m in str(getattr(st, "absent", "")).split("/")]
            self._ww.writerow([datetime.now().strftime("%H:%M:%S.%f")[:-3], round(s, 4), round(s + 2.0, 4),
                               round(now, 4), round(latency, 4), st.label, TASK_NAMES[st.label],
                               round(st.confidence, 4), round(st.margin, 4), round(st.p_action, 4), st.commit,
                               *[round(float(x), 4) for x in r], trial, "/".join(gone),
                               *[round(float(x), 5) for x in st.posterior],
                               self.model_name,
                               *([round(st.sensor_flag, 4), round(st.intent_flag, 4), round(st.u_sensor, 5),
                                  round(st.conflict, 4)] if v4 else ["", "", "", ""]), cause,
                               round(st.vacuity, 4) if v4 else "",
                               *[x for p in POLICIES for x in (robot[p][0], "" if robot[p][1] is None
                                                               else TASK_NAMES[robot[p][1]])]])


# ------------------------------------------------------------------ live sources


# ------------------------------------------------------------------ replay sources
def replay_export(path, bufs: Buffers):
    """Load a recorded iMotions export as if it had streamed in (times from its Timestamp)."""
    raw = read_export(path)
    ts = pd.to_numeric(raw["Timestamp"], errors="coerce") / 1000.0
    eeg = raw[raw["LSL Timestamp"].notna()] if "LSL Timestamp" in raw else raw.iloc[:0]
    emg = raw[raw["SampleNumber"].notna()] if "SampleNumber" in raw else raw.iloc[:0]
    et = raw[raw["ET_TimeSignal"].notna()] if "ET_TimeSignal" in raw else raw.iloc[:0]
    eeg_rows = [(t, lsl, *vals) for t, lsl, vals in
                zip(ts[eeg.index], eeg["LSL Timestamp"].astype(float), eeg[EEG_COLS].astype(float).to_numpy())]
    emg_rows = [(t, sn, *vals) for t, sn, vals in
                zip(ts[emg.index], emg["SampleNumber"].astype(float), emg[EMG_COLS].astype(float).to_numpy())]
    cols = [c for c in GAZE_COLS + IMU_COLS]
    et_cols = et.reindex(columns=cols).astype(float).to_numpy()
    et_rows = [(t, *vals) for t, vals in zip(ts[et.index], et_cols)]
    bufs.add_export_rows(eeg_rows, emg_rows, et_rows)
    return float(ts.dropna().iloc[0]), float(ts.dropna().iloc[-1])


def replay_capture(folder, bufs: Buffers, clock: Clock, start_s=0.0, seconds=None):
    """Load part of a live_capture.py recording, placing samples by their recorded clocks.

    start_s/seconds select a range relative to the first gaze sample, so one trial in a
    long capture can be replayed without loading the whole file.
    """
    folder = Path(folder)
    cl = pd.read_csv(folder / "clock.csv")
    clock.offset_s = float(cl.offset_ms_mean.median()) / 1000.0
    g = pd.read_csv(folder / "neon_gaze.csv", on_bad_lines="skip")
    clock.unix_minus_perf = float(np.median(g.pc_unix - g.pc_perf))
    imu = pd.read_csv(folder / "neon_imu.csv", on_bad_lines="skip")
    if len(imu):                                     # zero data from a stalled IMU (realtime_streams.imu_ok)
        imu = imu[[imu_ok(q, t) for q, t in zip(imu[["quat_w", "quat_x", "quat_y", "quat_z"]].to_numpy(),
                                                imu.timestamp_unix_seconds)]]
    # IMU on the gaze clock (see realtime_streams.imu_clock_gap; 2026-09-18 captures are 29 h apart)
    imu_shift = imu_clock_gap(g.pc_unix - g.timestamp_unix_seconds, imu.pc_unix - imu.timestamp_unix_seconds) \
        if len(imu) and len(g) else 0.0
    if imu_shift:
        print(f"[replay] IMU clock {imu_shift:+.1f} s off the gaze clock; IMU timestamps re-aligned", flush=True)
    u0 = float(g.pc_unix.iloc[0]) + start_s - 8.0
    u1 = float(g.pc_unix.iloc[0]) + start_s + (seconds if seconds else 1e9) + 3.0
    g = g[(g.pc_unix >= u0) & (g.pc_unix <= u1)]

    class G:                                         # row -> attribute access like the API object
        def __init__(self, r):
            self.__dict__.update(r)
    for r in g.to_dict("records"):
        r["worn"] = bool(r["worn"])
        bufs.add_gaze(clock.to_perf(r["timestamp_unix_seconds"]), neon_gaze_row(G(r)))
    imu = imu[(imu.pc_unix >= u0 - 1) & (imu.pc_unix <= u1 + 1)]
    for r in imu.itertuples(index=False):
        bufs.add_imu(clock.to_perf(r.timestamp_unix_seconds + imu_shift),
                     neon_imu_row((r.gyro_x, r.gyro_y, r.gyro_z), (r.accel_x, r.accel_y, r.accel_z),
                                  (r.quat_x, r.quat_y, r.quat_z, r.quat_w)))
    n = 0
    with (folder / "imotions.txt").open(encoding="utf-8", errors="replace") as f:
        for ln in f:
            try:
                pu = float(ln[:17])
            except ValueError:
                continue
            if pu < u0:
                continue
            if pu > u1:
                break
            p = ln.rstrip("\n").split("\t", 2)
            if len(p) == 3:
                try:
                    parse_imotions_line(p[2], float(p[1]), bufs)
                    n += 1
                except ValueError:
                    pass
    return n


class ReplayFrontier:
    """Exposes buffered data only up to a moving 'now', so replay decodes like live."""

    def __init__(self, bufs: Buffers):
        self.bufs = bufs
        self.full = None
        self.now = None

    def install(self):
        lo, hi = self.bufs.frontier()
        self.full = (lo, hi)
        real = self.bufs.frontier
        def capped(need=None):
            lo, hi = real(need)
            if lo is None:
                return None, None
            return min(self.now, lo), min(self.now, hi)
        self.bufs.frontier = capped


class Health:
    """Data rates and signal checks, printed from the decode loop every few seconds."""

    def __init__(self, bufs: Buffers, decoder: Decoder, every=5.0):
        self.bufs, self.decoder, self.every = bufs, decoder, every
        self.last, self.t_last = collections.Counter(), time.perf_counter()

    def maybe_print(self):
        now = time.perf_counter()
        if now - self.t_last < self.every:
            return
        bufs = self.bufs
        c = dict(bufs.counts)
        rates = {k: (c.get(k, 0) - self.last.get(k, 0)) / (now - self.t_last) for k in ("EEG", "EMG", "ET", "IMU")}
        self.last, self.t_last = collections.Counter(c), now
        emg = np.asarray(bufs.recent["EMG"]) if bufs.recent["EMG"] else np.zeros(1)
        worn = float(np.mean(bufs.recent["worn"])) if bufs.recent["worn"] else 0.0
        warn = []
        gone = [m for m in ("EEG", "EMG", "ET") if m not in bufs.active()]
        if len(gone) == 3:
            warn.append("waiting for data: no sensor is streaming")
        elif gone:
            warn.append(f"no {'/'.join(gone)} data: decoding without it (mask 0)")
        if (rates["EEG"] < 400 and "EEG" not in gone) or (rates["EMG"] < 400 and "EMG" not in gone):
            warn.append("EEG/EMG stream slow")
        if rates["ET"] < 100 and "ET" not in gone:
            warn.append("glasses stream slow")
        elif rates["IMU"] < 50 and "ET" not in gone:  # 2026-11-19: gaze flowing, the glasses' IMU stalled
            warn.append("glasses IMU stopped (head motion missing): unplug the glasses from the phone for 5 s")
        if np.abs(emg).max() >= 1.49:
            warn.append("EMG saturated (electrodes off skin?)")
        if bufs.recent["worn"] and worn < 0.5:
            warn.append("glasses not worn")
        s = self.decoder.stats
        cyc = max(1, s["cycles"])
        print(f"[health] EEG {rates['EEG']:.0f}/s  EMG {rates['EMG']:.0f}/s  ET {rates['ET']:.0f}/s  "
              f"IMU {rates['IMU']:.0f}/s  worn {worn:.0%}  windows {s['windows']}  "
              f"chain {s['chain_ms_sum'] / cyc:.0f} ms/cycle  errors {s['errors']}"
              + (f"  WARNING: {'; '.join(warn)}" if warn else "")
              + (f"  last error: {self.decoder.last_error}" if self.decoder.last_error and s["errors"] else ""),
              flush=True)


# ------------------------------------------------------------------ console
def console(decoder: Decoder, stop: threading.Event):
    while not stop.is_set():
        try:
            cmd = input().strip().lower()
        except EOFError:
            return
        try:
            if cmd.startswith("s"):
                parts = cmd.split()
                cued = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() and 0 <= int(parts[1]) <= 5 else None
                decoder.start_trial(cued)
            elif cmd.startswith("e"):
                decoder.end_trial()
            elif cmd.startswith("q"):
                stop.set()
        except Exception as e:                   # one bad command must not kill the console
            decoder.say(f">>> command '{cmd}' failed: {type(e).__name__}: {e}")


def main():
    ap = argparse.ArgumentParser(description="Live intent decoding from iMotions + Neon.",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--phone", default=None,
                    help="Neon phone IP (Companion app); without it the eye tracker is not read")
    ap.add_argument("--phone-port", type=int, default=8080)
    ap.add_argument("--imotions-port", type=int, default=8088)
    ap.add_argument("--buffer", type=float, default=8.0,
                    help="seconds of data per update (validated: 8 s + 0.5 s wait -> 99.5%% of windows and 100%% of trial decisions identical to offline, 30 trials)")
    ap.add_argument("--delay", type=float, default=0.5, help="seconds to wait after a window ends")
    ap.add_argument("--model", choices=("v4",), default="v4",
                    help="v4 = BioGazeFormer, the paper's model (reliability + cause readout)")
    ap.add_argument("--drop", default="", help="sensors to ignore although they stream, e.g. EEG when the cap "
                                                  "is not worn (comma list of EEG, EMG, ET)")
    ap.add_argument("--folds", default="1,2,3")
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--full", action="store_true", help="every fold model (too slow for 4 Hz on this CPU)")
    ap.add_argument("--quiet-windows", action="store_true", help="print trials and health only")
    ap.add_argument("--replay-export", default=None, help="recorded iMotions export CSV")
    ap.add_argument("--replay-capture", default=None, help="live_capture.py folder")
    ap.add_argument("--seconds", type=float, default=None, help="stop after this long")
    ap.add_argument("--name", default="", help="label added to the session folder, e.g. P01")
    ap.add_argument("--no-record", action="store_true",
                    help="live: do not save the raw streams (saved by default to the session's raw/ folder)")
    ap.add_argument("--replay-from", type=float, default=0.0,
                    help="capture replay: start this many seconds into the capture")
    ap.add_argument("--simulate", default=None,
                    help="rehearsal without sensors: stream a recorded session (its folder or its raw/ folder) "
                         "in real time as if the sensors were live; console, dashboard and logs work as live")
    ap.add_argument("--robot-trials-only", action="store_true",
                    help="robot experiment: the logged robot policies act only inside trials (run_experiment "
                         "--robot sets this)")
    a = ap.parse_args()

    t_load = time.time()
    if not no_power_throttling() and sys.platform == "win32":
        print("[realtime] WARNING could not disable Windows power throttling; decoding may lag")
    chain = ValidatedChain()
    folds = None if a.full else [int(x) for x in a.folds.split(",")]
    seeds = [42] if a.full else [int(x) for x in a.seeds.split(",")]
    system = make_system(a.model, folds, seeds)
    mode = "replay-export" if a.replay_export else "replay-capture" if a.replay_capture else \
        "sim" if a.simulate else "live"
    label = f"_{a.name}" if a.name else ""
    log_dir = SESSIONS / f"{datetime.now():%Y-%m-%d_%H-%M-%S}_{mode}{label}"
    print(f"[realtime] {system}; preprocessing chain loaded; ready in {time.time() - t_load:.1f} s")
    print(f"[realtime] buffer {a.buffer:.1f} s, decode delay {a.delay:.2f} s, windows 2 s every {STRIDE_S:.3f} s")
    print(f"[realtime] logging to {log_dir}", flush=True)

    bufs = Buffers()
    decoder = Decoder(bufs, chain, system, a.buffer, a.delay, log_dir=log_dir,
                      print_windows=not a.quiet_windows, drop=a.drop.split(","),
                      robot_free=not a.robot_trials_only)
    if decoder.drop:
        print(f"[realtime] ignoring {'/'.join(sorted(decoder.drop))} (--drop): decoded as absent", flush=True)
    stop = threading.Event()

    if mode not in ("live", "sim"):
        clock = Clock()
        bufs.replay = True
        if a.replay_export:
            replay_export(a.replay_export, bufs)
        else:
            replay_capture(a.replay_capture, bufs, clock, a.replay_from, a.seconds)
        rf = ReplayFrontier(bufs)
        rf.install()
        lo, hi = rf.full
        # replay starts where every stream has data
        with bufs.lock:
            starts = [bufs._eeg_t(bufs.eeg[0]) if bufs.eeg else None,
                      bufs._emg_t(bufs.emg[0]) if bufs.emg else None,
                      bufs.gaze[0][0] if bufs.gaze else None]
        begin = max(s for s in starts if s is not None)
        end = lo
        if a.seconds:
            end = min(end, begin + a.seconds)
        print(f"[replay] {end - begin:.1f} s of data; decoding as fast as possible", flush=True)
        rf.now = begin
        decoder.start_trial(None)
        wall = time.time()
        while rf.now < end:
            rf.now = min(end, rf.now + STRIDE_S)
            decoder.step(clock_now=rf.now)
        decoder.trial["t1"] = end
        decoder.report_trial()
        s = decoder.stats
        print(f"[replay] {s['windows']} windows in {time.time() - wall:.1f} s wall; "
              f"chain {s['chain_ms_sum'] / max(1, s['cycles']):.0f} ms/cycle; errors {s['errors']}"
              + (f" (last: {decoder.last_error})" if decoder.last_error else ""), flush=True)
        return

    # Streams in their own process (see realtime_streams.py for why), decoding here.
    ctx = mp.get_context("spawn")
    q, stream_stop = ctx.Queue(), ctx.Event()
    raw_dir = None if a.no_record else log_dir / "raw"
    if raw_dir is not None:
        print(f"[realtime] saving raw streams to {raw_dir}", flush=True)
    if a.simulate:
        from realtime_simulate import simulate_worker, source_folder   # noqa: E402
        src = source_folder(a.simulate)
        print(f"[realtime] REHEARSAL: streaming the recording {src} in real time instead of the sensors",
              flush=True)
        streams = ctx.Process(target=simulate_worker, name="streams", daemon=True,
                              args=(q, stream_stop, str(src), str(raw_dir) if raw_dir else None))
    else:
        streams = ctx.Process(target=stream_worker, name="streams", daemon=True,
                              args=(q, stream_stop, a.phone, a.phone_port, a.imotions_port,
                                    str(raw_dir) if raw_dir else None))
    streams.start()
    # Wait for the stream process to finish starting BEFORE the console thread blocks
    # on input(): on Windows the child's start-up closes its inherited stdin, which
    # otherwise hangs until the next command is typed (seen: no data for 45 s).
    t_wait = time.time()
    while True:
        try:
            first = q.get(timeout=1.0)
            if first and first[0][0] == "READY":
                break
        except queue.Empty:
            pass
        if not streams.is_alive() or time.time() - t_wait > 60:
            print("[realtime] stream process did not start; exiting", flush=True)
            stop.set()
            break

    def drain():
        add = {"EEG": bufs.add_eeg, "EMG": bufs.add_emg, "GAZE": bufs.add_gaze, "IMU": bufs.add_imu,
               "READY": lambda *a: None}
        while not stop.is_set():
            try:
                batch = q.get(timeout=0.2)
            except queue.Empty:
                continue
            for kind, *args in batch:
                add[kind](*args)
    threading.Thread(target=drain, name="drain", daemon=True).start()
    threading.Thread(target=console, args=(decoder, stop), name="console", daemon=True).start()

    print("[realtime] type  s  (or  s 1 .. s 5 with the cued task) + Enter to start a trial,"
          "  e  to end it,  q  to quit\n", flush=True)
    messages = queue.Queue()
    decoder.say = messages.put
    health = Health(bufs, decoder)
    t_end = time.time() + a.seconds if a.seconds else None
    try:
        while not stop.is_set() and (t_end is None or time.time() < t_end):
            if decoder.step() == 0:
                time.sleep(0.02)
            health.maybe_print()
            while not messages.empty():
                print(messages.get_nowait(), flush=True)
            if not streams.is_alive():
                print("[realtime] stream process exited; stopping", flush=True)
                break
    except KeyboardInterrupt:
        pass
    stop.set()
    stream_stop.set()
    streams.join(timeout=5)
    if streams.is_alive():
        streams.terminate()
    if decoder.trial and decoder.trial["t1"] is None:
        decoder.trial["t1"] = bufs.frontier()[1] or decoder.trial["t0"]
        decoder.report_trial()
    while not messages.empty():
        print(messages.get_nowait(), flush=True)
    decoder.close()
    print(f"[realtime] stopped. {decoder.stats['windows']} windows decoded; log: {log_dir}", flush=True)


if __name__ == "__main__":
    main()
