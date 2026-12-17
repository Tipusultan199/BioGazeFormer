"""live_session.py -- the final experiment with ONE COMMAND PER TRIAL. This window keeps the sensors and the live
decoder (V4) running for a whole session; every trial is run with  run_trial.py  in a second window.

THE STUDY: 55 trials per participant, in two parts with their own plans (--sensors):
    ..\\.venv\\Scripts\\python.exe live_session.py --name P01 --sensors all --phone <IP> --practice
          all three sensors: 33 trials (30 + 3 rest), plan "P01"; --practice (8 practice trials, counted in the analysis) on the FIRST part
    ..\\.venv\\Scripts\\python.exe live_session.py --name P01 --sensors noEEG --phone <IP>
          EMG + eye tracking, EEG decoded as absent: 22 trials (20 + 2 rest), plan "P01-noEEG"
  The same command resumes a part that was stopped. A plan drawn with --sensors keeps its part: --drop or the
  other --sensors value is refused for it.

Other uses:
    ..\\.venv\\Scripts\\python.exe live_session.py --name P01 --phone <PHONE_IP> --practice   100-trial plan
    ..\\.venv\\Scripts\\python.exe live_session.py --name P01 --phone <PHONE_IP> --drop EEG   cap not worn
    ..\\.venv\\Scripts\\python.exe live_session.py --name Rehearsal --simulate <session> --robot sim   no sensors

  then, once per trial, in a second window:      ..\\.venv\\Scripts\\python.exe run_trial.py
  (run_trial.py --status: what is done and what comes next;  run_trial.py --end: end the session)

The arm: robot_server.py must be running (..\\.venv_robot\\Scripts\\python.exe robot_server.py); --robot sim runs the
protocol without it. The cause-aware policy moves the arm (run_experiment.py, robot experiment).

The participant's plan is drawn once, from the name, in random order inside each block (A clear intent, B changing
intent, C sensor fault, D fault and changing intent; faults split over the sensors in use):
  --sensors all     A 13 (each task 2x + 3 rest), B 11 (5 deliberation + 6 change of mind), C 6, D 3   = 33
  --sensors noEEG   A 12 (each task 2x + 2 rest), B 6 (5 deliberation + 1 change of mind), C 2, D 2    = 22
  no --sensors      100 trials: A 34 (each task 6x + 4 rest), B 30 (20 + 10), C 24, D 12
The count options (--a-per-task ...) override these. The plan is saved in Live\\subjects\\<name>\\plan.csv, and
run_trial.py records every trial in progress.csv there, so a session that was stopped can be started again with the
same name and continues where it stopped (in a new session folder; the analysis, live_analysis.py --name <name>,
pools all sessions of a participant; P01 and P01-noEEG stay separate).

This window shows the sensor health.  Keys:  h = health now,  q = end the session (between trials).
At the end (q, or run_trial.py --end) it runs live_analysis.py --name <name> with the rules of the paper's tables
(output and log in Live\\analysis). Closing the window instead skips this. The paper's tables over all participants
come from paper_tables.py.

Video: with --phone, the Neon phone records the session (scene video + gaze, saved on the phone) from
READY to the end, with a marker for every line of events.csv ("T12 cue Clock"); --no-video turns it off.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import queue
import random
import socket
import subprocess
import sys
import threading
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from run_experiment import (BOLD, CYAN, DIM, GREEN, LIVE, PIPE, RED, SENSORS, YELLOW, DecoderProc, EventLog, Keys,
                            Timing, Voice, banner, color, interpreter, make_plan, phrases_for)

SUBJECTS = LIVE / "subjects"
PORT = 9998                                  # run_trial.py talks to this window here (robot_server.py uses 9999)
PLAN_COLS = ["plan_k", "block", "k", "n", "type", "task", "first", "cands", "fault", "look_s", "delib_s", "switch_s"]
PROG_COLS = ["attempt", "plan_k", "block", "k", "n", "type", "task", "fault", "status", "session", "decoder_trial",
             "decided", "ok", "executed", "robot_s", "started", "ended", "note"]   #the record of what happened. One row is added after every attempt with its result:

# The final study's two parts (user, 2026-11-05: 30 trials with all three sensors + 20 without EEG + 5 rest = 55).
# Each part has its own plan; the no-EEG part is saved under <name>-noEEG, so the analysis keeps the parts apart.
PARTS = {
    "all": {"a_per_task": 2, "a_rest": 3, "b_delib_per_task": 1, "b_change": 6, "c_total": 6, "d_total": 3},
    "noEEG": {"a_per_task": 2, "a_rest": 2, "b_delib_per_task": 1, "b_change": 1, "c_total": 2, "d_total": 2},
}
PART_DROP = {"all": [], "noEEG": ["EEG"]}
NOEEG_SUFFIX = "-noEEG"
COUNTS_100 = {"a_per_task": 6, "a_rest": 4, "b_delib_per_task": 4, "b_change": 10, "c_total": 24, "d_total": 12}


# ------------------------------------------------------------------ the participant's plan and progress
# The participant's folder: Live\subjects\<name>.
def subject_dir(name: str) -> Path:
    return SUBJECTS / name

#It saves the participant's trial plan
def write_plan(path: Path, plan: list) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=PLAN_COLS, extrasaction="ignore")
        w.writeheader()
        for i, r in enumerate(plan, 1):
            w.writerow(dict(r, plan_k=i))

#it reads plan back into a list of trials
def read_plan(path: Path) -> list:
    out = []
    with path.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            for c in ("plan_k", "k", "n"):
                r[c] = int(r[c])
            for c in ("look_s", "delib_s", "switch_s"):
                r[c] = float(r[c]) if r[c] not in ("", None) else ""
            out.append(r)
    return out


#it reads progress back into a list of trials
def read_progress(path: Path) -> list:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# Adds one row to progress after an attempt (rows are only added, never changed).
def add_progress(path: Path, row: dict) -> None:
    new = not path.is_file()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=PROG_COLS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


# Each plan trial's status now: 'done' or 'bad' (from its last row in progress).
def status_of(prog: list) -> dict:
    """plan_k -> the status of its last row: 'done' or 'bad' (absent: not run yet)."""
    out = {}
    for r in prog:
        out[int(r["plan_k"])] = r["status"]
    return out

# Picks the next trial: block by block, first the trials not run yet, then the ones to redo.
def next_trial(plan: list, prog: list):
    """The next trial: block by block, first the trials not run yet (plan order), then the ones that went wrong
    (in the order they went wrong), as run_experiment.py repeats a bad trial at the end of its block."""
    st, when = status_of(prog), {}
    for i, r in enumerate(prog):
        if r["status"] == "bad":
            when[int(r["plan_k"])] = i
    for b in dict.fromkeys(r["block"] for r in plan):
        rows = [r for r in plan if r["block"] == b]
        todo = [r for r in rows if r["plan_k"] not in st]
        todo += sorted((r for r in rows if st.get(r["plan_k"]) == "bad"), key=lambda r: when[r["plan_k"]])
        if todo:
            return todo[0]
    return None

#It turns one trial into a one-line description for the screen.
def describe(r: dict) -> str:
    what = {"clear": "act at once", "rest": "rest", "delib": "deliberation", "change": "change of mind",
            "fault": f"{r['fault']} fault", "both": f"deliberation + {r['fault']} fault",
            "calib": "calibration"}.get(r["type"], r["type"])
    task = r["task"] if r["type"] != "change" else f"{r['first']} -> {r['task']}"
    return f"block {r['block']} {r['k']}/{r['n']}, {what}: {task.upper()}"

#It creates the participant's trial plan.
def draw_plan(seed: int, practice: bool, fault_sensors: list, a, timing: Timing) -> list:
    blocks = (["P"] if practice else []) + ["A", "B", "C", "D"]
    n_s = max(1, len(fault_sensors))
    return make_plan(random.Random(seed), blocks, fault_sensors, max(1, round(a.c_total / n_s)),
                     max(1, round(a.d_total / n_s)), timing, a_per_task=a.a_per_task, a_rest=a.a_rest,
                     b_delib_per_task=a.b_delib_per_task, b_change=a.b_change)


# The sensors in use as text, e.g. "EEG + EMG + ET" or "EMG + ET (EEG not used)".
def sensors_label(drop) -> str:
    """'EEG + EMG + ET' or 'EMG + ET (EEG not used)'."""
    drop = list(drop or [])
    used = " + ".join(s for s in SENSORS if s not in drop)
    return used + (f" ({'/'.join(drop)} not used)" if drop else "")


# The plan's trials per block as text, e.g. "A 13 (10 tasks + 3 rest), B 11, C 6, D 3 = 33".
def plan_counts(plan: list) -> str:
    """'A 13 (10 tasks + 3 rest), B 11, C 6, D 3 = 33 (+ 8 practice)'."""
    scored = [r for r in plan if r["block"] != "P"]
    parts = []
    for b in dict.fromkeys(r["block"] for r in scored):
        rows = [r for r in scored if r["block"] == b]
        rest = sum(r["type"] == "rest" for r in rows)
        parts.append(f"{b} {len(rows)}" + (f" ({len(rows) - rest} tasks + {rest} rest)" if rest else ""))
    n_p = len(plan) - len(scored)
    return ", ".join(parts) + f" = {len(scored)}" + (f" (+ {n_p} practice)" if n_p else "")


# --sensors all/noEEG: sets the part's plan name, dropped sensor and trial counts; refuses mixed-up options.
def resolve_part(a) -> None:
    """--sensors: the part's plan name, dropped sensors and plan counts. A plan drawn with --sensors keeps its part
    when it is resumed, so the no-EEG part can never run with EEG by mistake (or the other way round)."""
    part = a.sensors
    if part == "all" and a.name.endswith(NOEEG_SUFFIX):
        raise SystemExit(color(f"--sensors all needs the participant's own name (without {NOEEG_SUFFIX})", RED))
    if part is None and a.name.endswith(NOEEG_SUFFIX):
        part = "noEEG"
    if part == "noEEG" and not a.name.endswith(NOEEG_SUFFIX):
        a.name += NOEEG_SUFFIX
    sj = subject_dir(a.name) / "subject.json"
    stored = json.loads(sj.read_text(encoding="utf-8")).get("sensors") if sj.is_file() else None
    if stored and part and part != stored:
        raise SystemExit(color(f"{a.name}'s plan is the '{stored}' part: start it with --sensors {stored}", RED))
    part = part or stored
    if part:
        given = [m.strip().upper() for m in a.drop.split(",") if m.strip()]
        if given and given != PART_DROP[part]:
            base = a.name[:-len(NOEEG_SUFFIX)] if a.name.endswith(NOEEG_SUFFIX) else a.name
            raise SystemExit(color(
                f"{a.name} is the part without EEG (it leaves EEG out itself): start it without --drop"
                if PART_DROP[part] else
                f"{a.name} is the part with all three sensors: start it without --drop "
                f"(the part without EEG is: --name {base} --sensors noEEG)", RED))
        a.drop = ",".join(PART_DROP[part])
    for k, v in PARTS.get(part, COUNTS_100).items():
        if getattr(a, k) is None:
            setattr(a, k, v)
    a.sensors = part


# Progress per block as text: trials done, decided correctly, what the arm did, trials to redo.
def summary(plan: list, prog: list) -> str:
    st = status_of(prog)
    lines = []
    for b in dict.fromkeys(r["block"] for r in plan):
        ks = [r["plan_k"] for r in plan if r["block"] == b]
        done = sum(st.get(k) == "done" for k in ks)
        last = {}                                   # the run that counts, of the trials that are done now
        for r in prog:
            if r["block"] == b and r["status"] == "done" and st.get(int(r["plan_k"])) == "done":
                last[int(r["plan_k"])] = r
        oks = [r["ok"] for r in last.values() if r["ok"] in ("True", "False")]
        acted = [r for r in last.values() if r.get("executed")]
        lines.append(f"  block {b}: {done}/{len(ks)} done"
                     + (f", {sum(1 for o in oks if o == 'True')}/{len(oks)} decided correctly" if oks else "")
                     + (f", arm acted {len(acted)}x ({sum(r['executed'] == r['task'] for r in acted)} the cued task)"
                        if acted else "")
                     + (f", {sum(st.get(k) == 'bad' for k in ks)} to redo" if any(st.get(k) == "bad" for k in ks)
                        else ""))
    return "\n".join(lines)


# ------------------------------------------------------------------ the control port run_trial.py talks to
# Sends one message (one JSON line) to run_trial.py.
def send(conn, msg: dict) -> None:
    conn.sendall((json.dumps(msg) + "\n").encode("utf-8"))


# The control port 9998: answers run_trial.py's messages (hello, start, end, health, shutdown, bye).
class Service:
    """JSON lines on 127.0.0.1:PORT, one run_trial.py at a time:
      {"op":"hello"}                      -> the session's settings and the decoder's last trial number
      {"op":"start","cls":k,"ctx":{...}}  -> the decoder starts a trial (cued class k, None in practice) -> {"trial":n}
      {"op":"end"}                        -> the decoder ends it -> {"line": its decision line, "" if none}
      {"op":"health"} / {"op":"bye"} / {"op":"shutdown"} (end the session; refused during a trial)
    If run_trial.py goes away during a trial, the decoder's trial is ended and the trial is marked bad in events.csv."""

    # Opens port 9998 and starts waiting for run_trial.py in the background.
    def __init__(self, dec: DecoderProc, info: dict, events: Path, port: int):
        self.dec, self.info, self.events = dec, info, events
        self.lock = threading.Lock()
        self.busy = False
        self.open_trial = None
        self.ctx = None
        self.last_trial = 0
        self.shutdown = threading.Event()
        self.srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.srv.bind(("127.0.0.1", port))
        self.srv.listen(4)
        self.srv.settimeout(0.5)
        threading.Thread(target=self._accept, name="control", daemon=True).start()

    # Waits for run_trial.py to connect; each connection is handled by _serve.
    def _accept(self):
        while not self.shutdown.is_set():
            try:
                conn, _ = self.srv.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            threading.Thread(target=self._serve, args=(conn,), name="trial-client", daemon=True).start()

    # Reads run_trial.py's messages one by one and answers each; only one run_trial.py at a time.
    def _serve(self, conn):
        with self.lock:
            if self.busy:
                try:
                    send(conn, {"error": "another run_trial.py is running; wait for it to finish"})
                finally:
                    conn.close()
                return
            self.busy = True
        rf = conn.makefile("r", encoding="utf-8")
        try:
            for line in rf:
                try:
                    req = json.loads(line)
                except ValueError:
                    continue
                op = req.get("op")
                if op == "hello":
                    reply = dict(self.info, last_trial=self.last_trial, decoder_alive=self.dec.alive(),
                                 health=self.dec.health)
                elif op == "start":
                    reply = self._start(req)
                elif op == "end":
                    reply = self._end()
                elif op == "health":
                    reply = {"line": self.dec.health}
                elif op == "shutdown":
                    reply = {"ok": self.open_trial is None}
                    if reply["ok"]:
                        self.shutdown.set()
                elif op == "bye":
                    send(conn, {"ok": True})
                    break
                else:
                    reply = {"error": f"unknown op {op!r}"}
                send(conn, reply)
        except OSError:
            pass
        finally:
            if self.open_trial is not None:
                self._abandon()
            for f in (rf.close, conn.close):
                try:
                    f()
                except OSError:
                    pass
            self.busy = False

    # "start": the decoder starts a trial; returns the decoder's trial number.
    def _start(self, req):
        while not self.dec.started.empty():
            self.dec.started.get_nowait()
        while not self.dec.verdicts.empty():          # a late decision of an abandoned trial
            self.dec.verdicts.get_nowait()
        cls = req.get("cls")
        self.dec.quiet = True
        self.dec.send("s" if cls is None else f"s {int(cls)}")
        try:
            n = self.dec.started.get(timeout=5)
        except queue.Empty:
            n = self.last_trial + 1
            print(color(f"   [session] the decoder did not confirm the trial start; assuming trial {n}", YELLOW),
                  flush=True)
        self.last_trial, self.open_trial, self.ctx = n, n, req.get("ctx") or {}
        print(color(f"\n   [session] run_trial.py: {self.ctx.get('what', '')}  (decoder trial {n}) ...", CYAN), flush=True)
        return {"trial": n}

    # "end": the decoder ends the trial; returns its decision line.
    def _end(self):
        while not self.dec.verdicts.empty():
            self.dec.verdicts.get_nowait()
        self.dec.send("e")
        try:
            line = self.dec.verdicts.get(timeout=25)
        except queue.Empty:
            line = ""
        self.open_trial = None
        self.dec.quiet = False
        print(color("   [session] " + (line.replace(">>> ", "") if line else "no decision from the decoder"), DIM),
              flush=True)
        return {"line": line}

    # run_trial.py went away during a trial: ends the decoder's trial and marks it bad in events.csv.
    def _abandon(self):
        n, ctx = self.open_trial, dict(self.ctx or {})
        self.open_trial = None
        self.dec.send("e")                              # close the decoder's trial; its decision is ignored
        self.dec.quiet = False
        ev = EventLog(self.events, append=True)
        ev.log("bad", {**ctx, "trial": n}, detail="run_trial.py ended during the trial")
        ev.close()
        print(color(f"   [session] run_trial.py went away during decoder trial {n}: marked bad, it will be redone",
                    YELLOW), flush=True)

    # Closes port 9998 at the end of the session.
    def close(self):
        self.shutdown.set()
        try:
            self.srv.close()
        except OSError:
            pass


# ------------------------------------------------------------------ main
# Reads the options, loads or draws the plan, checks the arm and port 9998, then starts the decoder.
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="participant label, e.g. P01 (the plan is drawn from it)")
    ap.add_argument("--phone", default=None, help="Neon phone IP (check it in the Companion app)")
    ap.add_argument("--drop", default="", help="sensors not worn, decoded as absent and never faulted, e.g. EEG")
    ap.add_argument("--model", choices=("v4",), default="v4")
    ap.add_argument("--robot", choices=("kinova", "sim", "none"), default="kinova",
                    help="kinova = the Gen3 via robot_server.py (default); sim = no arm; none = no robot at all")
    ap.add_argument("--robot-port", type=int, default=9999, help="the port of robot_server.py")
    ap.add_argument("--sim-robot-s", type=float, default=20.0, help="--robot sim: seconds per execution")
    ap.add_argument("--act-timeout", type=float, default=8.0,
                    help="seconds after the last cue to wait for the arm to act")
    ap.add_argument("--move", type=float, default=5.0, help="seconds of task after the (last) cue (no robot)")
    ap.add_argument("--sensors", choices=tuple(PARTS), default=None,
                    help="the final study's part: 'all' = EEG + EMG + ET, 33 trials (30 + 3 rest); 'noEEG' = EMG + ET "
                         "with EEG decoded as absent, 22 trials (20 + 2 rest), saved as <name>-noEEG")
    ap.add_argument("--practice", action="store_true", help="first session: add 8 practice trials (counted in the analysis)")
    ap.add_argument("--a-per-task", type=int, default=None, help="plan: block A trials per task (default: the "
                                                                 "--sensors part, else 6)")
    ap.add_argument("--a-rest", type=int, default=None, help="plan: block A rest trials (part, else 4)")
    ap.add_argument("--b-delib-per-task", type=int, default=None,
                    help="plan: block B deliberation trials per task (part, else 4)")
    ap.add_argument("--b-change", type=int, default=None, help="plan: block B change-of-mind trials (part, else 10)")
    ap.add_argument("--c-total", type=int, default=None,
                    help="plan: block C trials, split over the sensors in use (part, else 24)")
    ap.add_argument("--d-total", type=int, default=None,
                    help="plan: block D trials, split over the sensors in use (part, else 12)")
    ap.add_argument("--seed", type=int, default=None, help="plan seed (default: from --name)")
    ap.add_argument("--simulate", default=None, help="rehearsal: stream a recorded session instead of the sensors")
    ap.add_argument("--mute", action="store_true", help="no sound (cues are printed)")
    ap.add_argument("--rate", type=int, default=0, help="speech rate, -10..10")
    ap.add_argument("--fast", action="store_true", help="every duration x 0.25 (testing only)")
    ap.add_argument("--auto-enter", type=float, default=None, help="testing: confirm faults after this many s")
    ap.add_argument("--port", type=int, default=PORT, help="the port run_trial.py connects to")
    ap.add_argument("--no-analysis", action="store_true",
                    help="do not run the analysis at the end")
    ap.add_argument("--no-video", action="store_true",
                    help="do not record the eye-tracking video on the Neon phone (it records by default with --phone)")
    a = ap.parse_args()
    resolve_part(a)                              # --sensors: name, --drop and plan counts of the part

    drop = [m.strip().upper() for m in a.drop.split(",") if m.strip()]
    bad = [m for m in drop if m not in SENSORS]
    if bad:
        raise SystemExit(f"unknown sensor(s) {bad}")
    fault_sensors = [s for s in SENSORS if s not in drop]
    seed = a.seed if a.seed is not None else int(hashlib.sha256(a.name.encode()).hexdigest()[:8], 16)
    timing = Timing(move=a.move, scale=0.25 if a.fast else 1.0)

    sdir = subject_dir(a.name)
    sdir.mkdir(parents=True, exist_ok=True)
    plan_path, prog_path = sdir / "plan.csv", sdir / "progress.csv"
    if plan_path.is_file():
        plan = read_plan(plan_path)
        gone = sorted({r["fault"] for r in plan if r["fault"] and r["fault"] in drop})
        if gone:
            print(color(f"[session] WARNING: the plan has {'/'.join(gone)} fault trials, but {'/'.join(gone)} is "
                        "dropped now: run_trial.py will still ask for those faults", RED), flush=True)
        if a.practice and not any(r["block"] == "P" for r in plan):
            print(color("[session] note: the plan was drawn without practice trials; --practice is ignored",
                        YELLOW), flush=True)
        print(f"[session] continuing the plan of {a.name} (sensors {sensors_label(drop)}): {plan_counts(plan)}\n"
              f"          {plan_path}", flush=True)
    else:
        write_plan(plan_path, draw_plan(seed, a.practice, fault_sensors, a, timing))
        plan = read_plan(plan_path)              # with plan_k, and typed as when a session resumes
        (sdir / "subject.json").write_text(json.dumps({
            "name": a.name, "seed": seed, "sensors": a.sensors, "practice": a.practice,
            "fault_sensors": fault_sensors, "drop": drop,
            "a_per_task": a.a_per_task, "a_rest": a.a_rest, "b_delib_per_task": a.b_delib_per_task,
            "b_change": a.b_change, "c_total": a.c_total, "d_total": a.d_total, "trials": len(plan),
            "drawn": datetime.now().isoformat(timespec="seconds")}, indent=2), encoding="utf-8")
        print(color(f"[session] drew the plan of {a.name} (sensors {sensors_label(drop)}): {plan_counts(plan)}",
                    GREEN) + f"\n          {plan_path}", flush=True)
    prog = read_progress(prog_path)

    voice = Voice(mute=a.mute, rate=a.rate)
    print(f"[session] preparing {len(phrases_for(plan))} spoken cues ...", flush=True)
    if not voice.prepare(phrases_for(plan)):
        print(color("[session] WARNING: text-to-speech is not available; read every cue aloud.", RED), flush=True)

    if a.robot == "kinova":                      # the arm first: no point starting the sensors without it
        from robot import make_robot
        r = make_robot("kinova", port=a.robot_port)
        try:
            print("[session] robot: " + r.connect(), flush=True)
        except RuntimeError as e:
            print(color(f"[session] {e}", RED), flush=True)
            return 1
        finally:
            r.close()

    try:                                         # the control port, before the sensors (it may be in use)
        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        probe.bind(("127.0.0.1", a.port))
        probe.close()
    except OSError:
        print(color(f"[session] port {a.port} is in use: is another live_session.py still open?", RED), flush=True)
        return 1

    cmd = [interpreter(), str(PIPE / "realtime_intent.py"), "--name", a.name, "--quiet-windows", "--model", a.model]
    if drop:
        cmd += ["--drop", ",".join(drop)]
    if a.phone:
        cmd += ["--phone", a.phone]
    if a.simulate:
        cmd += ["--simulate", a.simulate]
    if a.robot != "none":
        cmd += ["--robot-trials-only"]           # the logged policies act only inside trials, as the arm does
    print("[session] starting the decoder: " + " ".join(cmd[1:]), flush=True)
    dec = DecoderProc(cmd)
    try:
        return serve(a, dec, plan, prog_path, sdir, voice, seed, timing, drop, fault_sensors)
    finally:
        if dec.alive():                          # whatever happened, never leave the decoder running
            dec.close()


# The session itself: waits for the sensors, starts the video and port 9998 (READY), at q runs the analysis.
def serve(a, dec, plan, prog_path, sdir, voice, seed, timing, drop, fault_sensors) -> int:
    """From the decoder's start to the end of the session."""
    prog = read_progress(prog_path)
    t0 = time.time()
    while dec.session is None or not (dec.seen["imotions"] and dec.seen["neon"]):
        if not dec.alive() or time.time() - t0 > 120:
            missing = [k for k, v in dec.seen.items() if not v]
            print(color(f"[session] the sensors did not connect ({', '.join(missing) or 'decoder'}); nothing "
                        "recorded.", RED), flush=True)
            if dec.alive():
                dec.kill_tree()
            return 1
        time.sleep(0.2)
    session = dec.session
    banner("SENSORS CONNECTED -- filling the 8 s buffer", GREEN)
    time.sleep(10.0)
    print("   " + (dec.health or "[health] (no health line yet)"), flush=True)

    meta = {"name": a.name, "seed": seed, "blocks": list(dict.fromkeys(r["block"] for r in plan)),
            "fault_sensors": fault_sensors, "drop": drop, "model": a.model, "simulate": a.simulate,
            "dry_run": False, "timing": asdict(timing), "started": datetime.now().isoformat(timespec="seconds"),
            "perf_at_start": time.perf_counter(), "unix_at_start": time.time(), "tts": voice.ok and not a.mute,
            "keys": "run_trial.py: Enter fault in place/removed, x repeat trial, s stop the arm",
            "robot": a.robot, "act_timeout": a.act_timeout if a.robot != "none" else None,
            "sim_robot_s": a.sim_robot_s if a.robot == "sim" else None,
            "mode": "one command per trial (live_session.py + run_trial.py)", "subject_dir": str(sdir),
            "plan_trials": len(plan), "sensors": a.sensors}
    (session / "session.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    events = session / "events.csv"
    ev = EventLog(events)
    ev.log("session_start", detail=f"name={a.name};model={a.model};seed={seed};mode=per-trial")
    ev.close()

    rec = None                                   # the eye-tracking video, recorded on the phone (neon_recording.py)
    if a.phone and not a.simulate and not a.no_video:
        from neon_recording import NeonRecorder
        rec = NeonRecorder(a.phone, 8080, events, meta["unix_at_start"], meta["perf_at_start"],
                           log=lambda m: print(color(m, YELLOW), flush=True))
        msg = rec.start()
        print(color("[session] " + msg, GREEN if rec.recording else RED), flush=True)
        meta["neon_recording"] = {"phone": a.phone, "id": rec.rec_id, "started": rec.recording}
        (session / "session.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    info = {"name": a.name, "session": str(session), "subject_dir": str(sdir), "robot": a.robot,
            "robot_port": a.robot_port, "sim_robot_s": a.sim_robot_s, "act_timeout": a.act_timeout,
            "timing": asdict(timing), "mute": a.mute, "rate": a.rate, "auto_enter": a.auto_enter,
            "model": a.model, "drop": drop, "sensors": a.sensors}
    svc = Service(dec, info, events, a.port)

    nxt = next_trial(plan, prog)
    banner(f"SESSION {a.name} READY -- {sum(1 for s in status_of(prog).values() if s == 'done')}/{len(plan)} trials "
           f"done so far\n  sensors: {sensors_label(drop)}\n  folder: {session}", GREEN)
    if prog:
        print(summary(plan, prog), flush=True)
    print(color("\n   Run every trial from a SECOND window (in the experiment folder):\n"
                "      ..\\.venv\\Scripts\\python.exe run_trial.py --loop     every trial in turn: Enter before "
                "each, q stops\n"
                "      ..\\.venv\\Scripts\\python.exe run_trial.py            the next trial only\n"
                "      ..\\.venv\\Scripts\\python.exe run_trial.py --status   progress and the next trial\n"
                "      ..\\.venv\\Scripts\\python.exe run_trial.py --end      end the session (or q here)", CYAN),
          flush=True)
    print(f"   next: {describe(nxt) if nxt else 'nothing: every trial of the plan is done'}", flush=True)
    print(color("   keys here:  h health   q end the session (between trials)", DIM), flush=True)

    keys, status = Keys(), 0
    try:
        while not svc.shutdown.is_set():
            for k in keys.poll():
                k = k.lower()
                if k == "h":
                    print("   " + (dec.health or "(no health line yet)"), flush=True)
                elif k == "q":
                    if svc.open_trial is not None:
                        print(color("   a trial is running: end the session after it", YELLOW), flush=True)
                    else:
                        svc.shutdown.set()
            if not dec.alive():
                print(color("\n[session] the decoder stopped: end of the session", RED), flush=True)
                status = 1
                break
            time.sleep(0.1)
    except KeyboardInterrupt:
        print(color("\n[session] interrupted (Ctrl+C)", YELLOW), flush=True)
        status = 130
    finally:
        svc.close()
        if dec.alive() and svc.open_trial is not None:
            dec.send("e")
            time.sleep(1.0)
        ev = EventLog(events, append=True)
        ev.log("session_end")
        ev.close()
        voice.say("Finished. Thank you.")
        if rec is not None:                      # the last markers, then stop and save the phone's recording
            msg = rec.stop()
            if msg:
                print(color("[session] " + msg, RED if "STOP AND SAVE" in msg else GREEN), flush=True)
        dec.close()

    prog = read_progress(prog_path)
    banner(f"SESSION {a.name} ENDED -- {sum(1 for s in status_of(prog).values() if s == 'done')}/{len(plan)} trials "
           f"of the plan done\n  {session}", GREEN)
    print(summary(plan, prog), flush=True)
    out = LIVE / "analysis" / f"{datetime.now():%Y-%m-%d_%H-%M}_{a.name}"
    args = ["--out", str(out), "--name", a.name] + ANALYSIS_RULES
    if not a.no_analysis and (session / "windows.csv").is_file():
        print(color("[session] the analysis of this participant ...  DO NOT CLOSE THIS WINDOW", YELLOW), flush=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        log = out.parent / f"{out.name}.log"          # the output is kept, next to the analysis, not in the session
        ok = run_logged([interpreter(), str(PIPE / "live_analysis.py")] + args, log)
        banner(f"ANALYSIS WRITTEN ({out}): you can close this window now" if ok else
               f"THE ANALYSIS FAILED: see {log}", GREEN if ok else RED)
    else:
        print(f"   analysis:  ..\\.venv\\Scripts\\python.exe live_analysis.py {' '.join(args)}", flush=True)
    return status


# The rules of the paper's tables (paper_tables.py uses the same).
ANALYSIS_RULES = ["--any-timing", "--trial-windows", "--max-gap", "3", "--experiment-time"]


# Runs a program (the analysis), shows its output here and also saves it to a log file.
def run_logged(cmd: list, log: Path) -> bool:
    """Run cmd from the pipeline folder; show its output here and keep it in log. True when it exits with 0."""
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    with log.open("w", encoding="utf-8") as f:
        p = subprocess.Popen(cmd, cwd=str(PIPE), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             encoding="utf-8", errors="replace", env=env)
        for line in p.stdout:
            try:
                print(line, end="", flush=True)
            except UnicodeEncodeError:                  # a console that cannot show a character must not stop it
                print(line.encode("ascii", "replace").decode("ascii"), end="", flush=True)
            f.write(line)
            f.flush()
        return p.wait() == 0


if __name__ == "__main__":
    sys.exit(main())
