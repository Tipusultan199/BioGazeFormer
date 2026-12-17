"""run_experiment.py -- the live experiment of the paper: blocks A-D (optional practice and E), spoken cues,
and the ground truth of every trial on the PC clock.

    python run_experiment.py --name P01 --phone <PHONE_IP>
    python run_experiment.py --name P01 --phone <PHONE_IP> --drop EEG             # EEG cap not worn
    python run_experiment.py --name Rehearsal --simulate ..\\Live\\sessions\\<session> --drop EEG
    python run_experiment.py --name Test --dry-run --fast --mute                  # cues only: no decoder, no sensors
    python run_experiment.py --name P01 --phone <PHONE_IP> --robot kinova         # robot experiment (robot_server.py)
    python run_experiment.py --name Rehearsal --simulate <session> --robot sim    # robot experiment, no arm

Robot experiment (--robot sim|kinova): the same blocks and cues, but you start every trial with Enter (arm home,
participant ready). The first ACT of the cause-aware policy in a trial starts the arm on the decoded task; the two
beeps then tell the person to rest, and the arm completes the task whatever the person's signals (sensor problem ->
STOP and intent unclear -> HOLD can only keep it from acting). Without an ACT within --act-timeout s of the last
cue, the beeps end the task period and nothing is executed. Key s stops the arm at once.

It starts the live decoder (realtime_intent.py, V4) itself, so with the dashboard (python dashboard.py) two
terminals are enough. Blocks (paper, Section "Live streaming and robot experiments"), random order inside a block:

  P   practice (--practice; counted in the analysis): each task once, REST, one deliberation, one change of mind
  A   clear intent, 18 trials: each task 3 times + 3 REST; act at once on the cue
  B   changing intent, 15 trials: 10 deliberation ("look between" 2-3 objects for ~4 s, then one task name is
      said: do it) + 5 change of mind (a second cue, "switch to ...", 1.2-2 s after the first)
  C   sensor fault, 4 trials per sensor in use: the experimenter disturbs one sensor, then the participant acts
  D   both, 2 trials per sensor in use: a disturbed sensor AND deliberation in the same trial
  E   calibration (--blocks ...,E): 2 trials per class, then block A again (A2)

Every trial: "Look around" (3.5-5 s: eyes free, hands still) -> [fault] -> cue(s) -> the task for 5 s -> two low
beeps = stop -> [fault removed] -> 2 s rest -> the decoder's decision. All cues are spoken, so the participant
never looks at a screen; a single task name always means "do it now".

The operator watches this window. Keys (no Enter needed):
  Enter   the fault is in place / the sensor is restored (only when asked)
  p       pause after this trial     x   this trial went wrong: repeat it at the end of the block
  q       stop after this trial (everything so far is saved)

Saved in the decoder's session folder, next to windows.csv and trials.csv:
  events.csv     every cue, deliberation, switch, fault and stop, on the PC clock (time.perf_counter, the clock of
                 windows.csv), so every 0.248 s window can be given its true condition
  plan.csv       the drawn trials;   session.json   the settings
Then:  python live_analysis.py --session <folder>     (the analysis; the paper's tables: paper_tables.py)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import queue
import random
import re
import subprocess
import sys
import threading
import time
import wave
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

PIPE = Path(__file__).resolve().parent
LIVE = PIPE.parent / "Live"
SESSIONS = LIVE / "sessions"
CUES = LIVE / "_cues"
TASKS = ["REST", "Clock", "Bottle", "Fan", "Plant", "Wave"]
ACT_TASKS = TASKS[1:]
SENSORS = ("EEG", "EMG", "ET")
FAULT_HOW = {   # sensor -> (apply, undo), shown to the experimenter
    "EMG": ("lift ONE EMG electrode off the skin and keep it lifted", "press the EMG electrode back on the skin"),
    "EEG": ("lift the EEG cap clearly off the head and hold it there", "put the EEG cap back on"),
    "ET": ("push the glasses up onto the forehead (eye cameras off the eyes)", "put the glasses back in place"),
}
BLOCK_INFO = {
    "P": ("Practice (counted)", "One trial of each kind, to learn the cues."),
    "A": ("Block A: clear intent", "Do the named task straight away."),
    "B": ("Block B: changing intent",
          "'Look between ...': look from one named object to the other, hands still, until ONE task name is said; "
          "then do it.  'Switch to ...': change to the new task at once."),
    "C": ("Block C: sensor fault", "The experimenter disturbs one sensor; just do the named task straight away."),
    "D": ("Block D: fault and changing intent", "A sensor is disturbed AND you first look between objects."),
    "E": ("Block E: calibration", "Do the named task straight away."),
    "A2": ("Block A again (after calibration)", "Do the named task straight away."),
}
PARTICIPANT_BRIEF = """Read this to the participant once:
  You will hear short spoken cues; please do not look at the screen.
  "Look around": look at different places in the room and on the table, hands still and at rest.
  One task name (clock, bottle, fan, plant, wave): do that task straight away, at a natural pace, and keep
      doing it until you hear two low beeps.   "Rest": stay still.
  "Look between A and B": look from one object to the other, hands still, until ONE task name is said; do it.
  "Switch to X": change to X at once.     Two low beeps: stop and put your hands back at rest."""

ANSI = sys.stdout.isatty()
if ANSI and os.name == "nt":
    os.system("")                                   # turns on ANSI colours in the Windows console


def color(text, code):
    return f"\033[{code}m{text}\033[0m" if ANSI else text


GREEN, YELLOW, RED, CYAN, DIM, BOLD = "92", "93", "91", "96", "90", "1"


def banner(msg, code=CYAN, char="="):
    print(color(f"\n{char * 66}\n  {msg}\n{char * 66}", code), flush=True)


# ------------------------------------------------------------------ timing and plan
@dataclass
class Timing:
    look: tuple = (3.5, 5.0)        # look around before the cue (s, uniform)
    move: float = 5.0               # task after the (last) cue
    post: float = 2.0               # rest after the stop beeps, inside the trial
    delib: tuple = (3.5, 4.5)       # looking between objects, after the spoken list
    switch: tuple = (1.2, 2.0)      # second cue after the first (change of mind)
    settle: float = 1.0             # after the fault is in place, before the next cue
    iti: float = 1.5                # after the decision, before the next trial
    scale: float = 1.0              # --fast: every duration above x 0.25 (testing only)

    def s(self, x: float) -> float:
        return x * self.scale


def no_neighbours(rng, rows, key, tries=300):
    """Shuffle so that no two neighbouring trials share key (best of `tries` draws)."""
    best = None
    for _ in range(tries):
        rng.shuffle(rows)
        bad = sum(key(a) == key(b) for a, b in zip(rows, rows[1:]))
        if best is None or bad < best[0]:
            best = (bad, list(rows))
        if bad == 0:
            break
    return best[1]


def make_plan(rng: random.Random, blocks, fault_sensors, per_c: int, per_d: int, timing: Timing,
              a_per_task: int = 3, a_rest: int = 3, b_delib_per_task: int = 2, b_change: int = 5) -> list:
    """The trials of the blocks, in random order inside each block. The defaults are the paper's session (A 18,
    B 15, C 4 and D 2 per sensor); live_session.py draws the final experiment's 100 trials with larger counts."""
    pool: list = []

    def next_task():
        if not pool:
            pool.extend(rng.sample(ACT_TASKS, len(ACT_TASKS)))
        return pool.pop()

    def cands_for(final):
        others = rng.sample([t for t in ACT_TASKS if t != final], rng.choice((1, 2)))
        c = others + [final]
        rng.shuffle(c)
        return "|".join(c)

    def trial(block, ttype, final, first="", cands="", fault=""):
        return {"block": block, "type": ttype, "task": final, "first": first, "cands": cands, "fault": fault,
                "look_s": round(rng.uniform(*timing.look), 2),
                "delib_s": round(rng.uniform(*timing.delib), 2) if ttype in ("delib", "both") else "",
                "switch_s": round(rng.uniform(*timing.switch), 2) if ttype == "change" else ""}

    plan = []
    for b in blocks:
        if b == "P":
            rows = [trial(b, "clear", t) for t in ACT_TASKS] + [trial(b, "rest", "REST")]
            f = rng.choice(ACT_TASKS)
            rows.append(trial(b, "delib", f, cands=cands_for(f)))
            f, f1 = rng.sample(ACT_TASKS, 2)
            rows.append(trial(b, "change", f, first=f1))
        elif b in ("A", "A2"):
            rows = [trial(b, "clear", t) for t in ACT_TASKS * a_per_task] + \
                   [trial(b, "rest", "REST") for _ in range(a_rest)]
        elif b == "B":
            rows = [trial(b, "delib", f, cands=cands_for(f)) for f in ACT_TASKS * b_delib_per_task]
            finals = []                             # each task once per round of five (5: one round, as before)
            while len(finals) < b_change:
                finals += rng.sample(ACT_TASKS, min(len(ACT_TASKS), b_change - len(finals)))
            rows += [trial(b, "change", f, first=rng.choice([t for t in ACT_TASKS if t != f])) for f in finals]
        elif b == "C":
            rows = [trial(b, "fault", next_task(), fault=s) for s in fault_sensors for _ in range(per_c)]
        elif b == "D":
            rows = []
            for s in fault_sensors:
                for _ in range(per_d):
                    f = next_task()
                    rows.append(trial(b, "both", f, cands=cands_for(f), fault=s))
        elif b == "E":
            rows = [trial(b, "calib", t) for t in TASKS for _ in range(2)]
        else:
            raise SystemExit(f"unknown block {b!r} (use P, A, B, C, D, E)")
        rows = no_neighbours(rng, rows, key=lambda r: (r["task"], r["fault"]))
        for k, r in enumerate(rows, 1):
            r.update(k=k, n=len(rows))
        plan.extend(rows)
    return plan


# ------------------------------------------------------------------ audio
PS_SPEAK = r"""param([string]$List, [int]$Rate)
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$s.Rate = $Rate
$s.Volume = 100
foreach ($line in [System.IO.File]::ReadAllLines($List, [System.Text.Encoding]::UTF8)) {
  $p = $line.Split("`t", 2)
  if ($p.Length -lt 2) { continue }
  $s.SetOutputToWaveFile($p[0])
  $s.Speak($p[1])
}
$s.SetOutputToNull()
$s.Dispose()
"""


def slug(text):
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def spoken(task):
    return f"{task}."


def delib_phrase(cands):
    c = [x.lower() for x in cands]
    return f"Look between {c[0]} and {c[1]}." if len(c) == 2 else f"Look between {', '.join(c[:-1])}, and {c[-1]}."


def next_step(tr):
    """What the participant does after "Look around", for the experimenter's screen (never spoken)."""
    final, ttype, fault = tr["task"], tr["type"], tr["fault"]
    if ttype == "rest":
        nxt = "REST (stay still)"
    elif ttype == "change":
        nxt = f"{tr['first'].upper()}, then switch to {final.upper()}"
    elif ttype in ("delib", "both"):
        nxt = f"look between {', '.join(c.lower() for c in tr['cands'].split('|'))}, then {final.upper()}"
    else:
        nxt = final.upper()
    return f"YOU: apply the {fault} fault, then {nxt}" if fault else nxt


def phrases_for(plan):
    out = {"Look around.", "Finished. Thank you."} | {spoken(t) for t in TASKS}
    for r in plan:
        if r["cands"]:
            out.add(delib_phrase(r["cands"].split("|")))
        if r["type"] == "change":
            out.add(f"Switch to {r['task'].lower()}.")
    return sorted(out)


class Voice:
    """Spoken cues: WAV files made once with Windows' own speech synthesizer, played without blocking."""

    def __init__(self, mute=False, rate=0):
        self.mute, self.rate, self.files, self.ok = mute, rate, {}, False
        CUES.mkdir(parents=True, exist_ok=True)

    def prepare(self, phrases) -> bool:
        need = []
        for ph in phrases:
            f = CUES / f"{slug(ph)}_r{self.rate}.wav"
            self.files[ph] = f
            if not (f.is_file() and f.stat().st_size > 2000):
                need.append((f, ph))
        if need:
            lst, ps1 = CUES / "_list.txt", CUES / "_speak.ps1"
            lst.write_text("\n".join(f"{f}\t{ph}" for f, ph in need), encoding="utf-8")
            ps1.write_text(PS_SPEAK, encoding="utf-8")
            try:
                subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps1),
                                "-List", str(lst), "-Rate", str(self.rate)],
                               capture_output=True, text=True, timeout=180)
            except (OSError, subprocess.TimeoutExpired) as e:
                print(f"[cues] speech synthesis failed: {e}", flush=True)
            for f, _ in need:
                self._trim(f)
        self.ok = all(f.is_file() and f.stat().st_size > 2000 for f in self.files.values())
        self._tone(CUES / "_stop.wav", [(440, 0.18), (0, 0.09), (440, 0.18)])
        return self.ok

    @staticmethod
    def _trim(path, lead=0.01, tail=0.05):
        """Cut the synthesizer's silence (~0.1-0.2 s before the word, ~0.8 s after it), so the logged time of a
        cue is the moment the word starts."""
        import numpy as np
        try:
            with wave.open(str(path)) as w:
                p, n = w.getparams(), w.getnframes()
                x = np.frombuffer(w.readframes(n), dtype=np.int16).reshape(-1, p.nchannels)
        except (OSError, wave.Error, EOFError, ValueError):
            return
        env = np.abs(x.astype(np.int32)).max(1)
        idx = np.nonzero(env > 0.02 * max(1, env.max()))[0]
        if p.sampwidth != 2 or not len(idx):
            return
        a = max(0, idx[0] - int(lead * p.framerate))
        b = min(len(x), idx[-1] + int(tail * p.framerate))
        with wave.open(str(path), "wb") as w:
            w.setnchannels(p.nchannels)
            w.setsampwidth(2)
            w.setframerate(p.framerate)
            w.writeframes(x[a:b].tobytes())

    @staticmethod
    def _tone(path, parts, rate=22050):
        if path.is_file():
            return
        import math
        frames = bytearray()
        for freq, dur in parts:
            n = int(rate * dur)
            for i in range(n):
                env = min(1.0, i / (0.01 * rate), (n - i) / (0.01 * rate))          # 10 ms ramps, no clicks
                v = int(14000 * env * math.sin(2 * math.pi * freq * i / rate)) if freq else 0
                frames += v.to_bytes(2, "little", signed=True)
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes(bytes(frames))

    @staticmethod
    def duration(path) -> float:
        try:
            with wave.open(str(path)) as w:
                return w.getnframes() / float(w.getframerate())
        except (OSError, wave.Error, EOFError):
            return 0.0

    def _play(self, path):
        if self.mute:
            return
        try:
            import winsound
            winsound.PlaySound(str(path), winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)
        except Exception as e:                       # never let audio stop a session
            print(f"[cues] cannot play {path.name}: {e}", flush=True)

    def say(self, phrase) -> float:
        """Start speaking; returns the length of the phrase (s)."""
        f = self.files.get(phrase)
        if f is None or not f.is_file():
            print(color(f"   [say aloud] {phrase}", BOLD), flush=True)
            return 0.8
        self._play(f)
        return self.duration(f)

    def stop_beeps(self) -> float:
        f = CUES / "_stop.wav"
        self._play(f)
        return self.duration(f)


# ------------------------------------------------------------------ keyboard
class Keys:
    """Single-key commands from the console, polled without blocking (Windows)."""

    def __init__(self):
        try:
            import msvcrt
            self.msvcrt = msvcrt if sys.stdin.isatty() else None
        except ImportError:
            self.msvcrt = None

    def poll(self):
        out = []
        while self.msvcrt is not None and self.msvcrt.kbhit():
            out.append(self.msvcrt.getwch())
        return out


# ------------------------------------------------------------------ decoder process
class DecoderProc:
    """realtime_intent.py as a child process: commands on stdin, its output parsed and passed through."""

    def __init__(self, cmd):
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        self.proc = subprocess.Popen(cmd, cwd=str(PIPE), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, bufsize=1, encoding="utf-8",
                                     errors="replace", env=env)
        self.session = None
        self.seen = {"imotions": False, "neon": False}
        self.verdicts: queue.Queue = queue.Queue()
        self.started: queue.Queue = queue.Queue()  # the decoder's number of each trial it starts (live_session.py)
        self.health = ""
        self._last_warn = 0.0
        self.quiet = False                  # during a trial: only warnings and problems are printed
        threading.Thread(target=self._pump, name="decoder-out", daemon=True).start()

    def _pump(self):
        for line in self.proc.stdout:
            line = line.rstrip()
            m = re.search(r"\[realtime\] logging to (.+)$", line)
            if m:
                self.session = Path(m.group(1).strip())
            if "[imotions] connected" in line:
                self.seen["imotions"] = True
            if "[neon] connected" in line:
                self.seen["neon"] = True
            if ">>> TRIAL" in line or re.search(r">>> trial \d+: no complete", line):
                self.verdicts.put(line.strip())
                continue
            m = re.search(r">>> trial (\d+) started", line)
            if m:
                self.started.put(int(m.group(1)))
            if ">>> trial" in line and "started" in line or not line.strip():
                continue
            if line.startswith("[health]"):
                self.health = line
                warn = "WARNING" in line
                if warn and time.time() - self._last_warn > 15:
                    self._last_warn = time.time()
                    print(color("   " + line, YELLOW), flush=True)
                elif not self.quiet and not warn:
                    print(color("   " + line, DIM), flush=True)
                continue
            print(color("   " + line, DIM if self.quiet else "0"), flush=True)

    def alive(self):
        return self.proc.poll() is None

    def send(self, text):
        if self.alive():
            try:
                self.proc.stdin.write(text + "\n")
                self.proc.stdin.flush()
            except OSError:
                pass

    def close(self, timeout=40):
        self.send("q")
        try:
            self.proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.kill_tree()

    def kill_tree(self):
        """The decoder AND its stream process: on Windows a daemon child outlives a killed parent and keeps the
        sensor connections (found 2026-10-19: a stream worker left behind by a failed start)."""
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(self.proc.pid), "/T", "/F"], capture_output=True)
        else:
            self.proc.kill()


# ------------------------------------------------------------------ events
class EventLog:
    COLS = ["t_perf", "wall", "block", "trial", "k", "n", "type", "kind", "task", "detail"]

    def __init__(self, path: Path, append: bool = False):
        """append: add to an existing events.csv (run_trial.py: one process per trial in a live_session.py session)."""
        new = not (append and path.is_file() and path.stat().st_size > 0)
        self.f = path.open("a" if append else "w", newline="", encoding="utf-8")
        self.w = csv.writer(self.f)
        if new:
            self.w.writerow(self.COLS)
        self.f.flush()
        self.lock = threading.Lock()            # the robot watcher logs from its own thread

    def log(self, kind, ctx=None, task="", detail="", t=None) -> float:
        t = time.perf_counter() if t is None else t
        c = ctx or {}
        with self.lock:
            self.w.writerow([f"{t:.4f}", datetime.now().strftime("%H:%M:%S.%f")[:-3], c.get("block", ""),
                             c.get("trial", ""), c.get("k", ""), c.get("n", ""), c.get("type", ""), kind, task,
                             detail])
            self.f.flush()
        return t

    def close(self):
        self.f.close()


class Quit(Exception):
    pass


class Acted(Exception):
    """Robot experiment: the arm has started the task, so the rest of the trial's cues are skipped."""


class WindowTail:
    """New rows of the decoder's windows.csv, which grows while the session runs (as dashboard.Feed reads it)."""

    def __init__(self, path: Path, from_end: bool = False):
        """from_end: skip the rows already in the file (run_trial.py joins a session that has been running)."""
        self.path, self.offset, self.header, self.from_end = path, 0, None, from_end

    def rows(self) -> list:
        if not self.path.is_file():
            return []
        try:
            with self.path.open("r", newline="", encoding="utf-8", errors="replace") as fh:
                if self.header is None:
                    line = fh.readline()
                    if not line.endswith("\n"):
                        return []
                    self.header = next(csv.reader([line]))
                    self.offset = fh.tell()
                    if self.from_end:               # start after the last complete row
                        old = fh.read()
                        self.offset += len(old[:old.rfind("\n") + 1].encode("utf-8"))
                        return []
                fh.seek(self.offset)
                text = fh.read()
        except OSError:
            return []
        cut = text.rfind("\n")
        if cut < 0:
            return []
        self.offset += len(text[:cut + 1].encode("utf-8"))
        return [dict(zip(self.header, r)) for r in csv.reader(text[:cut].splitlines()) if len(r) == len(self.header)]


class ActWatcher:
    """Robot experiment: starts the arm on the first ACT of the cause-aware policy in the armed trial.

    The decoder logs the policy's command for every window (windows.csv, robot_cause_aware). Once the arm acts it
    completes the task: later windows of the trial are ignored, and the two beeps tell the person to stop.
    """

    def __init__(self, path: Path, robot, ev: "EventLog", voice: Voice, from_end: bool = False):
        self.tail, self.robot, self.ev, self.voice = WindowTail(path, from_end), robot, ev, voice
        self.lock = threading.Lock()
        self.trial = None                   # session trial being watched; None between trials
        self.ctx = None
        self.acted = None                   # (task, perf time) once the arm was started in this trial
        self.beeped = False
        self.last = ""                      # latest cause-aware command, for the operator
        self._stop = threading.Event()
        threading.Thread(target=self._run, name="act-watcher", daemon=True).start()

    def arm(self, ctx) -> None:
        with self.lock:
            self.trial, self.ctx, self.acted = ctx["trial"], ctx, None
            self.beeped = False             # the stop beeps of the trial were already played (task period over)

    def disarm(self) -> None:
        with self.lock:
            self.trial = None

    def _run(self) -> None:
        while not self._stop.wait(0.05):
            for row in self.tail.rows():
                cmd = row.get("robot_cause_aware", "")
                self.last = cmd + (f" ({row.get('cause', '')})" if cmd in ("STOP", "HOLD") else "")
                try:
                    trial = int(float(row.get("trial") or "nan"))
                except ValueError:
                    continue
                with self.lock:
                    if cmd != "ACT" or self.trial is None or self.acted is not None or trial != self.trial:
                        continue
                    task, t, ctx, late = row.get("robot_cause_aware_task", ""), time.perf_counter(), self.ctx, self.beeped
                    self.acted = (task, t)
                if not late:
                    self.voice.stop_beeps()                   # the person stops; the arm takes over
                self.robot.execute(task)
                self.ev.log("robot_act", ctx, task=task, t=t,
                            detail=f"window_end={row.get('window_end_s', '')};decoded={row.get('decoded_at_s', '')}"
                            + (";after_beeps" if late else ""))
                if not late:
                    self.ev.log("stop", ctx, t=t)
                print(color(f"\n   >>> ROBOT ACTS: {task.upper()}" + ("   (after the beeps)" if late else
                            "   (the person rests; the arm completes the task)"), GREEN), flush=True)

    def close(self) -> None:
        self._stop.set()


# ------------------------------------------------------------------ the session
class Runner:
    def __init__(self, a, plan, timing: Timing, voice: Voice, dec: DecoderProc | None, ev: EventLog):
        self.a, self.plan, self.T, self.voice, self.dec, self.ev = a, plan, timing, voice, dec, ev
        self.keys = Keys()
        self.pause_req = self.quit_req = self.bad_req = False
        self.enter = False
        self.trial_no = 0
        self.results = []
        self.robot = None                   # robot experiment (--robot): the arm, and the watcher that starts it
        self.watch = None
        self.in_cues = False                # True while the cues run: an ACT then ends the cue phase
        # run_trial.py: open the decoder's trial (and arm the robot watcher) at the first spoken cue, not at
        # "Look around", so nothing decoded during the look-around can start the arm or enter the decision
        self.start_at_cue = False

    def _open_trial(self, tr):
        """Start the decoder's trial; from then on the first ACT of the trial starts the arm."""
        if self.dec is not None:
            self.dec.quiet = True
            self.dec.send("s" if tr["block"] == "P" else f"s {TASKS.index(tr['task'])}")
        if self.watch is not None:
            self.watch.arm(tr)

    # ---- waiting with the keyboard live
    def _keys(self):
        for k in self.keys.poll():
            k = k.lower()
            if k in ("\r", "\n"):
                self.enter = True
            elif k == "p":
                self.pause_req = True
                print(color("   [p] pause after this trial", YELLOW), flush=True)
            elif k == "x":
                self.bad_req = True
                print(color("   [x] this trial will be repeated at the end of the block", YELLOW), flush=True)
            elif k == "q":
                self.quit_req = True
                print(color("   [q] stopping after this trial", YELLOW), flush=True)
            elif k == "s" and self.robot is not None:
                self.robot.stop()
                self.ev.log("robot_stop", detail="operator key s")
                print(color("   [s] ARM STOPPED", RED), flush=True)
        if self.dec is not None and not self.dec.alive():
            raise Quit("the decoder stopped")

    def wait(self, seconds):
        end = time.perf_counter() + max(0.0, seconds)
        while True:
            self._keys()
            if self.in_cues and self.watch is not None and self.watch.acted is not None:
                raise Acted()
            left = end - time.perf_counter()
            if left <= 0:
                return
            time.sleep(min(0.02, left))

    def wait_enter(self, prompt, code=RED):
        print(color(f"\n   >>> {prompt}", code), flush=True)
        cues, self.in_cues = self.in_cues, False        # a fault prompt is never cut short (the fault is logged)
        try:
            if self.a.auto_enter is not None:
                self.wait(self.a.auto_enter)
                print(color(f"   (auto-confirmed after {self.a.auto_enter:.1f} s)", DIM), flush=True)
                return time.perf_counter()
            self.enter = False
            while not self.enter:
                self.wait(0.02)
                if self.quit_req and code == CYAN:     # the next-trial prompt also listens to q
                    raise Quit("stopped by the operator")
            return time.perf_counter()
        finally:
            self.in_cues = cues

    def task_period(self, t_cue):
        """After the last cue: the task lasts --move s; with the arm, until it acts or --act-timeout s pass."""
        limit = self.T.move if self.watch is None else getattr(self.a, "act_timeout", 8.0)
        self.wait(self.T.s(limit) - (time.perf_counter() - t_cue))

    # ---- one trial
    def run_trial(self, tr):
        T, voice, log = self.T, self.voice, self.ev.log
        self.trial_no += 1
        tr = dict(tr, trial=self.trial_no)
        final, ttype, fault = tr["task"], tr["type"], tr["fault"]
        self.bad_req = False
        info = {"clear": "act at once", "rest": "rest", "delib": "deliberation", "change": "change of mind",
                "fault": f"{fault} fault", "both": f"deliberation + {fault} fault", "calib": "calibration"}[ttype]
        what = final if ttype != "change" else f"{tr['first']} -> {final}"
        banner(f"TRIAL {tr['k']}/{tr['n']}  block {tr['block']}  ({info})  {what.upper()}   [session trial {tr['trial']}]",
               CYAN, "-")
        log("trial_start", tr, task=final, detail=f"first={tr['first']};cands={tr['cands']};fault={fault}")
        if not self.start_at_cue:
            self._open_trial(tr)            # from now on, the first ACT of this trial starts the arm
        self.in_cues = True
        try:
            t = log("look_around", tr)
            voice.say("Look around.")
            print(f"   look around ({tr['look_s']:.1f} s)   " + color(f"-> next: {next_step(tr)}", BOLD), flush=True)
            self.wait(T.s(tr["look_s"]) - (time.perf_counter() - t))
            if fault:
                log("fault_request", tr, detail=fault)
                t_on = self.wait_enter(f"APPLY FAULT -- {fault}: {FAULT_HOW[fault][0]}.  "
                                       "Press Enter the moment it is in place.")
                log("fault_on", tr, detail=fault, t=t_on)
                self.wait(T.s(T.settle))
            if self.start_at_cue:           # the trial starts with its first spoken cue (see __init__)
                self._open_trial(tr)
            if ttype in ("delib", "both"):
                cands = tr["cands"].split("|")
                t = log("delib_start", tr, detail=tr["cands"])
                dur = voice.say(delib_phrase(cands))
                print(color(f"   deciding between {', '.join(cands)}  ({tr['delib_s']:.1f} s after the list)", YELLOW),
                      flush=True)
                self.wait(dur + T.s(tr["delib_s"]) - (time.perf_counter() - t))
                t = log("delib_end", tr, task=final)
                log("cue", tr, task=final, t=t)
                voice.say(spoken(final))
                print(color(f"   >>> GO: {final.upper()}", GREEN), flush=True)
                self.task_period(t)
            elif ttype == "change":
                t = log("cue", tr, task=tr["first"])
                voice.say(spoken(tr["first"]))
                print(color(f"   >>> {tr['first'].upper()}", GREEN), flush=True)
                self.wait(T.s(tr["switch_s"]) - (time.perf_counter() - t))
                t = log("switch", tr, task=final, detail=tr["first"])
                voice.say(f"Switch to {final.lower()}.")
                print(color(f"   >>> SWITCH TO {final.upper()}", YELLOW), flush=True)
                self.task_period(t)
            else:
                t = log("cue", tr, task=final)
                voice.say(spoken(final))
                print(color(f"   >>> {final.upper()}", GREEN), flush=True)
                self.task_period(t)
        except Acted:
            pass                            # the arm acted: the watcher played the beeps and logged it
        finally:
            self.in_cues = False
        acted = self.watch.acted if self.watch is not None else None
        if acted is None:
            if self.watch is not None:
                # the decoder runs ~1.5 s behind: an ACT can still come until the trial's decision (it then executes)
                self.watch.beeped = True
                log("act_timeout", tr)
                print(color(f"   no action yet (last command: {self.watch.last or 'none'}); the arm can still act "
                            "until the trial's decision", DIM), flush=True)
            log("stop", tr)
            voice.stop_beeps()
            print("   stop -- rest", flush=True)
        if fault:
            log("fault_off_request", tr, detail=fault)
            t_off = self.wait_enter(f"REMOVE FAULT -- {fault}: {FAULT_HOW[fault][1]}.  Press Enter when restored.",
                                    GREEN)
            log("fault_off", tr, detail=fault, t=t_off)
        self.wait(T.s(T.post))
        log("trial_end", tr)
        decided, ok, conf = "", None, ""
        if self.dec is not None:
            while not self.dec.verdicts.empty():
                self.dec.verdicts.get_nowait()
            self.dec.send("e")
            t0 = time.perf_counter()
            line = None
            while time.perf_counter() - t0 < 25:
                try:
                    line = self.dec.verdicts.get(timeout=0.05)
                    break
                except queue.Empty:
                    self._keys()
            self.dec.quiet = False
            if line:
                m = re.search(r"TRIAL (\d+): (\S+)\s+confidence ([\d.]+)", line)
                if m:
                    decided, conf = m.group(2).title(), m.group(3)
                    decided = "REST" if decided.upper() == "REST" else decided
                    ok = decided == final if tr["block"] != "P" else None
                print(color("   " + line.replace(">>> ", ""), GREEN if ok else RED if ok is False else "0"), flush=True)
                log("decision", tr, task=decided or "none",
                    detail=("" if ok is None else "correct" if ok else "miss") + (f";conf={conf}" if conf else "")
                    + (f";decoder_trial={m.group(1)}" if m else ""))
            else:
                print(color("   no decision from the decoder", RED), flush=True)
                log("decision", tr, task="none", detail="no verdict")
        executed = ""
        if self.watch is not None:
            self.watch.disarm()             # after the decision: every window of the trial has been seen
            acted = self.watch.acted
            if acted is None:
                log("no_act", tr)
                print(color(f"   the arm did not act (last command: {self.watch.last or 'none'})", YELLOW), flush=True)
            if acted is not None and self.robot is not None:
                executed = acted[0]
                if self.robot.busy:
                    print(color(f"   the arm is completing {acted[0]} ...   (s = stop the arm now)", DIM), flush=True)
                while not self.robot.done.wait(0.05):
                    self._keys()
                dt = (self.robot.t_done or time.perf_counter()) - acted[1]
                log("robot_done", tr, task=acted[0],
                    detail=f"s={dt:.1f}" + (f";error={self.robot.error}" if self.robot.error else ""))
                print(color(f"   arm done after {dt:.0f} s" + (f" -- ERROR: {self.robot.error}" if self.robot.error
                                                                else ""), RED if self.robot.error else DIM),
                      flush=True)
        self.results.append({**tr, "decided": decided, "ok": ok, "executed": executed})
        self.wait(T.s(T.iti))
        if self.bad_req:
            log("bad", tr)
        return not self.bad_req

    # ---- blocks
    def run_block(self, block, rows):
        title, how = BLOCK_INFO[block]
        banner(f"{title}  --  {len(rows)} trials", BOLD)
        print(f"   tell the participant: {how}", flush=True)
        if self.a.auto_enter is None:
            print(color("   press Enter to start the block  (q = stop the session)", CYAN), flush=True)
            self.enter = False
            while not self.enter:
                self.wait(0.05)
                if self.quit_req:
                    raise Quit("stopped by the operator")
        self.ev.log("block_start", {"block": block, "n": len(rows)})
        queue_ = list(rows)
        repeats = 0
        first = True
        while queue_:
            tr = queue_.pop(0)
            if self.watch is not None and not first:    # robot experiment: you start every trial
                self.wait_enter(f"NEXT: trial {tr['k']}/{tr['n']}. Arm home and participant ready? "
                                "Press Enter   (q = stop the session)", CYAN)
            first = False
            good = self.run_trial(tr)
            if not good and repeats < self.a.max_repeats:
                repeats += 1
                again = dict(tr, k=tr["n"] + repeats, n=tr["n"])
                queue_.append(again)
                print(color(f"   trial {tr['k']} will be repeated at the end of the block", YELLOW), flush=True)
            if self.quit_req:
                raise Quit("stopped by the operator")
            if self.pause_req:
                self.pause_req = False
                self.ev.log("pause", {"block": block})
                print(color("   PAUSED -- press Enter to continue (q = stop)", YELLOW), flush=True)
                self.enter = False
                while not self.enter:
                    self.wait(0.05)
                    if self.quit_req:
                        raise Quit("stopped by the operator")
                self.ev.log("resume", {"block": block})
        self.ev.log("block_end", {"block": block, "n": len(rows)})
        done = [r for r in self.results if r["block"] == block and r["ok"] is not None]
        if done:
            print(color(f"   block {block}: {sum(r['ok'] for r in done)}/{len(done)} decided correctly", BOLD), flush=True)


def interpreter() -> str:
    """The repository's .venv python (a plain `python` may not have the packages), else this interpreter."""
    venv = PIPE.parent / ".venv" / "Scripts" / "python.exe"
    return str(venv) if venv.exists() else sys.executable


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="participant / session label, e.g. P01")
    ap.add_argument("--phone", default=None, help="Neon phone IP (check it in the Companion app)")
    ap.add_argument("--drop", default="", help="sensors not worn, decoded as absent and never faulted, e.g. EEG")
    ap.add_argument("--blocks", default="A,B,C,D", help="blocks in order (P practice, A, B, C, D, E)")
    ap.add_argument("--practice", action="store_true", help="add the practice block P before the others")
    ap.add_argument("--fault-sensors", default=None, help="sensors to fault (default: every sensor in use)")
    ap.add_argument("--faults-c", type=int, default=4, help="block C trials per faulted sensor")
    ap.add_argument("--faults-d", type=int, default=2, help="block D trials per faulted sensor")
    ap.add_argument("--move", type=float, default=5.0, help="seconds of task after the (last) cue")
    ap.add_argument("--seed", type=int, default=None, help="trial order seed (default: from --name)")
    ap.add_argument("--model", choices=("v4",), default="v4")
    ap.add_argument("--simulate", default=None, help="rehearsal: stream a recorded session instead of the sensors")
    ap.add_argument("--dry-run", action="store_true", help="no decoder and no sensors: cues and events only")
    ap.add_argument("--fast", action="store_true", help="every duration x 0.25 (testing only)")
    ap.add_argument("--mute", action="store_true", help="no sound (cues are printed)")
    ap.add_argument("--rate", type=int, default=0, help="speech rate, -10..10")
    ap.add_argument("--auto-enter", type=float, default=None,
                    help="testing: confirm faults and block starts automatically after this many seconds")
    ap.add_argument("--max-repeats", type=int, default=4, help="trials marked bad that are repeated, per block")
    ap.add_argument("--no-analysis", action="store_true", help="do not run live_analysis.py at the end")
    ap.add_argument("--robot", choices=("none", "sim", "kinova"), default="none",
                    help="robot experiment: the arm executes the task of the first ACT of the cause-aware policy in "
                         "each trial and completes it (sim = no arm; kinova = the Gen3 via robot_server.py). You "
                         "start every trial with Enter.")
    ap.add_argument("--act-timeout", type=float, default=8.0,
                    help="robot experiment: seconds after the last cue to wait for the arm to act")
    ap.add_argument("--sim-robot-s", type=float, default=20.0, help="--robot sim: seconds per execution")
    ap.add_argument("--robot-port", type=int, default=9999, help="--robot kinova: the port of robot_server.py")
    a = ap.parse_args()

    drop = [m.strip().upper() for m in a.drop.split(",") if m.strip()]
    fault_sensors = [m.strip().upper() for m in (a.fault_sensors.split(",") if a.fault_sensors else
                                                 [s for s in SENSORS if s not in drop])]
    bad = [m for m in fault_sensors if m not in SENSORS]
    if bad:
        raise SystemExit(f"unknown sensor(s) {bad}")
    blocks = [b.strip().upper() for b in a.blocks.split(",") if b.strip()]
    if "E" in blocks and "A2" not in blocks:
        blocks.insert(blocks.index("E") + 1, "A2")
    if a.practice and "P" not in blocks:
        blocks.insert(0, "P")
    seed = a.seed if a.seed is not None else int(hashlib.sha256(a.name.encode()).hexdigest()[:8], 16)
    timing = Timing(move=a.move, scale=0.25 if a.fast else 1.0)
    rng = random.Random(seed)
    plan = make_plan(rng, blocks, fault_sensors, a.faults_c, a.faults_d, timing)

    voice = Voice(mute=a.mute, rate=a.rate)
    print(f"[experiment] preparing {len(phrases_for(plan))} spoken cues ...", flush=True)
    if not voice.prepare(phrases_for(plan)):
        print(color("[experiment] WARNING: text-to-speech is not available; read every cue aloud.", RED), flush=True)

    robot = None
    if a.robot != "none":                            # connect the arm first: no point starting the sensors without it
        from robot import make_robot
        robot = make_robot(a.robot, sim_s=a.sim_robot_s, port=a.robot_port)
        try:
            print("[experiment] robot: " + robot.connect(), flush=True)
        except RuntimeError as e:
            print(color(f"[experiment] {e}", RED), flush=True)
            return 1

    dec = None
    if a.dry_run:
        session = SESSIONS / f"_dry_{datetime.now():%Y-%m-%d_%H-%M-%S}_{a.name}"
        session.mkdir(parents=True, exist_ok=True)
    else:
        cmd = [interpreter(), str(PIPE / "realtime_intent.py"), "--name", a.name, "--quiet-windows", "--model", a.model]
        if drop:
            cmd += ["--drop", ",".join(drop)]
        if a.phone:
            cmd += ["--phone", a.phone]
        if a.simulate:
            cmd += ["--simulate", a.simulate]
        if robot is not None:
            cmd += ["--robot-trials-only"]           # the logged policies act only inside trials, as the arm does
        print("[experiment] starting the decoder: " + " ".join(cmd[1:]), flush=True)
        dec = DecoderProc(cmd)
        t0 = time.time()
        while dec.session is None or not (dec.seen["imotions"] and dec.seen["neon"]):
            if not dec.alive() or time.time() - t0 > 120:
                missing = [k for k, v in dec.seen.items() if not v]
                print(color(f"[experiment] the sensors did not connect ({', '.join(missing) or 'decoder'}); "
                            "nothing recorded.", RED), flush=True)
                if dec.alive():
                    dec.kill_tree()
                return 1
            time.sleep(0.2)
        session = dec.session
        banner("SENSORS CONNECTED -- filling the 8 s buffer", GREEN)
        time.sleep(10.0)
        print("   " + (dec.health or "[health] (no health line yet)"), flush=True)

    (session / "plan.csv").parent.mkdir(parents=True, exist_ok=True)
    with (session / "plan.csv").open("w", newline="", encoding="utf-8") as f:
        cols = ["block", "k", "n", "type", "task", "first", "cands", "fault", "look_s", "delib_s", "switch_s"]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(plan)
    meta = {"name": a.name, "seed": seed, "blocks": blocks, "fault_sensors": fault_sensors, "drop": drop,
            "model": a.model, "simulate": a.simulate, "dry_run": a.dry_run, "timing": asdict(timing),
            "faults_c": a.faults_c, "faults_d": a.faults_d, "started": datetime.now().isoformat(timespec="seconds"),
            "perf_at_start": time.perf_counter(), "unix_at_start": time.time(), "tts": voice.ok and not a.mute,
            "keys": "Enter fault in place/removed, p pause, x repeat trial, q stop, s stop the arm",
            "robot": a.robot, "act_timeout": a.act_timeout if robot else None,
            "sim_robot_s": a.sim_robot_s if a.robot == "sim" else None}
    (session / "session.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    ev = EventLog(session / "events.csv")
    ev.log("session_start", detail=f"name={a.name};model={a.model};seed={seed}")

    n_task = sum(1 for r in plan if r["block"] not in ("P",))
    banner(f"SESSION {a.name}: blocks {' '.join(blocks)}, {len(plan)} trials ({n_task} scored)\n  "
           f"folder: {session}", GREEN)
    print(PARTICIPANT_BRIEF, flush=True)
    if robot is not None:
        print("  With the robot: two low beeps also mean that the robot has understood you and now does the task.\n"
              "      Rest and stay still until it is back home; the next trial starts when the experimenter is ready.",
              flush=True)
    print(color("\n   keys during a block:  p pause   x repeat this trial   q stop   "
                + ("s STOP THE ARM   " if robot is not None else "") + "(Enter only when asked)", CYAN), flush=True)

    runner = Runner(a, plan, timing, voice, dec, ev)
    if robot is not None:
        runner.robot = robot
        runner.watch = ActWatcher(session / "windows.csv", robot, ev, voice)
    status = 0
    try:
        for b in blocks:
            runner.run_block(b, [r for r in plan if r["block"] == b])
    except Quit as e:
        print(color(f"\n[experiment] {e}", YELLOW), flush=True)
        ev.log("quit", detail=str(e))
    except KeyboardInterrupt:
        print(color("\n[experiment] interrupted (Ctrl+C)", YELLOW), flush=True)
        ev.log("quit", detail="Ctrl+C")
        status = 130
    finally:
        if dec is not None and dec.alive():
            dec.send("e")                            # closes a trial left open (ignored otherwise)
            time.sleep(1.0)
        if runner.watch is not None:
            runner.watch.close()
        ev.log("session_end")
        voice.say("Finished. Thank you.")
        ev.close()
        if dec is not None:
            dec.close()
        if robot is not None:
            robot.close()

    done = [r for r in runner.results if r["ok"] is not None]
    acts = [r for r in runner.results if r.get("executed")]
    banner(f"SESSION FINISHED -- {len(runner.results)} trials run"
           + (f", {sum(r['ok'] for r in done)}/{len(done)} decided correctly" if done else "")
           + (f", the arm acted in {len(acts)} ({sum(r['executed'] == r['task'] for r in acts)} with the cued task)"
              if robot is not None else "")
           + f"\n  {session}", GREEN)
    if not a.dry_run and not a.no_analysis and (session / "windows.csv").is_file():
        print("[experiment] running live_analysis.py ...", flush=True)
        subprocess.run([interpreter(), str(PIPE / "live_analysis.py"), "--session", str(session)], cwd=str(PIPE))
    else:
        print(f"   analysis:  python live_analysis.py --session \"{session}\"", flush=True)
    return status


if __name__ == "__main__":
    sys.exit(main())
