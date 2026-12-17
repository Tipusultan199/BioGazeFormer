"""run_trial.py -- ONE trial of the final experiment; live_session.py must be running in another window.

    ..\\.venv\\Scripts\\python.exe run_trial.py --loop       every trial in turn: Enter before each one, q stops
    ..\\.venv\\Scripts\\python.exe run_trial.py              the next trial of the participant's plan (one only)
    ..\\.venv\\Scripts\\python.exe run_trial.py --status     what is done, results so far, the next trial (runs nothing)
    ..\\.venv\\Scripts\\python.exe run_trial.py --bad        the last trial went wrong: it is redone at the end of its block
    ..\\.venv\\Scripts\\python.exe run_trial.py --again      the last trial went wrong: run it again now
    ..\\.venv\\Scripts\\python.exe run_trial.py --trial 37   plan trial 37 now
    ..\\.venv\\Scripts\\python.exe run_trial.py --end        end the session (live_session.py then runs the analysis)

Before every trial this window shows the NEXT TRIAL card (the task, the cues the participant will hear, what they do,
and your part: the sensor fault) and waits for Enter. Do not tell the participant the task before the trial: the
speaker says it at the cue, after "Look around".
The card also shows the decoder's rating of each sensor over the last 20 s at rest (2026-11-18). A red CHECK EEG line
means the cap has lost contact (the cause-aware arm will stay still): fix it before Enter. NO DATA = a stream stopped.

A trial: "Look around" -> [the fault, by the experimenter] -> the cue(s) -> the person acts -> the first ACT of the
cause-aware policy starts the arm on the decoded task (two low beeps: the person rests) -> the decoder's decision
-> the arm completes the task and is home -> the result and the next trial. Without an ACT within the act timeout
after the last cue, the beeps end the task period and the arm does not move (it still acts if an ACT comes before
the decision).

Keys in this window during the trial:
  Enter  the fault is in place / the sensor is restored (only when asked)
  x      this trial went wrong: it is redone at the end of its block
  s      STOP THE ARM                 Ctrl+C  stop the trial and the arm (the trial is redone later)

After each trial (--loop; 2026-11-10) this window asks whether to keep the result:
  Enter  keep it and go on to the next trial
  r      REDO this trial now: its result is thrown away (marked bad; the analysis and the Excel file leave it out,
         with its windows) and the same plan trial runs again; only the redo counts
  q      keep it and stop here (the same command carries on later)
A trial that went wrong (x, Ctrl+C) is not counted anyway: r redoes it now, Enter at the end of its block.
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import socket
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from live_session import (PORT, add_progress, describe, next_trial, read_plan, read_progress, sensors_label,
                          status_of, subject_dir, summary)
from run_experiment import (BLOCK_INFO, BOLD, CYAN, DIM, FAULT_HOW, GREEN, PARTICIPANT_BRIEF, RED, TASKS, YELLOW,
                            ActWatcher, EventLog, Keys, Quit, Runner, Timing, Voice, banner, color, delib_phrase,
                            phrases_for, spoken)

RESET_AFTER = {"Bottle": "put the BOTTLE back on its pick-up spot", "Plant": "put the PLANT back on its pick-up spot"}


def trial_card(tr: dict, plan: list, n_done: int, info: dict) -> None:
    """Before the trial starts: the task, what the participant will hear and do, and the experimenter's part.
    The participant hears the task from the speaker at the cue, never before the trial."""
    final, ttype, fault = tr["task"], tr["type"], tr["fault"]
    if ttype == "rest":
        task = "REST  (no movement; the arm must stay still)"
    elif ttype == "change":
        task = f"{tr['first'].upper()} -> {final.upper()}  (change of mind)"
    else:
        task = final.upper() + {"delib": "  (after deliberation)", "fault": f"  (with an {fault} fault)",
                                "both": f"  (after deliberation, with an {fault} fault)"}.get(ttype, "")
    banner(f"NEXT TRIAL: {task}\n"
           f"  {BLOCK_INFO[tr['block']][0]}, {tr['k']} of {tr['n']}   |   plan trial {tr['plan_k']} of {len(plan)}, "
           f"{n_done} done   |   {info['name']}, sensors {sensors_label(info.get('drop'))}", BOLD)
    hears = ["Look around."]
    if ttype in ("delib", "both"):
        hears.append(delib_phrase(tr["cands"].split("|")))
    hears.append(spoken(tr["first"] if ttype == "change" else final))
    if ttype == "change":
        hears.append(f"Switch to {final.lower()}.")
    look = "looks around (hands still)"
    does = {
        "clear": f"{look}; at \"{final}\" does the {final.lower()} task at once, until the two low beeps",
        "rest": f"{look}; at \"Rest\" stays still, hands at rest, until the two low beeps",
        "delib": f"{look}; then looks between the named objects (hands still); at \"{final}\" does it at once",
        "change": f"{look}; at \"{tr['first']}\" starts it; at \"Switch to {final.lower()}\" changes to it at once",
        "fault": f"{look}; at \"{final}\" does the {final.lower()} task at once, as usual",
        "both": f"{look}; then looks between the named objects (hands still); at \"{final}\" does it at once",
        "calib": f"{look}; at \"{final}\" does the {final.lower()} task",
    }.get(ttype, "")
    print("   participant hears:  " + "  ...  ".join(f'"{h}"' for h in hears)
          + ("   (from the speaker)" if not info.get("mute") else "   (SAY each cue when it is shown in this window)"))
    print(f"   participant does:   {does}")
    if fault:
        print(color(f"   YOU (fault):        after \"Look around\", when asked: {FAULT_HOW[fault][0]}, then Enter;\n"
                    f"                       after the task, when asked: {FAULT_HOW[fault][1]}, then Enter", RED))
    print(color("   check:              the arm is home; the bottle and the plant are on their pick-up spots", DIM),
          flush=True)


class Link:
    """JSON lines to live_session.py."""

    def __init__(self, port: int):
        try:
            self.sock = socket.create_connection(("127.0.0.1", port), timeout=5)
        except OSError as e:
            raise SystemExit(color(f"live_session.py is not running (nothing on port {port}): start it first. ({e})",
                                   RED))
        self.rf = self.sock.makefile("r", encoding="utf-8")
        self.lock = threading.Lock()
        self.ok = True

    def call(self, msg: dict, timeout: float = 10.0) -> dict:
        with self.lock:
            try:
                self.sock.settimeout(timeout)
                self.sock.sendall((json.dumps(msg) + "\n").encode("utf-8"))
                line = self.rf.readline()
            except OSError as e:
                self.ok = False
                return {"error": f"lost live_session.py ({e})"}
        if not line:
            self.ok = False
            return {"error": "live_session.py closed the connection"}
        return json.loads(line)

    def close(self) -> None:
        if self.ok:
            self.call({"op": "bye"}, timeout=2)
        for f in (self.rf.close, self.sock.close):
            try:
                f()
            except OSError:
                pass


class RemoteDecoder:
    """What run_experiment.Runner uses of the decoder (send, verdicts, alive, quiet), through live_session.py.
    The Runner (start_at_cue) sends 's' at the trial's first spoken cue: the decoder's trial starts then, with the
    class and context set before the trial (cls, ctx). A trial started earlier with start() skips that 's'."""

    def __init__(self, link: Link):
        self.link, self.quiet, self.verdicts = link, False, queue.Queue()
        self.trial = None
        self.prestarted = False
        self.cls = self.ctx = None

    def start(self, cls, ctx) -> int:
        r = self.link.call({"op": "start", "cls": cls, "ctx": ctx})
        if "trial" not in r:
            raise Quit(r.get("error", "live_session.py did not start the trial"))
        self.trial, self.prestarted = r["trial"], True
        return self.trial

    def alive(self) -> bool:
        return self.link.ok

    def send(self, text: str) -> None:
        if text.startswith("s"):
            if not self.prestarted:         # the first cue: start the decoder's trial now
                self.start(self.cls, self.ctx)
            self.prestarted = False
            return
        if text.startswith("e"):
            def end():
                r = self.link.call({"op": "end"}, timeout=40)
                if r.get("line"):
                    self.verdicts.put(r["line"])
            threading.Thread(target=end, name="end-trial", daemon=True).start()

    def end_now(self) -> None:
        self.link.call({"op": "end"}, timeout=40)


def mark_bad(row: dict, why: str, prog_path: Path) -> None:
    """A trial already run went wrong: mark its decoder trial bad in its session's events.csv (the analysis drops
    it) and in progress.csv (it is redone at the end of its block)."""
    ev_path = Path(row["session"]) / "events.csv"
    if ev_path.is_file() and row.get("decoder_trial"):
        ev = EventLog(ev_path, append=True)
        ev.log("bad", {"block": row["block"], "trial": int(row["decoder_trial"]), "k": row["k"], "n": row["n"],
                       "type": row["type"]}, detail=why)
        ev.close()
    add_progress(prog_path, dict(row, attempt=row["attempt"], status="bad", note=why,
                                 ended=datetime.now().isoformat(timespec="seconds")))


def real_warnings(health: str, drop) -> list:
    """The health line's warnings, without the expected one about sensors left out on purpose (--drop)."""
    if "WARNING:" not in health:
        return []
    out = []
    for w in health.split("WARNING:", 1)[1].split(";"):
        w = w.strip()
        if w.startswith("no ") and " data" in w and all(s in drop for s in w[3:w.index(" data")].split("/")):
            continue
        if w:
            out.append(w)
    return out


# The card's reliability line (2026-11-18). In Sub-43 the EEG cap lost contact at session trial 16 and stayed so for
# the rest of part 1 (47 attempts): the stream kept flowing, so the health line stayed quiet, while V4 rated the
# EEG 0.06-0.22 before every later trial and the cause-aware arm stopped on "sensor problem: EEG". The card now shows
# the decoder's own rating.
# Checked on the six sessions of Sub-41..43: EEG below 0.2 at rest was followed
# by a trial with mostly low EEG in 39 of 49 cards (3 % after a normal card), so EEG gets a red CHECK. EMG was low on
# 4 cards, never followed by a low trial: a yellow hint. A low ET rating at rest did not predict the trial (25 % vs
# 10 %; gaze at rest is not task gaze): ET shows its number only, and a CHECK only when its data stop.
REST_LOOK_S = 60.0          # the windows between trials (the participant at rest) in the last 60 s ...
REST_MAX_WINDOWS = 80       # ... the newest 80 of them (20 s at the 0.248 s step)
REL_MIN = 0.2               # = realtime_app.SENSOR_R_MIN: below it the cause-aware arm STOPs ("sensor problem")
REL_MIN_WINDOWS = 8         # fewer rest windows than this (2 s): no rating shown
REL_FIX = {"EEG": "the cap has lost contact? Check NIC2 (the 8 channels must look different), press the electrodes "
                  "on or add gel",
           "EMG": "if it stays low, an electrode or the ground may be loose: press them on"}
STREAM_FIX = {"EEG": "NIC2 streaming with its LSL outlet on, and the LSL EEG sensor Collecting in iMotions",
              "EMG": "Biosignalsplux Collecting in iMotions",
              "ET": "glasses plugged into the phone, Companion app open; if it stays, unplug the glasses for 5 s"}


def _tail_rows(path: Path, nbytes: int = 200_000) -> list:
    """The last rows of a CSV that the decoder is still writing, as dicts (a cut first line and a half-written last
    line are dropped)."""
    import csv
    with path.open("rb") as f:
        header = next(csv.reader([f.readline().decode("utf-8", "replace")]), [])
        body = f.tell()
        f.seek(0, os.SEEK_END)
        start = max(body, f.tell() - nbytes)
        f.seek(start)
        chunk = f.read().decode("utf-8", "replace")
    lines = chunk.split("\n")
    if start > body:
        lines = lines[1:]
    lines = lines[:-1]                   # after the last "\n": empty, or a line still being written
    return [dict(zip(header, v)) for v in csv.reader(lines) if len(v) == len(header)]


def _busy_spans(events: Path) -> list:
    """(t0, t1) on the perf clock when the participant is not simply at rest: every trial (trial_start..trial_end)
    and every fault (fault_on..fault_off). A span still open ends at the next trial start, or never."""
    import csv
    spans, open_ = [], {}
    with events.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            try:
                t = float(r.get("t_perf") or "")
            except ValueError:
                continue
            k = r.get("kind")
            if k == "trial_start":
                spans += [(a, t) for a in open_.values()]   # a trial stopped without its end (x, Ctrl+C)
                open_ = {"trial": t}
            elif k == "fault_on":
                open_["fault"] = t
            elif k in ("trial_end", "fault_off"):
                a = open_.pop("trial" if k == "trial_end" else "fault", None)
                if a is not None:
                    spans.append((a, t))
    return spans + [(a, float("inf")) for a in open_.values()]


def rest_reliability(session: Path, drop=(), seconds: float = REST_LOOK_S, now=None, rows=None, spans=None) -> dict:
    """{sensor in use: (rest windows, median r over the windows with its data, share of windows without its data,
    seconds from the oldest used window's end to the newest window's end)} over the newest REST_MAX_WINDOWS decoded
    windows of the last `seconds` s that overlap no trial and no fault. {} with fewer than REL_MIN_WINDOWS of them.
    now / rows / spans (testing): the windows decoded by `now`, given rows and spans instead of the session files."""
    from statistics import median
    rows = _tail_rows(session / "windows.csv") if rows is None else rows
    spans = _busy_spans(session / "events.csv") if spans is None else spans
    wins = []
    for r in rows:
        try:
            a, b = float(r["window_start_s"]), float(r["window_end_s"])
            if now is not None and float(r["decoded_at_s"]) > now:
                continue
        except (KeyError, TypeError, ValueError):
            continue
        wins.append((a, b, r))
    if not wins:
        return {}
    end = max(b for _, b, _ in wins)
    rest = sorted(((b, r) for a, b, r in wins if b > end - seconds and not any(a < t1 and b > t0 for t0, t1 in spans)),
                  key=lambda x: x[0])[-REST_MAX_WINDOWS:]
    if len(rest) < REL_MIN_WINDOWS:
        return {}
    span = end - rest[0][0]
    rest = [r for _, r in rest]
    out = {}
    for m in ("EEG", "EMG", "ET"):
        if m in drop:
            continue
        have = [r for r in rest if m not in str(r.get("missing") or "").split("/")]
        vals = []
        for r in have:
            try:
                vals.append(float(r[f"r_{m}"]))
            except (KeyError, TypeError, ValueError):
                pass
        out[m] = (len(rest), median(vals) if vals else None, 1 - len(have) / len(rest), span)
    return out


def rest_checks(stats: dict) -> tuple:
    """(the parts of the reliability line, [(sensor, 'red' | 'yellow', CHECK text)]) for rest_reliability's stats."""
    parts, checks = [], []
    for m, (n, med, miss, span) in stats.items():
        if miss > 0.5 or med is None:
            parts.append(f"{m} NO DATA")
            checks.append((m, "red", f"{m}: no data in {miss:.0%} of the rest windows: the stream has stopped "
                                     f"({STREAM_FIX[m]})"))
        elif med < REL_MIN and m in REL_FIX:
            parts.append(f"{m} {med:.2f} LOW")
            checks.append((m, "red" if m == "EEG" else "yellow",
                           f"{m}: rated {med:.2f} at rest (the arm stops below {REL_MIN}): {REL_FIX[m]}"))
        else:
            parts.append(f"{m} {med:.2f}")
    return parts, checks


def show_rest_reliability(session: Path, drop=()) -> list:
    """The card's reliability line, and a CHECK line for a sensor that has stopped or that the cause-aware arm would
    stop on. Display only: it never stops or delays a trial, and never raises. Returns the sensors with a CHECK."""
    try:
        stats = rest_reliability(session, drop)
        if not stats:
            print(color("   reliability at rest: too few windows between trials yet", DIM), flush=True)
            return []
        parts, checks = rest_checks(stats)
        n, span = next(iter(stats.values()))[0::3]
    except Exception as e:              # noqa: BLE001  (a display line must never cost a trial)
        print(color(f"   reliability at rest: not available ({type(e).__name__}: {e})", DIM), flush=True)
        return []
    print(color(f"   reliability at rest ({n} windows between trials, last {span:.0f} s):  " + "   ".join(parts),
                YELLOW if checks else DIM), flush=True)
    for m, level, text in checks:
        print(color(f"   >>> CHECK {text}", RED if level == "red" else YELLOW), flush=True)
    red = [text for _, level, text in checks if level == "red"]
    if any("no data" not in t for t in red):
        print(color("       Fix it before Enter (the dashboard meters show the rating live): while a sensor is rated "
                    "below 0.2, the arm stays still.", RED), flush=True)
    elif red:
        print(color("       Fix it before Enter: until its data come back, the decoder works without that sensor.",
                    RED), flush=True)
    return [m for m, _, _ in checks]


def wait_key(prompt: str, code=CYAN, auto=None) -> bool:
    """Enter -> True, q -> False (auto: testing, confirm after that many seconds)."""
    keys = Keys()
    print(color(f"\n   >>> {prompt}", code), flush=True)
    if auto is not None or keys.msvcrt is None:
        time.sleep(auto or 0.0)
        print(color("   (auto-confirmed)", DIM), flush=True)
        return True
    keys.poll()
    while True:
        for k in keys.poll():
            if k in ("\r", "\n"):
                return True
            if k.lower() == "q":
                return False
        time.sleep(0.03)


AUTO_ANSWERS = None     # testing only: RUN_TRIAL_AUTO_ANSWERS="keep,redo,..." answers ask_keep in auto mode


def ask_keep(good: bool, auto=None) -> str:
    """After a trial in --loop: 'keep' (Enter), 'redo' (r: run the same plan trial again now; the result just shown
    is thrown away) or 'stop' (q). A trial that went wrong (x, Ctrl+C) is not counted anyway: Enter then leaves it
    to be redone at the end of its block. auto (testing): the answers in RUN_TRIAL_AUTO_ANSWERS, then 'keep'."""
    global AUTO_ANSWERS
    if good:
        prompt = ("KEEP this trial's result?   Enter = keep it, next trial   |   r = REDO this trial now "
                  "(this result is thrown away)   |   q = keep it and stop here")
    else:
        prompt = ("This trial went wrong and is not counted.   r = REDO it now   |   Enter = redo it at the end "
                  "of its block   |   q = stop here")
    keys = Keys()
    print(color(f"\n   >>> {prompt}", YELLOW), flush=True)
    if auto is not None or keys.msvcrt is None:
        if AUTO_ANSWERS is None:
            AUTO_ANSWERS = [x.strip() for x in os.environ.get("RUN_TRIAL_AUTO_ANSWERS", "").split(",") if x.strip()]
        ans = AUTO_ANSWERS.pop(0) if AUTO_ANSWERS else "keep"
        time.sleep(auto or 0.0)
        print(color(f"   (auto: {ans})", DIM), flush=True)
        return ans
    keys.poll()
    while True:
        for k in keys.poll():
            if k in ("\r", "\n"):
                return "keep"
            if k.lower() == "r":
                return "redo"
            if k.lower() == "q":
                return "stop"
        time.sleep(0.03)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--status", action="store_true", help="progress and the next trial; runs nothing")
    ap.add_argument("--bad", action="store_true", help="mark the last trial bad (redone at the end of its block)")
    ap.add_argument("--again", action="store_true", help="mark the last trial bad and run it again now")
    ap.add_argument("--trial", type=int, default=None, metavar="K", help="run plan trial K now")
    ap.add_argument("--end", action="store_true", help="end the session (live_session.py runs the analysis)")
    ap.add_argument("--name", default=None, help="--status without a running session: the participant")
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--loop", action="store_true",
                    help="every trial in turn: after each trial, Enter keeps its result and r redoes it now; "
                         "the next card waits for Enter (q stops)")
    a = ap.parse_args()
    a.redo_note, a.last_run = None, None
    if not a.loop or a.status or a.end:
        return one_trial(a)[0]
    print(color("   --loop: the trials run one after another. Before each one: Enter starts it, q stops here "
                "(the same command carries on later). After each one: Enter keeps its result, r redoes it now.",
                DIM), flush=True)
    code = 0
    try:
        while True:
            a.last_run = None
            code, go_on = one_trial(a)
            a.bad = a.again = False                # --bad / --again / --trial apply to the first trial only
            a.trial, a.redo_note = None, None
            if not go_on:
                return code
            if a.last_run is not None:             # a trial ran: keep its result, or redo it now
                ans = ask_keep(a.last_run["good"], a.last_run["auto"])
                if ans == "redo":
                    a.again = True                 # the next round marks it bad and runs the same plan trial
                    a.redo_note = "redone right after the trial (r)"
                elif ans == "stop":
                    print(color("   stopped here; the same command carries on", YELLOW), flush=True)
                    return code
    except KeyboardInterrupt:
        print(color("\n   stopped between trials (Ctrl+C); the same command carries on", YELLOW), flush=True)
        return code


def one_trial(a) -> tuple:
    """One trial (or --status / --bad / --end). Returns (exit code, whether --loop goes on to the next trial)."""
    if a.status and a.name:                       # no session needed
        sdir = subject_dir(a.name)
        plan, prog = read_plan(sdir / "plan.csv"), read_progress(sdir / "progress.csv")
        nxt = next_trial(plan, prog)
        print(f"{a.name}: {sum(1 for s in status_of(prog).values() if s == 'done')}/{len(plan)} trials done\n"
              + summary(plan, prog) + f"\nnext: {describe(nxt) if nxt else 'nothing: the plan is done'}")
        return 0, False

    link = Link(a.port)
    info = link.call({"op": "hello"})
    if "error" in info:
        print(color(info["error"], RED))
        return 1, False
    sdir = Path(info["subject_dir"])
    plan_path, prog_path = sdir / "plan.csv", sdir / "progress.csv"
    plan, prog = read_plan(plan_path), read_progress(prog_path)
    st = status_of(prog)
    n_done = sum(1 for s in st.values() if s == "done")

    if a.end:
        r = link.call({"op": "shutdown"})
        link.close()
        print(color("the session is ending (see its window: it runs the analysis)" if r.get("ok") else
                    "a trial is still running: end the session after it", GREEN if r.get("ok") else YELLOW))
        return 0, False
    if a.status:
        nxt = next_trial(plan, prog)
        print(f"{info['name']}: {n_done}/{len(plan)} trials done\n" + summary(plan, prog)
              + f"\nnext: {describe(nxt) if nxt else 'nothing: the plan is done'}\n"
              + f"sensors: {info.get('health') or '(no health line yet)'}")
        link.close()
        return 0, False

    last = prog[-1] if prog else None
    if a.bad or a.again:
        if last is None:
            print(color("no trial has been run yet", YELLOW))
            link.close()
            return 1, False
        # describe the plan row: a progress.csv row has no 'first', which a change-of-mind trial needs (this
        # crashed --again / --bad after a change-of-mind trial until 2026-11-10)
        last_plan = next(r for r in plan if r["plan_k"] == int(last["plan_k"]))
        if last["status"] == "done":
            why = getattr(a, "redo_note", None) or "marked bad with run_trial.py " + ("--again" if a.again else "--bad")
            mark_bad(last, why, prog_path)
            print(color(f"plan trial {last['plan_k']} ({describe(last_plan)}): its result is thrown away (marked "
                        "bad)" + ("; it runs again now" if a.again else ""), YELLOW))
        if a.bad:
            nxt = next_trial(plan, read_progress(prog_path))
            print(f"it is redone at the end of block {last['block']};  next: {describe(nxt) if nxt else '-'}")
            link.close()
            return 0, a.loop
        tr = last_plan
    elif a.trial is not None:
        tr = next((r for r in plan if r["plan_k"] == a.trial), None)
        if tr is None:
            print(color(f"the plan has trials 1..{len(plan)}", RED))
            link.close()
            return 1, False
        if st.get(tr["plan_k"]) == "done":
            if not wait_key(f"plan trial {a.trial} is done already. Run it again and mark the earlier run bad? "
                            "Enter = yes, q = no", YELLOW, info["auto_enter"]):
                link.close()
                return 0, False
            mark_bad(next(r for r in reversed(prog) if int(r["plan_k"]) == a.trial), "redone with run_trial.py --trial",
                     prog_path)
    else:
        tr = next_trial(plan, prog)
        if tr is None:
            print(color(f"every trial of {info['name']}'s plan is done ({len(plan)}). End the session: "
                        "run_trial.py --end  (or q in the session window)", GREEN))
            link.close()
            return 0, False
    prog = read_progress(prog_path)
    n_done = sum(1 for s in status_of(prog).values() if s == "done")

    # first trial of the participant / of a block: what to tell the participant
    if not prog:
        banner(f"FIRST TRIAL OF {info['name']}", BOLD)
        print(PARTICIPANT_BRIEF)
        if info["robot"] != "none":
            print("  With the robot: two low beeps also mean that the robot has understood you and now does the task."
                  "\n      Rest and stay still until it is back home.")
    if not any(r["block"] == tr["block"] for r in prog):
        title, how = BLOCK_INFO[tr["block"]]
        banner(f"{title}  --  {tr['n']} trials", BOLD)
        print(f"   tell the participant: {how}")
    # every trial: what comes now (the participant hears the task from the speaker at the cue, not before)
    trial_card(tr, plan, n_done, info)
    health = info.get("health") or ""
    warns = real_warnings(health, info.get("drop") or [])
    print(color(f"   sensors: {health or '(no health line yet)'}", YELLOW if warns else DIM))
    if warns:
        print(color(f"   >>> CHECK: {'; '.join(warns)}", RED), flush=True)
    show_rest_reliability(Path(info.get("session") or "."), info.get("drop") or [])
    if not wait_key("Participant ready and at rest, arm home?  Enter = start this trial,  "
                    + ("q = stop here" if a.loop else "q = cancel"), CYAN, info["auto_enter"]):
        link.close()
        return 0, False

    timing = Timing(**info["timing"])
    voice = Voice(mute=info["mute"], rate=info["rate"])
    voice.prepare(phrases_for(plan))
    session = Path(info["session"])
    robot = watch = None
    if info["robot"] != "none":
        from robot import make_robot
        robot = make_robot(info["robot"], sim_s=info["sim_robot_s"], port=info["robot_port"])
        try:
            robot.connect()
        except RuntimeError as e:
            print(color(str(e), RED))
            link.close()
            return 1, False
    dec = RemoteDecoder(link)
    ev = EventLog(session / "events.csv", append=True)
    runner = Runner(SimpleNamespace(auto_enter=info["auto_enter"], act_timeout=info["act_timeout"]), plan, timing,
                    voice, dec, ev)
    if robot is not None:
        runner.robot = robot
        runner.watch = watch = ActWatcher(session / "windows.csv", robot, ev, voice, from_end=True)

    attempt = len(prog) + 1
    started = datetime.now().isoformat(timespec="seconds")
    print(color(f"\n   plan trial {tr['plan_k']}/{len(plan)}  ({n_done} done)", BOLD), flush=True)
    good, note = False, ""
    # The decoder's trial opens at the first spoken cue (runner.start_at_cue), so nothing decoded during
    # "Look around" can start the arm or enter the decision. The decoder will number it n = its last trial + 1.
    n = int(info.get("last_trial") or 0) + 1
    dec.cls = None if tr["block"] == "P" else TASKS.index(tr["task"])
    dec.ctx = {"block": tr["block"], "k": tr["k"], "n": tr["n"], "type": tr["type"], "what": describe(tr)}
    runner.start_at_cue = True
    runner.trial_no = n - 1                         # run_trial numbers the trial n, as the decoder does
    try:
        good = runner.run_trial(dict(tr))
        if not good:
            note = "x pressed during the trial"
    except KeyboardInterrupt:
        note = "stopped with Ctrl+C"
    except Quit as e:
        note = f"stopped: {e}"
    if dec.trial is not None and dec.trial != n:
        print(color(f"   WARNING: the decoder numbered this trial {dec.trial}, not {n}; its events may not match",
                    RED), flush=True)
    if note and note != "x pressed during the trial":   # stopped part-way: stop the arm, close the decoder trial
        print(color(f"\n   {note}", YELLOW), flush=True)
        if robot is not None:
            robot.stop()
        if dec.trial is None and dec.alive():       # stopped before the first cue: open (and below close) the
            try:                                    # decoder's trial n anyway, so the next trial cannot reuse n
                dec.start(dec.cls, dec.ctx)
            except Quit:
                pass
        if dec.trial is not None:
            ev.log("bad", {"block": tr["block"], "trial": dec.trial, "k": tr["k"], "n": tr["n"], "type": tr["type"]},
                   detail=note)
            if dec.alive():
                dec.end_now()
        good = False
    res = runner.results[-1] if runner.results else {}
    robot_s = ""
    if watch is not None and watch.acted is not None and robot.t_done:
        robot_s = round(robot.t_done - watch.acted[1], 1)
    if watch is not None:
        watch.close()
    if robot is not None:
        robot.close()
    ev.close()
    add_progress(prog_path, {
        "attempt": attempt, "plan_k": tr["plan_k"], "block": tr["block"], "k": tr["k"], "n": tr["n"],
        "type": tr["type"], "task": tr["task"], "fault": tr["fault"], "status": "done" if good else "bad",
        "session": str(session), "decoder_trial": dec.trial if dec.trial is not None else "",
        "decided": res.get("decided", ""),
        "ok": res.get("ok", ""), "executed": res.get("executed", ""), "robot_s": robot_s, "started": started,
        "ended": datetime.now().isoformat(timespec="seconds"), "note": note})
    link.close()

    prog = read_progress(prog_path)
    nxt = next_trial(plan, prog)
    done_now = sum(1 for s in status_of(prog).values() if s == "done")
    out = [f"plan trial {tr['plan_k']}: " + ("DONE" if good else "TO REDO (end of its block)")
           + f"   cued {tr['task'].upper()}"
           + (f", decided {res['decided'].upper()}" if res.get("decided") else "")
           + ("" if res.get("ok") is None or res.get("ok") == "" else "  (correct)" if res.get("ok") else "  (miss)")]
    if robot is not None:
        out.append(f"arm: executed {res['executed'].upper()}" + (f" in {robot_s:.0f} s" if robot_s != "" else "")
                   if res.get("executed") else f"arm: did not act (last command: {watch.last or 'none'})")
    out.append(f"{done_now}/{len(plan)} done;  next: {describe(nxt) if nxt else 'nothing: the plan is done (run_trial.py --end)'}")
    banner("\n  ".join(out), GREEN if good else YELLOW, "-")
    if res.get("executed") in RESET_AFTER:
        print(color(f"   >>> before the next trial: {RESET_AFTER[res['executed']]}", RED), flush=True)
    a.last_run = {"good": good, "auto": info["auto_enter"], "plan_k": tr["plan_k"]}
    return (0 if good else 2), True


if __name__ == "__main__":
    sys.exit(main())
