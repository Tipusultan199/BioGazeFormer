"""robot_teach.py -- record the five tasks on the Kinova Gen3 by moving it by hand, and play them back.

Run from the experiment folder with the robot environment:
    ..\\.venv_robot\\Scripts\\python.exe robot_teach.py status            read-only: joints, gripper, state, tasks
    ..\\.venv_robot\\Scripts\\python.exe robot_teach.py sethome           save where the arm is now as Home (no motion)
    ..\\.venv_robot\\Scripts\\python.exe robot_teach.py home              send the arm Home (moves)
    ..\\.venv_robot\\Scripts\\python.exe robot_teach.py record Clock      record a task by hand guiding
    ..\\.venv_robot\\Scripts\\python.exe robot_teach.py play Clock --speed 0.5     replay it (moves), then Home
    ..\\.venv_robot\\Scripts\\python.exe robot_teach.py gripper open      (close, or a % closed like 40) test it
    ..\\.venv_robot\\Scripts\\python.exe robot_teach.py list              the recorded tasks (no arm needed)

Recording (record TASK): the arm goes Home, then you move it through the task while it is recorded:
  --mode cartesian (default)  hand guiding: push the end-effector and the arm follows
  --mode joint                hand guiding: each joint follows your push
  --mode gamepad              nothing is switched on: drive the arm with the Xbox controller (or the Web App)
  --mode button               nothing is switched on: hold the admittance button on the arm's wrist
Keys while recording:
  c / o        close / open the gripper by one small step (--grip-step, default 1 % of its travel); hold the key
               to keep going (about 30 steps per second)
  C / O        (Shift) ten steps at a time
  Enter        stop and save          x   discard
Each run of presses (gaps under 0.7 s) is replayed as one move to where you left the gripper, at the time you began.
Without key presses, gripper moves made another way (the Xbox controller) are found in the recorded gripper position
and replayed to the same % (each move of more than 1.5 % that then stops; a full open or close replays as 0 or 100 %).
Joint angles, tool pose and gripper position are sampled at --rate Hz into robot_tasks/<Task>.json (+ .csv).
A new recording of a task replaces the old one (which moves to robot_tasks/old/).

Playback (play TASK) and the experiment (robot_server.py) replay the same file: the gripper goes to its start value,
the arm moves slowly to the start pose, follows the recorded path (pauses are skipped), and goes Home.

SAFETY: keep the emergency stop in your hand whenever the arm moves. Ctrl+C stops the arm.
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import msvcrt
import threading
import time
from datetime import datetime

from kinova_arm import (DEFAULT_IP, TASK_DIR, TASKS, Arm, gripper_events_from_trace, load_home, load_task,
                        merge_gripper_events, plan_trajectory, save_home, save_task, task_file, wrap180)

GUIDING = ("cartesian", "joint")         # modes that switch hand guiding on; gamepad / button switch nothing


class GripperKeys:
    """c / o move the gripper's target by `step` (C / O: ten steps); a held key repeats. The target is sent at most
    every `send_s`. A run of presses with gaps under `gap_s` becomes one event: the time of its first press and the
    final target, which is what the replay reproduces."""

    def __init__(self, arm, lock, start: float, step: float, gap_s: float = 0.7, send_s: float = 0.05):
        self.arm, self.lock, self.step, self.gap_s, self.send_s = arm, lock, step, gap_s, send_s
        self.target = self.sent = min(max(start, 0.0), 1.0)
        self.burst_t, self.last_key, self.last_send = None, 0.0, -1.0
        self.events, self.dead = [], False

    def key(self, ch: str, now: float) -> bool:
        d = {"c": self.step, "o": -self.step, "C": 10 * self.step, "O": -10 * self.step}.get(ch)
        if d is None or self.dead:
            return d is not None
        new = round(min(max(self.target + d, 0.0), 1.0), 4)
        if new != self.target:
            self.target = new
            if self.burst_t is None:
                self.burst_t = now
            self.last_key = now
        return True

    def tick(self, now: float, final: bool = False):
        """Send the target if it changed, and close a finished run of presses."""
        if self.target != self.sent and (final or now - self.last_send >= self.send_s):
            with self.lock:
                ok = self.arm.gripper_to(self.target)
            self.last_send = now
            if ok:
                self.sent = self.target
            else:
                print("  no gripper answered; gripper keys are ignored", flush=True)
                self.dead, self.burst_t = True, None
        if self.burst_t is not None and self.sent == self.target and (final or now - self.last_key > self.gap_s):
            self.events.append({"t": round(self.burst_t, 3), "value": round(self.target, 4), "source": "key"})
            print(f"  gripper -> {self.target * 100:.0f} % closed (adjusted from {self.burst_t:.1f} s)", flush=True)
            self.burst_t = None


def task_name(name: str) -> str:
    for t in TASKS:
        if t.lower() == name.lower():
            return t
    return name


def keys():
    """Characters typed so far (no Enter needed)."""
    out = []
    while msvcrt.kbhit():
        out.append(msvcrt.getwch())
    return out


def ask(prompt: str) -> str:
    """Wait for one key: 'enter', or the lower-case character."""
    print(prompt, flush=True)
    keys()                                   # drop anything typed earlier
    while True:
        for ch in keys():
            return "enter" if ch in ("\r", "\n") else ch.lower()
        time.sleep(0.03)


def confirm_motion(what: str) -> bool:
    return ask(f"\n  The arm will move: {what}.\n  Emergency stop in your hand and the space clear? "
               "Enter = go, q = cancel") == "enter"


def show_status(arm: Arm):
    fb = arm.feedback()
    g = arm.gripper_pct(fb)
    print(f"arm      {arm.ip}: {arm.product()}, state {arm.state()}")
    print("joints   " + "  ".join(f"q{j + 1} {v:7.2f}" for j, v in enumerate(arm.joints(fb))) + "   (deg)")
    p = arm.pose(fb)
    print(f"tool     x {p[0]:.3f}  y {p[1]:.3f}  z {p[2]:.3f} m   theta {p[3]:.1f} {p[4]:.1f} {p[5]:.1f} deg")
    print(f"gripper  {'none found' if g is None else f'{g:.1f} % closed'}")
    print(f"home     {arm.home_source()}")
    print(arm.describe())


def cmd_list():
    if not TASK_DIR.exists() or not any(TASK_DIR.glob("*.json")):
        print(f"no recorded tasks yet in {TASK_DIR}")
        return
    for t in TASKS + tuple(p.stem for p in sorted(TASK_DIR.glob("*.json"))
                           if p.stem not in TASKS and not p.stem.startswith("_")):
        rec = load_task(t)
        if rec is None:
            print(f"{t:8s} not recorded")
            continue
        try:
            plan = plan_trajectory(rec)
            n_wp = sum(len(s["waypoints"]) for s in plan["segments"])
            moving = (f"{plan['duration_s']:.1f} s of motion, {n_wp} waypoints"
                      + (f", {plan['wait_s']:.1f} s of planned waits" if plan.get("wait_s") else ""))
        except ValueError as e:
            moving = f"cannot be replayed: {e}"
        print(f"{t:8s} recorded {rec.get('recorded', '?')}: {len(rec['t'])} samples over {rec['t'][-1]:.1f} s, "
              f"{moving}, {len(rec.get('gripper_events', []))} gripper commands")


def cmd_record(arm: Arm, task: str, rate: float, mode: str, grip_step: float = 0.01):
    task = task_name(task)
    if task not in TASKS:
        print(f"note: {task!r} is not one of the experiment's tasks {TASKS}; it is recorded anyway")
    if task_file(task) is not None:
        print(f"note: {task} is already recorded; the new recording replaces it (the old one is kept in old/)")
    show_status(arm)
    k = ask("\nSend the arm Home first, so the recording starts where the experiment starts? Enter = yes, "
            "n = no, q = cancel")
    if k == "q":
        return
    if k == "enter":
        if not confirm_motion("Home"):
            return
        arm.go_home()
        print("  at Home")

    lock = threading.Lock()                  # one Kortex call at a time (sampler and gripper keys)
    if mode in GUIDING:
        arm.set_admittance(mode)
        print(f"\nHand guiding ON ({mode}): hold the arm near the wrist and push; it follows you.")
    elif mode == "gamepad":
        print("\nDrive the arm with the Xbox controller (or the Web App); this window only records it.")
    else:
        print("\nHold the admittance button on the arm's wrist whenever you move it.")
    try:
        if ask(f"Press Enter to START recording here (at Home), then move the arm from Home through {task} and "
               "back toward Home (q = cancel)") != "enter":
            return
        samples = []
        g_now = arm.gripper_pct(arm.feedback())
        grip = GripperKeys(arm, lock, 0.0 if g_now is None else g_now / 100.0, grip_step)
        stop = threading.Event()
        t0 = time.perf_counter()

        def sampler():
            nxt = time.perf_counter()
            while not stop.is_set():
                with lock:
                    fb = arm.feedback()
                t = time.perf_counter() - t0
                samples.append((t, arm.joints(fb), arm.pose(fb), arm.gripper_pct(fb), arm.gripper_current(fb)))
                nxt += 1.0 / rate
                time.sleep(max(0.0, nxt - time.perf_counter()))

        th = threading.Thread(target=sampler, name="sampler", daemon=True)
        th.start()
        print(f"\n  RECORDING {task}   keys: c / o = close / open the gripper a little (hold = keep going, "
              "Shift = 10x), Enter = stop and save, x = discard", flush=True)
        discard, last_print = False, 0.0
        while True:
            done = False
            now = time.perf_counter() - t0
            for ch in keys():
                if ch in ("\r", "\n"):
                    done = True
                elif ch.lower() == "x":
                    done = discard = True
                else:
                    grip.key(ch, now)
            grip.tick(now, final=done)
            if done:
                break
            if now - last_print >= 2.0 and samples:
                last_print = now
                print(f"  {now:5.1f} s  {len(samples)} samples  gripper {grip.target * 100:3.0f} %  q " +
                      " ".join(f"{v:6.1f}" for v in samples[-1][1]), flush=True)
            time.sleep(0.02)
        stop.set()
        th.join(2.0)
        events = grip.events
    finally:
        if mode in GUIDING:
            try:
                arm.set_admittance("disabled")
                print("Hand guiding OFF: the arm holds its position.")
            except Exception as e:
                print(f"could not switch hand guiding off: {e}")

    if discard:
        print("discarded; nothing saved")
        return
    if len(samples) < 2:
        print("too few samples; nothing saved")
        return
    g0 = samples[0][3]
    if g0 is not None and not events:        # no key presses: gripper moves made with the controller (or Web App)
        events = merge_gripper_events([], gripper_events_from_trace([s[0] for s in samples],
                                                                    [s[3] for s in samples]))
        for e in events:
            print(f"  gripper -> {e['value'] * 100:.0f} % closed at {e['t']:.1f} s (seen in the gripper position)")
    rec = {
        "task": task, "recorded": datetime.now().isoformat(timespec="seconds"), "mode": mode,
        "arm": {"ip": arm.ip, "product": arm.product(), "n_joints": arm.n_joints},
        "rate_hz": rate, "units": {"q": "deg (0-360, as the arm reports)", "pose": "m and deg",
                                   "gripper": "% closed"},
        "t": [round(s[0], 4) for s in samples], "q": [[round(v, 3) for v in s[1]] for s in samples],
        "pose": [s[2] for s in samples],
        "gripper": [s[3] for s in samples] if g0 is not None else [],
        "gripper_current": [s[4] for s in samples] if g0 is not None else [],
        "gripper_start": None if g0 is None else round(g0 / 100.0, 3),
        "gripper_events": events,
    }
    path = save_task(rec)
    dur = rec["t"][-1]
    print(f"\nsaved {path}  ({len(samples)} samples over {dur:.1f} s = {len(samples) / max(dur, 1e-6):.0f} Hz, "
          f"{len(events)} gripper commands)")
    try:
        plan = plan_trajectory(rec)
        print(f"replay: {plan['duration_s']:.1f} s of motion in "
              f"{sum(len(s['waypoints']) for s in plan['segments'])} waypoints")
    except ValueError as e:
        print(f"WARNING: {e}; record it again")
        return
    print(f"next: ..\\.venv_robot\\Scripts\\python.exe robot_teach.py play {task} --speed 0.5")


def _cheb_deg(a, b) -> float:
    return max(abs(wrap180(x - y)) for x, y in zip(a, b))


def report_replay(task: str, rec: dict, track: list):
    """How far the gripper strayed from the demonstrated path during a replay (nearest point of the demonstration,
    so timing does not count), and save the replay to robot_tasks/replays/."""
    if not track:
        return
    if not rec.get("pose"):                         # imported key poses: no gripper positions; compare joints
        errs = [(min(_cheb_deg(qq, d) for d in rec["q"]), ts) for ts, qq, _ in track]
        worst = max(errs)
        srt = sorted(e[0] for e in errs)
        print(f"replay accuracy: the joints stayed within {worst[0]:.2f} deg of the planned path (95 % within "
              f"{srt[int(0.95 * (len(srt) - 1))]:.2f} deg); farthest {worst[1]:.1f} s into the replay")
        return
    demo = [p[:3] for p in rec["pose"]]
    order = sorted(range(len(demo)), key=lambda i: demo[i][0])
    xs = [demo[i][0] for i in order]
    errs, k = [], 0
    for ts, _, p in track:                          # exact nearest point of the demonstration:
        near = range(max(0, k - 50), min(len(demo), k + 400))
        k = min(near, key=lambda i: math.dist(p[:3], demo[i]))      # a first guess near the last match,
        r = math.dist(p[:3], demo[k])
        for i in order[bisect.bisect_left(xs, p[0] - r):bisect.bisect_right(xs, p[0] + r)]:
            d = math.dist(p[:3], demo[i])                            # then every point that could be closer
            if d < r:
                r, k = d, i
        errs.append((r * 1000.0, ts, rec["t"][k]))
    srt = sorted(e[0] for e in errs)
    worst = max(errs)
    print(f"replay accuracy: the gripper stayed within {worst[0]:.0f} mm of your demonstrated path "
          f"(95 % of the time within {srt[int(0.95 * (len(srt) - 1))]:.0f} mm, median {srt[len(srt) // 2]:.1f} mm); "
          f"farthest {worst[1]:.1f} s into the replay, near {worst[2]:.1f} s of your recording")
    out = TASK_DIR / "replays"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{task}_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps({"task": task, "recording": rec.get("recorded"), "t": [x[0] for x in track],
                                "q": [x[1] for x in track], "pose": [x[2] for x in track],
                                "error_mm": [round(e[0], 2) for e in errs],
                                "demo_t": [e[2] for e in errs]}), encoding="utf-8")
    print(f"saved {path}")


def cmd_play(arm: Arm, task: str, speed: float, from_home: bool):
    task = task_name(task)
    rec = load_task(task)
    if rec is None:
        raise SystemExit(f"{task} is not recorded yet (robot_teach.py record {task})")
    fast, accel = arm.fast_settings()
    plan = plan_trajectory(rec, speed=speed, fast=fast, accel=accel)
    n_wp = sum(len(s["waypoints"]) for s in plan["segments"])
    how = f"fast ({fast:.0f} deg/s, {accel:.0f} deg/s^2)" if fast else f"speed {speed}"
    recorded = plan_trajectory(rec)["duration_s"]
    print(f"{task}: {plan['duration_s']:.1f} s of motion {how} (as recorded: {recorded:.1f} s), {n_wp} waypoints, "
          f"{len(rec.get('gripper_events', []))} gripper commands"
          + (f", {plan['wait_s']:.1f} s of planned waits" if plan.get("wait_s") else ""))
    if plan["crossings"]:
        print(f"note: joint(s) {plan['crossings']} pass 0/360 deg; watch the first replay closely")
    home = load_home()
    if home is not None and len(home["joints"]) == len(plan["start"]):
        gap = max(abs(wrap180(a - b)) for a, b in zip(plan["start"], home["joints"]))
        if gap > 15:
            print(f"WARNING: this recording does not start at Home (a joint is {gap:.0f} deg away). The arm first "
                  "moves there on a path you did not demonstrate; watch it, or record again starting at Home.")
    route = ("Home -> " if from_home else "") + f"start pose -> {task} -> Home"
    if not confirm_motion(route + " (the arm checks the whole path first; if it refuses, nothing moves)"):
        return
    t0 = time.perf_counter()
    track, stop = [], threading.Event()

    def sampler():                                  # where the arm really goes, from the start pose until the end
        ts0 = time.perf_counter()
        while not stop.is_set():
            try:
                fb = arm.feedback()
                track.append((round(time.perf_counter() - ts0, 3), arm.joints(fb), arm.pose(fb)))
            except Exception:
                pass
            time.sleep(0.025)
    th = threading.Thread(target=sampler, name="replay-sampler", daemon=True)
    try:
        arm.play_task(rec, speed=speed, home_first=from_home, on_path=th.start)
    except RuntimeError as e:
        print(f"\nREPLAY STOPPED: {e}")
        print("if the arm stopped away from Home: ..\\.venv_robot\\Scripts\\python.exe robot_teach.py home")
        return
    finally:
        stop.set()
        if th.is_alive():
            th.join(1.0)
    report_replay(task, rec, track)
    arm.go_home()
    print(f"done in {time.perf_counter() - t0:.1f} s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("status", "sethome", "home", "record", "play", "gripper", "list"))
    ap.add_argument("arg", nargs="?", default=None, help="task name (record, play) or open/close (gripper)")
    ap.add_argument("--ip", default=DEFAULT_IP, help="the arm's address (default 192.168.1.10, or KINOVA_IP)")
    ap.add_argument("--user", default="admin")
    ap.add_argument("--password", default="admin")
    ap.add_argument("--home-action", default="Home", help="the Web App action that brings the arm home")
    ap.add_argument("--mode", choices=GUIDING + ("gamepad", "button"), default="cartesian",
                    help="record: how you move the arm (default cartesian hand guiding)")
    ap.add_argument("--rate", type=float, default=50.0, help="record: samples per second")
    ap.add_argument("--grip-step", type=float, default=1.0,
                    help="record: %% of the gripper's travel per press of c / o (Shift: ten times)")
    ap.add_argument("--speed", type=float, default=1.0, help="play: 0.5 = half the recorded speed")
    ap.add_argument("--no-home", action="store_true", help="play: start from where the arm is, not from Home")
    ap.add_argument("--fast", type=float, default=None, metavar="DEG_S",
                    help="play / home: re-time the path as fast as this peak joint speed allows (e.g. 40)")
    ap.add_argument("--accel", type=float, default=120.0, metavar="DEG_S2",
                    help="with --fast: joint acceleration (default 120)")
    ap.add_argument("--raise-limits", action="store_true",
                    help="with --fast: raise the arm's joint-trajectory soft limits to --fast / --accel for this "
                         "run (never above its hard limits); they are restored afterwards")
    a = ap.parse_args()

    if a.command == "list":
        return cmd_list()
    if a.command in ("record", "play") and not a.arg:
        raise SystemExit(f"which task?  robot_teach.py {a.command} Clock   (tasks: {', '.join(TASKS)})")
    grip_value = None
    if a.command == "gripper":
        try:
            grip_value = {"open": 0.0, "close": 1.0}.get(a.arg) if a.arg in ("open", "close") \
                else float(a.arg) / 100.0
        except (TypeError, ValueError):
            pass
        if grip_value is None or not 0.0 <= grip_value <= 1.0:
            raise SystemExit("robot_teach.py gripper open | close | <% closed, 0-100>")
    if not 0.1 <= a.grip_step <= 20:
        raise SystemExit("--grip-step is a % of the gripper's travel, between 0.1 and 20")
    if not 0.1 <= a.speed <= 1.5:
        raise SystemExit("--speed must be between 0.1 and 1.5 (for faster, use --fast)")
    if a.fast is not None and not 5 <= a.fast <= 80:
        raise SystemExit("--fast is a peak joint speed in deg/s, between 5 and 80 (this arm's hard limit: 80 for "
                         "joints 1-3, 70 for joints 4-6)")
    if not 10 <= a.accel <= 600:
        raise SystemExit("--accel must be between 10 and 600 deg/s^2")
    if a.raise_limits and not a.fast:
        raise SystemExit("--raise-limits goes with --fast")

    try:
        arm = Arm(a.ip, a.user, a.password, home=a.home_action)
    except ModuleNotFoundError as e:
        raise SystemExit(f"{e}: run this with ..\\.venv_robot\\Scripts\\python.exe")
    except Exception as e:
        raise SystemExit(f"cannot reach the arm at {a.ip}: {type(e).__name__}: {e}\n"
                         "  Is it on and plugged into Ethernet 2, and does Ethernet 2 have 192.168.1.11 / "
                         "255.255.255.0?  Check: Test-NetConnection 192.168.1.10 -Port 10000")
    arm.fast, arm.accel = a.fast, a.accel
    restore = None
    try:
        if a.raise_limits and a.command in ("play", "home"):
            restore = arm.raise_trajectory_limits(a.fast, a.accel)
        if a.command == "status":
            show_status(arm)
        elif a.command == "sethome":
            fb = arm.feedback()
            q = arm.joints(fb)
            path = save_home(q, arm.pose(fb), arm.ip)
            print("Home is now: " + "  ".join(f"q{j + 1} {v:7.2f}" for j, v in enumerate(q)) + "   (deg)")
            print(f"saved {path}; record, play and the experiment return here (the arm's Web App Home is unchanged)")
        elif a.command == "home":
            if confirm_motion("Home"):
                arm.go_home()
                print("at Home")
        elif a.command == "gripper":
            arm.gripper_to(grip_value)
            arm.wait_gripper()
            g = arm.gripper_pct(arm.feedback())
            print("no gripper found" if g is None else f"gripper {g:.1f} % closed (asked {grip_value * 100:.0f} %)")
        elif a.command == "record":
            cmd_record(arm, a.arg, a.rate, a.mode, a.grip_step / 100.0)
        elif a.command == "play":
            cmd_play(arm, a.arg, a.speed, not a.no_home)
    except KeyboardInterrupt:
        try:
            arm.stop()
            if a.command == "record" and a.mode in GUIDING:
                arm.set_admittance("disabled")
        except Exception:
            pass
        print("\nstopped (Ctrl+C)")
    finally:
        if restore is not None:
            restore()
        arm.close()


if __name__ == "__main__":
    main()
