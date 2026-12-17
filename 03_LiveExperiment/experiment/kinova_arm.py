"""kinova_arm.py -- the Kinova Gen3 through the Kortex API: connection, state, Home, gripper, hand guiding
(admittance), and the recorded task trajectories that robot_teach.py records and robot_server.py replays.

Runs in ..\\.venv_robot (kortex_api 2.6 needs protobuf 3; setup_robot_env.ps1 makes it).
The arm's address is 192.168.1.10 unless --ip or the KINOVA_IP environment variable says otherwise.

A recorded task is robot_tasks/<Task>.json:
  t               seconds from the start of the recording
  q               joint angles in degrees, as the arm reports them (0-360)
  gripper         gripper position in % closed (0-100), when a gripper is fitted
  pose            tool pose x, y, z (m), theta_x, theta_y, theta_z (deg), for reference
  gripper_start   gripper command (0 open .. 1 closed) at the start of the recording
  gripper_events  [{"t": s, "value": 0..1}]: open/close commands given during the recording
A replay goes: gripper to its start value -> start pose (slowly) -> the recorded path as angular waypoints,
split at the gripper commands. robot_server.py then sends the arm Home.

Home is the pose saved with robot_teach.py sethome (robot_tasks/_home.json); without that file it is the arm's
Web App action "Home". Saving our own pose leaves the arm's built-in Home unchanged for other users.
"""
from __future__ import annotations

import bisect
import csv
import json
import math
import os
import threading
import time
from datetime import datetime
from pathlib import Path

# kortex_api's generated protobuf code is from protoc 3.5: the pure-Python protobuf runtime reads it
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

TASKS = ("Clock", "Bottle", "Fan", "Plant", "Wave")
TASK_DIR = Path(__file__).resolve().parent / "robot_tasks"
DEFAULT_IP = os.environ.get("KINOVA_IP", "192.168.1.10")
WAYPOINTS_PER_CALL = 200         # longer parts are sent in chunks (the arm stops briefly between chunks). The arm
                                 # validated 400 in 1.5 s and timed out at 800 (2026-10-16); 200 take 0.2 s


# ---------------------------------------------------------------------------- recorded tasks
def wrap180(d: float) -> float:
    """Signed shortest difference between two angles, in degrees."""
    return (d + 180.0) % 360.0 - 180.0


def _moved(a, b, thr: float) -> bool:
    return max(abs(wrap180(x - y)) for x, y in zip(a, b)) > thr


def task_file(task: str):
    """The recording of a task (case-insensitive), or None. Files starting with _ are not tasks."""
    if TASK_DIR.exists():
        for p in TASK_DIR.glob("*.json"):
            if p.stem.lower() == task.lower() and not p.stem.startswith("_"):
                return p
    return None


def home_file() -> Path:
    """The experiment's Home pose (robot_teach.py sethome). Without it, Home is the Web App action 'Home'."""
    return TASK_DIR / "_home.json"


def load_home():
    p = home_file()
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def save_home(joints, pose, ip: str) -> Path:
    """Save joint angles as the experiment's Home; an earlier one moves to robot_tasks/old/."""
    TASK_DIR.mkdir(parents=True, exist_ok=True)
    p = home_file()
    if p.exists():
        (TASK_DIR / "old").mkdir(exist_ok=True)
        stamp = datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y%m%d_%H%M%S")
        p.replace(TASK_DIR / "old" / f"_home_{stamp}.json")
    p.write_text(json.dumps({"joints": [round(v, 3) for v in joints], "pose": pose, "arm": ip,
                             "saved": datetime.now().isoformat(timespec="seconds")}), encoding="utf-8")
    return p


def load_task(task: str):
    p = task_file(task)
    return None if p is None else json.loads(p.read_text(encoding="utf-8"))


def save_task(rec: dict) -> Path:
    """Write robot_tasks/<Task>.json (+ .csv); an earlier recording of the task moves to robot_tasks/old/."""
    TASK_DIR.mkdir(parents=True, exist_ok=True)
    old = task_file(rec["task"])
    if old is not None:
        (TASK_DIR / "old").mkdir(exist_ok=True)
        stamp = datetime.fromtimestamp(old.stat().st_mtime).strftime("%Y%m%d_%H%M%S")
        old.replace(TASK_DIR / "old" / f"{old.stem}_{stamp}.json")
        old_csv = old.with_suffix(".csv")
        if old_csv.exists():
            old_csv.replace(TASK_DIR / "old" / f"{old.stem}_{stamp}.csv")
    p = TASK_DIR / f"{rec['task']}.json"
    p.write_text(json.dumps(rec), encoding="utf-8")
    n = len(rec["q"][0]) if rec["q"] else 0
    with open(p.with_suffix(".csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t"] + [f"q{j + 1}_deg" for j in range(n)] + ["gripper_pct", "x_m", "y_m", "z_m",
                                                                    "theta_x_deg", "theta_y_deg", "theta_z_deg"])
        for k, t in enumerate(rec["t"]):
            g = rec["gripper"][k] if rec.get("gripper") else ""
            w.writerow([round(t, 4)] + [round(v, 3) for v in rec["q"][k]] + [g]
                       + (list(rec["pose"][k]) if rec.get("pose") else []))
    return p


def gripper_events_from_trace(t, g, thr: float = 1.5, settle_s: float = 0.3) -> list:
    """Gripper moves seen in the recorded gripper position (% closed), e.g. made with the gamepad: every move of more
    than thr % that then settles (within 0.5 % for settle_s) becomes one event at the time the move began, with the
    position where it settled (0..1). A full open or close therefore replays as 0 or 1."""
    ev, n = [], len(g)
    if n < 2:
        return ev
    level, i = g[0], 1
    while i < n:
        if abs(g[i] - level) <= thr:
            i += 1
            continue
        j = i                                       # the move began where the position left its level
        while j > 0 and abs(g[j - 1] - level) > 0.4:    # (0.4 % = one step of the gripper's position reading)
            j -= 1
        k = m = i                                   # it ended when the position stays within 0.5 % for settle_s
        while k < n - 1:
            m = k
            while m < n - 1 and abs(g[m + 1] - g[k]) < 0.5:
                m += 1
            if t[m] - t[k] >= settle_s or m == n - 1:
                break
            k = m + 1
        rest = sorted(g[k:m + 1])[(m - k) // 2]     # where it came to rest: the median of the still stretch
        ev.append({"t": round(t[j], 3), "value": round(min(max(rest / 100.0, 0.0), 1.0), 3), "source": "trace"})
        level, i = rest, m + 1
    return ev


def merge_gripper_events(keyed: list, trace: list, window_s: float = 1.5) -> list:
    """Key presses, plus the gripper moves of the trace that no key press explains."""
    extra = [e for e in trace if all(abs(e["t"] - k["t"]) > window_s for k in keyed)]
    return sorted(keyed + extra, key=lambda e: e["t"])


LIMIT_MARGIN_DEG = 0.3          # stay this far inside a joint limit the arm reports
MAX_OVERSHOOT_DEG = 5.0         # a recording further past a limit is refused, not bent


def clamp_joint(wps, j: int, lo: float, hi: float, margin: float = LIMIT_MARGIN_DEG):
    """Hold joint j of every waypoint inside [lo, hi] (signed degrees, as the arm checks its limits).
    Hand guiding can push a joint slightly past the limit the planner accepts. Returns (waypoints, largest change)."""
    out, worst = [], 0.0
    for angles, dur in wps:
        a = list(angles)
        s = wrap180(a[j])
        c = min(max(s, lo + margin), hi - margin)
        if c != s:
            worst = max(worst, abs(c - s))
            a[j] = c % 360.0
        out.append((a, dur))
    return out, worst


def _cheb(a, b) -> float:
    """The largest joint move between two poses (deg): what limits how fast the step can be made."""
    return max(abs(wrap180(x - y)) for x, y in zip(a, b))


def trapezoid_times(dists, vmax: float, amax: float):
    """Times (s) at which a move that starts and ends at rest reaches each cumulative distance, with peak speed vmax
    and acceleration amax (the fastest profile under those limits)."""
    L = sum(dists)
    if L <= 0:
        return [0.0 for _ in dists]
    s_a = vmax * vmax / (2 * amax)
    if L >= 2 * s_a:
        v, t_a = vmax, vmax / amax
    else:                                           # too short to reach vmax: accelerate, then brake
        v = (L * amax) ** 0.5
        t_a, s_a = v / amax, L / 2
    T = 2 * t_a + (L - 2 * s_a) / v
    out, s = [], 0.0
    for d in dists:
        s = min(s + d, L)
        if s <= s_a:
            out.append((2 * s / amax) ** 0.5)
        elif s <= L - s_a:
            out.append(t_a + (s - s_a) / v)
        else:
            out.append(T - (2 * max(L - s, 0.0) / amax) ** 0.5)
    return out


def _even_time_resample(path, vmax: float, amax: float, dt: float = 0.1):
    """Waypoints dt seconds apart along a joint-space path (path[0] = where the arm is), moving from rest to rest as
    fast as vmax / amax allow (trapezoid in the largest-joint distance). Returns [(angles, dt), ...]."""
    cum = [0.0]
    for x, y in zip(path[:-1], path[1:]):
        cum.append(cum[-1] + _cheb(x, y))
    L = cum[-1]
    if L <= 0:
        return []
    s_a = vmax * vmax / (2 * amax)
    if L >= 2 * s_a:
        v, t_a = vmax, vmax / amax
    else:
        v = (L * amax) ** 0.5
        t_a, s_a = v / amax, L / 2
    T = 2 * t_a + (L - 2 * s_a) / v
    n = max(1, int(math.ceil(T / dt - 1e-9)))
    out, last = [], 0.0
    for k in range(1, n + 1):
        tau = min(k * dt, T)
        if tau <= t_a:
            s = 0.5 * amax * tau * tau
        elif tau <= T - t_a:
            s = s_a + v * (tau - t_a)
        else:
            s = L - 0.5 * amax * (T - tau) ** 2
        s = min(max(s, 0.0), L)
        i = min(bisect.bisect_right(cum, s), len(cum) - 1)          # path[i-1] .. path[i] holds arc length s
        a, b = path[i - 1], path[i]
        f = (s - cum[i - 1]) / (cum[i] - cum[i - 1]) if cum[i] > cum[i - 1] else 1.0
        out.append(([(x + f * wrap180(y - x)) % 360.0 for x, y in zip(a, b)], round(tau - last, 4)))
        last = tau
    out[-1] = (list(path[-1]), out[-1][1])                          # end exactly on the last pose
    return [(w, d) for w, d in out if d > 1e-4]


def _deviation(t, q, lo: int, hi: int, i: int) -> float:
    """How far (deg, worst joint) sample i is from the straight joint-space move lo -> hi at the same time."""
    f = (t[i] - t[lo]) / (t[hi] - t[lo]) if t[hi] > t[lo] else 0.0
    return max(abs(wrap180(q[i][j] - (q[lo][j] + f * wrap180(q[hi][j] - q[lo][j])))) for j in range(len(q[i])))


def select_waypoints(t, q, lo: int, hi: int, tol_deg: float, max_gap_s: float) -> list:
    """Samples in (lo, hi] to keep as waypoints: between two kept samples the arm moves (about) straight in joint
    space, so a sample is kept wherever that straight move would pass more than tol_deg from the recording
    (Douglas-Peucker in joint space and time), and at least every max_gap_s."""
    keep, stack = {hi}, [(lo, hi)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        worst, wi = 0.0, None
        for i in range(a + 1, b):
            d = _deviation(t, q, a, b, i)
            if d > worst:
                worst, wi = d, i
        if worst > tol_deg or t[b] - t[a] > max_gap_s:
            if worst <= tol_deg:
                wi = (a + b) // 2
            keep.add(wi)
            stack += [(a, wi), (wi, b)]
    return sorted(keep)


PRECISE_TASKS = ("Fan",)         # replayed with precise waypoints; a recording can also say "precise": true/false


def is_precise(rec: dict) -> bool:
    return bool(rec.get("precise", rec.get("task") in PRECISE_TASKS))


def plan_trajectory(rec: dict, speed: float = 1.0, wp_dt: float = 0.4, still_deg: float = 0.5,
                    min_step_deg: float = 0.2, fast: float | None = None, accel: float = 120.0,
                    tol_deg: float = 0.25, max_gap_s: float = 1.0) -> dict:
    """Turn a recording into a replay plan.

    - The idle time before the first and after the last movement is cut (every joint within still_deg of the
      first / last pose). Gripper commands given in it still run, at the start or at the end.
    - Waypoints, standard tasks: one every wp_dt seconds of the recording (fast mode: every few degrees of motion).
      Precise tasks (PRECISE_TASKS, e.g. Fan): the recording to within tol_deg on every joint (about 2 mm at the
      gripper for 0.25 deg), many where the path bends or makes fine corrections (select_waypoints).
      Steps smaller than min_step_deg on every joint are dropped, so pauses are not replayed.
    - Recorded timing (fast=None): durations as recorded, divided by speed (0.5 = half speed).
    - Fast (fast = peak joint speed, deg/s): the same path, re-timed as fast as fast / accel allow; each part
      between gripper moves accelerates from rest and brakes to rest, so slow stretches of the demonstration are no
      longer slow. speed is ignored.
    Returns {"start": angles, "pre": [gripper values],
             "segments": [{"waypoints": [(angles, s)], "gripper": v, "wait_s": s held still after the part}],
             "duration_s": total motion, "crossings": [joints whose recorded path crosses 0/360 deg], "precise": bool,
             "wait_s": total of the planned waits (stops with "wait_s")}.
    """
    precise = is_precise(rec)
    min_dur = 0.02 if precise else (0.1 if fast else 0.15)
    t, q = rec["t"], rec["q"]
    n = len(t)
    if n < 2:
        raise ValueError("the recording has fewer than 2 samples")
    i0 = next((i for i in range(n) if _moved(q[i], q[0], still_deg)), None)
    if i0 is None:
        raise ValueError("the arm did not move during the recording")
    i1 = next(i for i in range(n - 1, -1, -1) if _moved(q[i], q[-1], still_deg))
    i0, i1 = max(0, i0 - 1), min(n - 1, i1 + 1)

    cuts = []                                   # (sample index, gripper value or None, wait s), in time order
    for e in sorted(rec.get("gripper_events", []), key=lambda e: e["t"]):
        k = min(max(bisect.bisect_left(t, e["t"]), i0), i1)
        cuts.append((k, float(e["value"]), 0.0))
    for st in rec.get("stops", []):             # full stops (e.g. imported key poses): the arm comes to rest there;
        ts, wait = (st, 0.0) if isinstance(st, (int, float)) else (st["t"], float(st.get("wait_s", 0.0)))
        k = min(max(bisect.bisect_left(t, ts), i0), i1)     # {"t": s, "wait_s": s} also waits there (pauses in a
        if i0 < k < i1:                                     # recording are not replayed; this one is)
            cuts.append((k, None, wait))
    cuts.sort(key=lambda c: (c[0], c[1] is not None))
    pre = [c[1] for c in cuts if c[0] <= i0 and c[1] is not None]
    cuts = [c for c in cuts if c[0] > i0]

    if precise:                                     # the recording to within tol_deg, split at the gripper moves
        kept, a = [], i0
        for b in sorted({c[0] for c in cuts} | {i1}):
            if b > a:
                kept += select_waypoints(t, q, a, b, tol_deg, max_gap_s)
                a = b
    else:                                           # every wp_dt s (fast: every few degrees), plus the cuts
        kept, last_t, last_q = [], t[i0], q[i0]
        step_deg = max(3.0, (fast or 0.0) * 0.1)
        cut_at = {c[0] for c in cuts}
        for i in range(i0 + 1, i1 + 1):
            due = (_cheb(q[i], last_q) >= step_deg) if fast else (t[i] - last_t >= wp_dt)
            if due or i == i1 or i in cut_at:
                kept.append(i)
                last_t = t[i]
                if _moved(q[i], last_q, min_step_deg):
                    last_q = q[i]

    segments, cur = [], []
    last_t, last_q = t[i0], q[i0]
    c = 0
    for i in kept:
        if _moved(q[i], last_q, min_step_deg):
            cur.append((list(q[i]), max((t[i] - last_t) / speed, min_dur)))
            last_q = q[i]
        last_t = t[i]                               # a step without motion (a pause) does not count
        while c < len(cuts) and cuts[c][0] == i:
            segments.append({"waypoints": cur, "gripper": cuts[c][1], "wait_s": cuts[c][2]})
            cur = []
            c += 1
    segments.append({"waypoints": cur, "gripper": None, "wait_s": 0.0})

    if fast:                                        # re-time every part: rest -> as fast as allowed -> rest,
        prev = q[i0]                                # sampled at EVEN time steps (uneven steps make the arm's
        for seg in segments:                        # planner overshoot between waypoints)
            pts = [w for w, _ in seg["waypoints"]]
            if not pts:
                continue
            seg["waypoints"] = _even_time_resample([prev] + pts, fast, accel, dt=0.1)
            prev = pts[-1]

    crossings = sorted({j + 1 for k in range(i0, i1) for j in range(len(q[k]))
                        if abs(q[k + 1][j] - q[k][j]) > 180.0})
    total = sum(d for s in segments for _, d in s["waypoints"])
    return {"start": list(q[i0]), "pre": pre, "segments": segments, "duration_s": total, "crossings": crossings,
            "precise": precise, "wait_s": sum(s["wait_s"] for s in segments)}


# ---------------------------------------------------------------------------- the arm
class Arm:
    """The Kinova Gen3 through the Kortex API (TCP, port 10000)."""

    def __init__(self, ip: str = DEFAULT_IP, user: str = "admin", password: str = "admin", home: str = "Home",
                 timeout_s: float = 120.0):
        from kortex_api.RouterClient import RouterClient
        from kortex_api.SessionManager import SessionManager
        from kortex_api.TCPTransport import TCPTransport
        from kortex_api.autogen.client_stubs.BaseClientRpc import BaseClient
        from kortex_api.autogen.client_stubs.BaseCyclicClientRpc import BaseCyclicClient
        from kortex_api.autogen.messages import Base_pb2, Common_pb2, Session_pb2
        self.B, self.Common = Base_pb2, Common_pb2
        self.home, self.timeout_s, self.ip = home, timeout_s, ip
        self.speed = 1.0                                  # replay speed of recorded tasks (recorded timing)
        self.fast, self.accel = None, 120.0               # fast mode: peak joint speed (deg/s), acceleration
        self.transport = TCPTransport()
        self.router = RouterClient(self.transport, lambda e: print(f"[arm] router error: {e}", flush=True))
        self.transport.connect(ip, 10000)
        info = Session_pb2.CreateSessionInfo()
        info.username, info.password = user, password
        info.session_inactivity_timeout = 60000          # ms; the session manager sends keep-alives
        info.connection_inactivity_timeout = 2000        # ms
        self.sessions = SessionManager(self.router)
        self.sessions.CreateSession(info)
        self.base = BaseClient(self.router)
        self.cyclic = BaseCyclicClient(self.router)
        try:
            self.base.ClearFaults()
        except Exception as e:                          # nothing to clear, or not allowed: report and go on
            print(f"[arm] ClearFaults: {e}", flush=True)
        mode = Base_pb2.ServoingModeInformation()
        mode.servoing_mode = Base_pb2.SINGLE_LEVEL_SERVOING
        self.base.SetServoingMode(mode)
        self.n_joints = self.base.GetActuatorCount().count
        self.traj_vmax, self.traj_amax = self.trajectory_limits()

    def trajectory_limits(self):
        """The arm's current soft limits for joint trajectories: (lowest joint speed deg/s, lowest joint
        acceleration deg/s^2). The arm refuses replays above them (2026-10-16: 25 and 51.6)."""
        try:
            from kortex_api.autogen.client_stubs.ControlConfigClientRpc import ControlConfigClient
            from kortex_api.autogen.messages import ControlConfig_pb2 as CC
            mode = CC.ControlModeInformation()
            mode.control_mode = CC.ANGULAR_TRAJECTORY
            lim = ControlConfigClient(self.router).GetKinematicSoftLimits(mode)
            return min(lim.joint_speed_limits), min(lim.joint_acceleration_limits)
        except Exception as e:
            print(f"[arm] could not read the trajectory limits ({e}); assuming 25 deg/s, 50 deg/s^2", flush=True)
            return 25.0, 50.0

    # ---------------------------------------------------------------- reading
    def feedback(self):
        return self.cyclic.RefreshFeedback()

    def joints(self, fb=None):
        fb = fb or self.feedback()
        return [a.position for a in fb.actuators][: self.n_joints]

    @staticmethod
    def gripper_pct(fb):
        """Gripper position in % closed, or None without a gripper."""
        motors = fb.interconnect.gripper_feedback.motor
        return float(motors[0].position) if len(motors) else None

    @staticmethod
    def gripper_current(fb):
        """Gripper motor current (A), or None: high while the fingers press on an object."""
        motors = fb.interconnect.gripper_feedback.motor
        return round(float(motors[0].current_motor), 4) if len(motors) else None

    @staticmethod
    def pose(fb):
        b = fb.base
        return [round(v, 5) for v in (b.tool_pose_x, b.tool_pose_y, b.tool_pose_z,
                                      b.tool_pose_theta_x, b.tool_pose_theta_y, b.tool_pose_theta_z)]

    def state(self) -> str:
        return self.Common.ArmState.Name(self.base.GetArmState().active_state)

    def product(self) -> str:
        try:
            p = self.base.GetProductConfiguration()
            return f"{p.degree_of_freedom} DOF"
        except Exception:
            return f"{self.n_joints} actuators"

    # ---------------------------------------------------------------- what the Web App holds
    def catalog(self):
        seqs = {s.name: s.handle for s in self.base.ReadAllSequences().sequence_list}
        acts = {}
        for name in ("UNSPECIFIED_ACTION", "REACH_JOINT_ANGLES", "REACH_POSE", "EXECUTE_WAYPOINT_LIST"):
            kind = getattr(self.B, name, None)
            if kind is None:
                continue
            req = self.B.RequestedActionType()
            req.action_type = kind
            try:
                for a in self.base.ReadAllActions(req).action_list:
                    acts.setdefault(a.name, a.handle)
            except Exception:
                continue
        return seqs, acts

    def home_source(self) -> str:
        h = load_home()
        if h is not None and len(h["joints"]) == self.n_joints:
            return f"saved pose of {h['saved']} ({home_file().name})"
        return f"Web App action {self.home!r}"

    def describe(self) -> str:
        seqs, acts = self.catalog()
        web = {k.lower() for k in list(seqs) + list(acts)}
        recorded = [t for t in TASKS if task_file(t) is not None]
        from_web = [t for t in TASKS if t not in recorded and t.lower() in web]
        missing = [t for t in TASKS if t not in recorded and t not in from_web]
        if load_home() is None and self.home.lower() not in web:
            missing.append(f"{self.home} (Web App action)")
        return (f"arm {self.ip} ({self.product()}, {self.state()}): Home = {self.home_source()}; "
                f"recorded {', '.join(recorded) or 'none'}"
                + (f"; Web App {', '.join(from_web)}" if from_web else "")
                + (f"; MISSING {', '.join(missing)}" if missing else "; all five tasks and Home found"))

    # ---------------------------------------------------------------- moving
    def _wait(self, subscribe, start, finished):
        done, out = threading.Event(), {}

        def cb(n):
            r = finished(n)
            if r is not None:
                out["ok"], out["why"] = r
                done.set()
        handle = subscribe(cb, self.B.NotificationOptions())
        try:
            start()
            deadline = time.monotonic() + self.timeout_s
            while not done.wait(0.2):           # short waits: on Windows, Ctrl+C reaches Python only between them
                if time.monotonic() > deadline:
                    raise RuntimeError(f"no end notification within {self.timeout_s:.0f} s")
        finally:
            self.base.Unsubscribe(handle)
        if not out.get("ok"):
            raise RuntimeError(out.get("why") or "aborted")

    def _action_end(self, n):
        if n.action_event == self.B.ACTION_END:
            return True, ""
        if n.action_event == self.B.ACTION_ABORT:
            return False, f"action aborted ({n.abort_details})"
        return None

    def play_sequence(self, handle):
        B = self.B
        self._wait(self.base.OnNotificationSequenceInfoTopic, lambda: self.base.PlaySequence(handle),
                   lambda n: (True, "") if n.event_identifier == B.SEQUENCE_COMPLETED else
                   (False, f"sequence aborted ({n.abort_details})") if n.event_identifier == B.SEQUENCE_ABORTED
                   else None)

    def run_action(self, handle):
        self._wait(self.base.OnNotificationActionTopic, lambda: self.base.ExecuteActionFromReference(handle),
                   self._action_end)

    def run_named(self, name: str):
        seqs, acts = self.catalog()
        for table, run in ((seqs, self.play_sequence), (acts, self.run_action)):
            for k, h in table.items():
                if k.lower() == name.lower():
                    return run(h)
        raise RuntimeError(f"the arm has no sequence or action named {name!r} (see robot_server.py --list)")

    def go_home(self, speed_deg_s: float | None = None):
        """To the saved Home pose (robot_teach.py sethome), else the Web App action 'Home'. In fast mode (self.fast)
        at the fast speed, otherwise at 20 deg/s."""
        h = load_home()
        if h is not None and len(h["joints"]) == self.n_joints:
            self.reach_joints(h["joints"], speed_deg_s)
        else:
            self.run_named(self.home)

    def reach_joints(self, angles, speed_deg_s: float | None = None):
        """Move to joint angles, no joint faster than about speed_deg_s on the shortest way (default: the fast speed
        in fast mode, else 20 deg/s)."""
        fast = getattr(self, "fast", None)
        speed_deg_s = speed_deg_s or fast or 20.0
        here = self.joints()
        far = max(abs(wrap180(a - b)) for a, b in zip(angles, here))
        if far < 0.5:
            return
        accel = getattr(self, "accel", 120.0)
        duration = (max(0.8, far / speed_deg_s + speed_deg_s / accel) if fast else max(2.0, far / speed_deg_s))
        action = self.B.Action()
        action.name = "reach start pose"
        rja = action.reach_joint_angles
        for j, v in enumerate(angles):
            ja = rja.joint_angles.joint_angles.add()
            ja.joint_identifier = j
            ja.value = float(v)
        rja.constraint.type = self.B.JOINT_CONSTRAINT_DURATION
        rja.constraint.value = duration
        self._wait(self.base.OnNotificationActionTopic, lambda: self.base.ExecuteAction(action), self._action_end)

    def _waypoint_list(self, wps):
        wl = self.B.WaypointList()
        wl.duration = 0.0
        wl.use_optimal_blending = False
        for k, (angles, dur) in enumerate(wps):
            w = wl.waypoints.add()
            w.name = f"wp{k}"
            w.angular_waypoint.angles.extend([float(a) for a in angles])
            w.angular_waypoint.duration = float(dur)
        return wl

    def check_waypoints(self, wps, log=print, probe: bool = False):
        """Have the arm validate an angular-waypoint trajectory [(angles, seconds from the previous waypoint), ...];
        returns the waypoints, with any joint that the recording takes slightly past its limit (hand guiding allows
        that) held at the limit. Anything else the arm rejects raises.
        probe=True checks a later part before the arm is at its start: the move to the first waypoint is given 30 s,
        so only the part itself is judged."""
        return self._validated(wps, log, probe)[1]

    def run_waypoints(self, wps, log=print):
        """Validate (see check_waypoints) and execute one angular-waypoint trajectory."""
        wl, _ = self._validated(wps, log, probe=False)
        self._wait(self.base.OnNotificationActionTopic, lambda: self.base.ExecuteWaypointTrajectory(wl),
                   self._action_end)

    def _validated(self, wps, log, probe):
        """-> (the WaypointList that passed, the waypoints after the fixes below).
        Fixed automatically, each time the arm says what it allows:
          a joint slightly past its position limit  -> held at the limit (up to MAX_OVERSHOOT_DEG); if the arm's
                                                       path between the held waypoints still crosses it (the arm
                                                       curves past a turning point), held further inside, by as
                                                       much as the arm reports
          a joint too fast / accelerating too hard  -> this part slowed down just enough
        Anything else raises before the arm moves."""
        B = self.B
        bad_pos = B.TRAJECTORY_ERROR_TYPE_INVALID_JOINT_POSITION
        too_fast = {B.TRAJECTORY_ERROR_TYPE_INVALID_JOINT_SPEED, B.TRAJECTORY_ERROR_TYPE_LARGE_SPEED,
                    B.TRAJECTORY_ERROR_TYPE_INVALID_SPEED}
        too_hard = {B.TRAJECTORY_ERROR_TYPE_INVALID_JOINT_ACCELERATION, B.TRAJECTORY_ERROR_TYPE_INVALID_ACCELERATION}
        slowed = 1.0
        recorded = [list(a) for a, _ in wps]        # to measure how far the holds bend the recording
        margin = {}                                 # joint -> how far inside its limit the waypoints are held
        for attempt in range(8):
            sent = [(wps[0][0], max(wps[0][1], 30.0))] + list(wps[1:]) if probe else wps
            wl = self._waypoint_list(sent)
            errs = list(self.base.ValidateWaypointList(wl).trajectory_error_report.trajectory_error_elements)
            if not errs:
                if slowed > 1.0:
                    log(f"[arm] the arm's speed limits made this part {slowed:.2f} x slower")
                return wl, wps
            fixable, extra, stretch = attempt < 7, "", 1.0
            timing = any(e.error_type in too_fast | too_hard for e in errs)
            for e in errs:
                if not fixable:
                    break
                if e.error_type == bad_pos and timing:
                    continue                        # a part timed too fast can overshoot: fix the timing first
                if e.error_type == bad_pos:
                    j = int(e.index)
                    if not 0 <= j < len(wps[0][0]):
                        fixable = False
                        break
                    m = margin.get(j, LIMIT_MARGIN_DEG)
                    held, worst = clamp_joint(wps, j, e.min_value, e.max_value, m)
                    between = worst == 0.0          # every waypoint is inside: the arm's path between them is not
                    if between:                     # hold them deeper inside: as far as the closest one is now,
                        v = wrap180(e.error_value)  # plus what the arm reports past the limit, plus the margin
                        inside = min(min(wrap180(a[j]) - e.min_value, e.max_value - wrap180(a[j])) for a, _ in wps)
                        m = inside + max(e.min_value - v, v - e.max_value, 0.0) + LIMIT_MARGIN_DEG
                        held, worst = clamp_joint(wps, j, e.min_value, e.max_value, m)
                    bent = max(abs(wrap180(a[j] - r[j])) for (a, _), r in zip(held, recorded))
                    if worst == 0.0 or bent > MAX_OVERSHOOT_DEG:
                        fixable = False
                        extra = f" (the recording takes joint {j + 1} up to {bent:.0f} deg past it)" if bent else ""
                        break
                    wps, margin[j] = held, m
                    if between:
                        log(f"[arm] joint {j + 1}: the arm's path between the waypoints still reaches "
                            f"{wrap180(e.error_value):.1f} deg: held {m:.1f} deg inside the limit "
                            f"(the recording bent by up to {bent:.1f} deg)")
                    else:
                        log(f"[arm] joint {j + 1} goes {worst:.1f} deg past its limit "
                            f"({e.min_value:.1f}..{e.max_value:.1f} deg) in the recording: held at the limit")
                elif e.error_type in too_fast | too_hard and e.max_value > 0 and e.error_value > e.max_value:
                    r = e.error_value / e.max_value
                    stretch = max(stretch, (r ** 0.5 if e.error_type in too_hard else r) * 1.05)
                    if attempt == 0:
                        what = "speed" if e.error_type in too_fast else "acceleration"
                        log(f"[arm] joint {int(e.index) + 1} {what} {e.error_value:.0f} > allowed {e.max_value:.0f}"
                            f" (deg/s{'' if what == 'speed' else '^2'}): slowing this part")
                else:
                    fixable = False
            if fixable and stretch > 1.0:
                wps = [(a, d * stretch) for a, d in wps]
                slowed *= stretch
            if not fixable:
                why = "; ".join(f"{B.TrajectoryErrorType.Name(e.error_type)} (joint {int(e.index) + 1}, value "
                                f"{(wrap180(e.error_value) if e.error_type == bad_pos else e.error_value):.1f}, "
                                f"allowed {e.min_value:.1f}..{e.max_value:.1f})" for e in errs[:3])
                hint = ("record the task again, keeping that joint away from its limit"
                        if any(e.error_type == bad_pos for e in errs) else "try a lower --speed or --fast")
                raise RuntimeError(f"the arm rejected the trajectory: {why}{extra}; {hint}")
        raise RuntimeError("unreachable")

    def gripper_to(self, value: float) -> bool:
        """0 = open, 1 = closed. False if the arm has no gripper (or refused)."""
        cmd = self.B.GripperCommand()
        cmd.mode = self.B.GRIPPER_POSITION
        f = cmd.gripper.finger.add()
        f.finger_identifier = 1
        f.value = float(min(max(value, 0.0), 1.0))
        try:
            self.base.SendGripperCommand(cmd)
            return True
        except Exception as e:
            print(f"[arm] gripper command failed: {e}", flush=True)
            return False

    def wait_gripper(self, timeout_s: float = 3.0):
        """Until the gripper stops moving (it stops on an object before reaching the target)."""
        t0, last, still = time.perf_counter(), None, 0
        time.sleep(0.15)
        while time.perf_counter() - t0 < timeout_s:
            g = self.gripper_pct(self.feedback())
            if g is None:
                return
            still = still + 1 if last is not None and abs(g - last) < 0.3 else 0
            if still >= 3:
                return
            last = g
            time.sleep(0.1)

    def fast_settings(self, log=None):
        """(peak joint speed, acceleration) for fast mode, kept within the arm's trajectory limits (which the arm
        enforces; --raise-limits lifts them); (None, accel) when fast mode is off."""
        fast, accel = getattr(self, "fast", None), getattr(self, "accel", 120.0)
        if not fast:
            return None, accel
        vmax, amax = getattr(self, "traj_vmax", fast), getattr(self, "traj_amax", accel)
        f, a = min(fast, vmax * 0.97), min(accel, amax * 0.97)
        if log and (f < fast or a < accel):
            log(f"[arm] fast mode within the arm's trajectory limits: {f:.0f} deg/s, {a:.0f} deg/s^2 "
                f"(asked {fast:.0f}, {accel:.0f}; --raise-limits lifts the limits)")
        return f, a

    def play_task(self, rec: dict, speed: float = 1.0, log=print, home_first: bool = False, on_path=None):
        """Replay a recording: (Home,) gripper start value, start pose, then the recorded path. Every part of the
        path is validated by the arm BEFORE the arm moves, so a replay never stops half way on a rejected part.
        Fast mode (self.fast = peak joint speed, deg/s; self.accel) re-times the path; see plan_trajectory."""
        fast, accel = self.fast_settings(log)
        plan = plan_trajectory(rec, speed=speed, fast=fast, accel=accel)
        if plan["crossings"]:
            log(f"[arm] note: joint(s) {plan['crossings']} cross 0/360 deg in this recording")
        abort = self._abort_flag()
        abort.clear()
        steps = []                                  # ("path", waypoints) / ("gripper", value) / ("wait", s); all
        per_call = WAYPOINTS_PER_CALL if plan["precise"] else 50      # checked first; standard tasks: as tested
        for seg in plan["segments"]:
            wps = seg["waypoints"]
            for k in range(0, len(wps), per_call):
                steps.append(("path", self.check_waypoints(wps[k:k + per_call], log, probe=True)))
            if seg["gripper"] is not None:
                steps.append(("gripper", seg["gripper"]))
            if seg.get("wait_s"):
                steps.append(("wait", seg["wait_s"]))
        moving = sum(d for kind, x in steps if kind == "path" for _, d in x)
        log(f"[arm] path checked by the arm: {sum(1 for s in steps if s[0] == 'path')} part(s), "
            f"{moving:.1f} s of motion" + (f" (fast: {fast:.0f} deg/s, {accel:.0f} deg/s^2)" if fast else "")
            + (f"; precise waypoints ({sum(len(x) for k, x in steps if k == 'path')})" if plan["precise"] else "")
            + (f"; {plan['wait_s']:.1f} s of planned waits" if plan.get("wait_s") else ""))
        if home_first:
            self.go_home()
        if rec.get("gripper_start") is not None and rec.get("gripper"):
            self.gripper_to(rec["gripper_start"])
            self.wait_gripper()
        self.reach_joints(plan["start"])
        for v in plan["pre"]:
            self.gripper_to(v)
            self.wait_gripper()
        if on_path is not None:                     # e.g. robot_teach.py starts measuring the replay here
            on_path()
        for kind, x in steps:
            if abort.is_set():                      # stop() between steps (e.g. while the gripper moved)
                raise RuntimeError("stopped")
            if kind == "path":
                self.run_waypoints(x, log)
            elif kind == "gripper":
                self.gripper_to(x)
                self.wait_gripper()
            else:                                   # a planned wait: the arm holds still; stop() ends it
                end = time.perf_counter() + x
                while (left := end - time.perf_counter()) > 0:
                    if abort.wait(min(0.1, left)):  # short slices, so Ctrl+C works on Windows
                        raise RuntimeError("stopped")

    def execute(self, task: str):
        """A task of the experiment: the recorded trajectory if there is one, else the Web App sequence or action
        of that name; then Home."""
        rec = load_task(task)
        if rec is not None:
            self.play_task(rec, speed=self.speed)
        else:
            self.run_named(task)
        self.go_home()                              # the saved Home pose, else the Web App action

    # ---------------------------------------------------------------- speed limits
    def raise_trajectory_limits(self, speed: float, accel: float, log=print):
        """Raise the arm's soft limits for joint trajectories (ANGULAR_TRAJECTORY) to speed (deg/s) and accel
        (deg/s^2), never above its hard limits and never lower than they are. Returns a function that puts the
        previous values back; call it when done (robot_teach.py and robot_server.py do, also on Ctrl+C)."""
        from kortex_api.autogen.client_stubs.ControlConfigClientRpc import ControlConfigClient
        from kortex_api.autogen.messages import ControlConfig_pb2 as CC
        cc = ControlConfigClient(self.router)
        mode = CC.ControlModeInformation()
        mode.control_mode = CC.ANGULAR_TRAJECTORY
        old = cc.GetKinematicSoftLimits(mode)
        hard = cc.GetKinematicHardLimits()
        old_v, old_a = list(old.joint_speed_limits), list(old.joint_acceleration_limits)
        new_v = [max(o, min(speed, h)) for o, h in zip(old_v, hard.joint_speed_limits)]
        new_a = [max(o, min(accel, h)) for o, h in zip(old_a, hard.joint_acceleration_limits)]

        def put(v, a):
            s = CC.JointSpeedSoftLimits()
            s.control_mode = CC.ANGULAR_TRAJECTORY
            s.joint_speed_soft_limits.extend(v)
            cc.SetJointSpeedSoftLimits(s)
            x = CC.JointAccelerationSoftLimits()
            x.control_mode = CC.ANGULAR_TRAJECTORY
            x.joint_acceleration_soft_limits.extend(a)
            cc.SetJointAccelerationSoftLimits(x)

        put(new_v, new_a)
        self.traj_vmax, self.traj_amax = min(new_v), min(new_a)
        log(f"[arm] joint-trajectory limits raised for this run: speed {[round(v) for v in old_v]} -> "
            f"{[round(v) for v in new_v]} deg/s, acceleration {[round(v) for v in old_a]} -> "
            f"{[round(v) for v in new_a]} deg/s^2")

        def restore():
            try:
                put(old_v, old_a)
                self.traj_vmax, self.traj_amax = min(old_v), min(old_a)
                log("[arm] joint-trajectory limits restored")
            except Exception as e:
                log(f"[arm] could NOT restore the joint-trajectory limits ({e}); they were speed {old_v}, "
                    f"acceleration {old_a}")
        return restore

    # ---------------------------------------------------------------- hand guiding
    def set_admittance(self, mode: str):
        """'cartesian', 'joint', 'null_space' or 'disabled'."""
        a = self.B.Admittance()
        a.admittance_mode = {"cartesian": self.B.CARTESIAN, "joint": self.B.JOINT, "null_space": self.B.NULL_SPACE,
                             "disabled": self.B.DISABLED}[mode]
        self.base.SetAdmittance(a)

    def _abort_flag(self) -> threading.Event:
        """Set by stop(); a replay checks it between its steps and during planned waits."""
        if getattr(self, "_abort", None) is None:
            self._abort = threading.Event()
        return self._abort

    def stop(self):
        self._abort_flag().set()
        self.base.Stop()

    def close(self):
        try:
            self.sessions.CloseSession()
        finally:
            self.transport.disconnect()
