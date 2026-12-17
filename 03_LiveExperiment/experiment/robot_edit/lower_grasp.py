"""Move a recorded task's grasp straight down by DZ metres (same gripper orientation), easing into and out of it, with
the arm's own kinematics (ComputeForwardKinematics / ComputeInverseKinematics: no motion, nothing on the arm changed).

    ..\\..\\.venv_robot\\Scripts\\python.exe -I lower_grasp.py Clock 0.0254            check only
    ..\\..\\.venv_robot\\Scripts\\python.exe -I lower_grasp.py Clock 0.0254 --save     check, then save (old -> old/)
    ..\\..\\.venv_robot\\Scripts\\python.exe -I lower_grasp.py Bottle 0.0254 --grip 25 --save
                                                      (also close the gripper to 25 % at the grasp; DZ 0 = grip only)

The grasp is the still stretch holding the first gripper close. Within FULL_CM of it the gripper is the full DZ
lower; it eases in (minimum jerk, in time) from where the approach comes within EASE_CM, and back out to the
recording where the departure leaves EASE_CM. Outside that the recording is unchanged.
"""
import copy
import math
import sys
import time
from datetime import datetime
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # experiment/ (kinova_arm.py)
import kinova_arm as K  # noqa: E402

FULL_CM, EASE_CM = 3.0, 12.0
LIMITS = {1: 128.9, 2: 147.8, 4: 120.3}          # Gen3 6 DOF limited joints (0-based 1, 2, 4 = joints 2, 3, 5)


class ReadOnlyArm(K.Arm):
    """Connects like Arm, but sends no ClearFaults and no servoing mode: kinematics and validation only."""

    def __init__(self, ip=K.DEFAULT_IP, user="admin", password="admin"):
        from kortex_api.RouterClient import RouterClient
        from kortex_api.SessionManager import SessionManager
        from kortex_api.TCPTransport import TCPTransport
        from kortex_api.autogen.client_stubs.BaseClientRpc import BaseClient
        from kortex_api.autogen.client_stubs.BaseCyclicClientRpc import BaseCyclicClient
        from kortex_api.autogen.messages import Base_pb2, Common_pb2, Session_pb2
        self.B, self.Common, self.ip, self.home, self.timeout_s = Base_pb2, Common_pb2, ip, "Home", 120.0
        self.speed, self.fast, self.accel = 1.0, None, 120.0
        self.transport = TCPTransport()
        self.router = RouterClient(self.transport, lambda e: print(f"[arm] router error: {e}", flush=True))
        self.transport.connect(ip, 10000)
        info = Session_pb2.CreateSessionInfo()
        info.username, info.password = user, password
        info.session_inactivity_timeout, info.connection_inactivity_timeout = 60000, 2000
        self.sessions = SessionManager(self.router)
        self.sessions.CreateSession(info)
        self.base, self.cyclic = BaseClient(self.router), BaseCyclicClient(self.router)
        self.n_joints = self.base.GetActuatorCount().count
        self.traj_vmax, self.traj_amax = self.trajectory_limits()

    @staticmethod
    def _retry(call, arg, tries=5):
        """The arm's kinematics service fails a request now and then (2026-10-19: ERROR_INTERNAL /
        METHOD_FAILED once in a few hundred); asking again works."""
        for k in range(tries):
            try:
                return call(arg)
            except Exception:
                if k == tries - 1:
                    raise
                time.sleep(0.2)

    def fk(self, q):
        ja = self.B.JointAngles()
        for j, v in enumerate(q):
            a = ja.joint_angles.add()
            a.joint_identifier, a.value = j, float(v)
        p = self._retry(self.base.ComputeForwardKinematics, ja)
        return [p.x, p.y, p.z, p.theta_x, p.theta_y, p.theta_z]

    def ik(self, pose, guess):
        d = self.B.IKData()
        c = d.cartesian_pose
        c.x, c.y, c.z, c.theta_x, c.theta_y, c.theta_z = [float(v) for v in pose]
        for j, v in enumerate(guess):
            a = d.guess.joint_angles.add()
            a.joint_identifier, a.value = j, float(v)
        return [a.value % 360.0 for a in self._retry(self.base.ComputeInverseKinematics, d).joint_angles]


def min_jerk(s):
    s = min(max(s, 0.0), 1.0)
    return s * s * s * (10 - 15 * s + 6 * s * s)


def cheb(a, b):
    return max(abs(K.wrap180(x - y)) for x, y in zip(a, b))


if len(sys.argv) < 3 or sys.argv[1] in ("-h", "--help"):
    print(__doc__)
    sys.exit(0 if sys.argv[1:2] in (["-h"], ["--help"]) else 1)
task, dz = sys.argv[1], float(sys.argv[2])
save = "--save" in sys.argv
grip = float(sys.argv[sys.argv.index("--grip") + 1]) / 100.0 if "--grip" in sys.argv else None
if grip is not None and not 0.0 <= grip <= 1.0:
    raise SystemExit("--grip is the % closed at the grasp, 0-100")
if dz == 0.0:                                         # grip only: the path is unchanged, no arm needed
    if grip is None:
        raise SystemExit("nothing to change: give a height (DZ) or --grip")
    rec0 = K.load_task(task)
    g_start = rec0.get("gripper_start") or 0.0
    ev = next(e for e in sorted(rec0["gripper_events"], key=lambda e: e["t"]) if e["value"] > g_start + 0.05)
    was = ev["value"]
    ev["value"] = round(grip, 4)
    rec0.setdefault("edited", []).append({
        "what": f"gripper closes to {grip * 100:.0f} % at the grasp (was {was * 100:.1f} %)", "dz_m": 0.0,
        "grip_close": [was, round(grip, 4)], "recording": rec0.get("recorded"),
        "on": datetime.now().isoformat(timespec="seconds")})
    print(f"{task}: gripper at the grasp ({ev['t']:.1f} s): {was * 100:.1f} % -> {grip * 100:.0f} % closed; path unchanged")
    if save:
        print(f"saved {K.save_task(rec0)} (the previous take is in {K.TASK_DIR / 'old'})")
    else:
        print("run again with --save to write it")
    sys.exit(0)
rec = K.load_task(task)
t, q, pose = rec["t"], rec["q"], rec["pose"]
n = len(t)

g0 = rec.get("gripper_start") or 0.0
close = next(e for e in sorted(rec["gripper_events"], key=lambda e: e["t"]) if e["value"] > g0 + 0.05)
ke = next(i for i in range(n) if t[i] >= close["t"])
ia = ke
while ia > 0 and cheb(q[ia - 1], q[ke]) < 0.3:
    ia -= 1
ib = ke
while ib < n - 1 and cheb(q[ib + 1], q[ke]) < 0.3:
    ib += 1
P = pose[ke][:3]


def d_cm(i):
    return math.dist(pose[i][:3], P) * 100.0


i_in1 = ia
while i_in1 > 0 and d_cm(i_in1 - 1) <= FULL_CM:
    i_in1 -= 1
i_in0 = i_in1
while i_in0 > 0 and d_cm(i_in0 - 1) <= EASE_CM:
    i_in0 -= 1
i_out0 = ib
while i_out0 < n - 1 and d_cm(i_out0 + 1) <= FULL_CM:
    i_out0 += 1
i_out1 = i_out0
while i_out1 < n - 1 and d_cm(i_out1 + 1) <= EASE_CM:
    i_out1 += 1


def weight(i):
    if i < i_in0 or i > i_out1:
        return 0.0
    if i < i_in1:
        return min_jerk((t[i] - t[i_in0]) / max(t[i_in1] - t[i_in0], 1e-6))
    if i <= i_out0:
        return 1.0
    return min_jerk((t[i_out1] - t[i]) / max(t[i_out1] - t[i_out0], 1e-6))


print(f"{task}: gripper closes to {close['value'] * 100:.0f} % at {close['t']:.1f} s; still at the grasp "
      f"{t[ia]:.1f}-{t[ib]:.1f} s at xyz {[round(v, 3) for v in P]}")
print(f"lowered by {dz * 100:.2f} cm from {t[i_in1]:.2f} to {t[i_out0]:.2f} s (within {FULL_CM:g} cm of the grasp); "
      f"eased in {t[i_in0]:.2f}-{t[i_in1]:.2f} s, out {t[i_out0]:.2f}-{t[i_out1]:.2f} s (from / to {EASE_CM:g} cm)")

arm = ReadOnlyArm()
try:
    fk_err = math.dist(arm.fk(q[ke])[:3], P) * 1000
    print(f"check: the arm's kinematics put the recorded grasp joints {fk_err:.1f} mm from the recorded tool position")
    q_new, pose_new = [list(v) for v in q], [list(p) for p in pose]
    cache, worst_pos, worst_ori, offset = {}, 0.0, 0.0, [0.0] * len(q[0])
    for i in range(i_in0, i_out1 + 1):
        w = weight(i)
        key = (tuple(round(v, 3) for v in q[i]), round(w, 4))
        if key not in cache:
            target = arm.fk(q[i])
            target[2] -= dz * w
            guess = [(a + o) % 360.0 for a, o in zip(q[i], offset)]
            sol = arm.ik(target, guess)
            got = arm.fk(sol)
            cache[key] = (sol, math.dist(got[:3], target[:3]) * 1000,
                          max(abs(K.wrap180(a - b)) for a, b in zip(got[3:], target[3:])))
        sol, pe, oe = cache[key]
        worst_pos, worst_ori = max(worst_pos, pe), max(worst_ori, oe)
        q_new[i] = [round(v, 3) for v in sol]
        offset = [K.wrap180(a - b) for a, b in zip(q_new[i], q[i])]
        pose_new[i][2] = round(pose[i][2] - dz * w, 5)
    change = max(cheb(a, b) for a, b in zip(q_new, q))
    steps = [cheb(q_new[i + 1], q_new[i]) - cheb(q[i + 1], q[i]) for i in range(i_in0 - 1, i_out1 + 1)]
    at = [round(K.wrap180(v), 1) for v in q_new[ke]]
    print(f"inverse kinematics: {len(cache)} poses solved; reached within {worst_pos:.2f} mm and {worst_ori:.2f} deg "
          f"of every target")
    print(f"joints at the grasp: was {[round(K.wrap180(v), 1) for v in q[ke]]}, now {at}; "
          f"largest change {change:.1f} deg; largest extra step between samples {max(steps):.2f} deg")
    z_old = [pose[i][2] for i in range(i_in0, i_out1 + 1)]
    z_new = [pose_new[i][2] for i in range(i_in0, i_out1 + 1)]
    print(f"tool height in the changed stretch: was {min(z_old):.3f}..{max(z_old):.3f} m, now "
          f"{min(z_new):.3f}..{max(z_new):.3f} m (grasp {pose[ke][2]:.3f} -> {pose_new[ke][2]:.3f}); whole take now "
          f"lowest {min(p[2] for p in pose_new):.3f} m (was {min(p[2] for p in pose):.3f})")
    for j, lim in LIMITS.items():
        vals = [K.wrap180(v[j]) for v in q_new[i_in0:i_out1 + 1]]
        print(f"joint {j + 1} in the changed stretch: {min(vals):.1f}..{max(vals):.1f} deg (limit +-{lim})")
    ok = worst_pos < 1.0 and worst_ori < 0.5 and change < 15.0 and max(steps) < 2.0
    new = copy.deepcopy(rec)
    new["q"], new["pose"] = q_new, pose_new
    what = f"gripper {dz * 100:.2f} cm lower at the grasp, same orientation"
    grip_change = None
    if grip is not None:                              # the grasp's close command: to `grip` instead
        e = next(e for e in new["gripper_events"] if e["t"] == close["t"])
        grip_change = [e["value"], round(grip, 4)]
        e["value"] = round(grip, 4)
        what += f"; gripper closes to {grip * 100:.0f} % there (was {grip_change[0] * 100:.1f} %)"
        print(f"gripper at the grasp ({close['t']:.1f} s): {grip_change[0] * 100:.1f} % -> {grip * 100:.0f} % closed")
    new.setdefault("edited", []).append({
        "what": what, "dz_m": dz, "grip_close": grip_change,
        "full_within_cm": FULL_CM, "eased_within_cm": EASE_CM,
        "ease_in_s": [t[i_in0], t[i_in1]], "full_s": [t[i_in1], t[i_out0]], "ease_out_s": [t[i_out0], t[i_out1]],
        "largest_joint_change_deg": round(change, 2), "recording": rec.get("recorded"),
        "on": datetime.now().isoformat(timespec="seconds")})
    for speed in (0.5, 1.0):
        plan = K.plan_trajectory(new, speed=speed)
        logs, total = [], 0.0
        for s in plan["segments"]:
            w = s["waypoints"]
            for k in range(0, len(w), 50):
                total += sum(d for _, d in arm.check_waypoints(w[k:k + 50], log=logs.append, probe=True))
        print(f"the arm ACCEPTS the changed {task} at speed {speed}: {total:.1f} s of motion")
        for m in logs:
            print("   ", m)
    if not ok:
        print("NOT SAVED: a check above is outside its bound")
    elif save:
        print(f"saved {K.save_task(new)} (the previous take is in {K.TASK_DIR / 'old'})")
    else:
        print("all checks pass; run again with --save to write it")
except Exception as e:
    print(f"NOT SAVED: {type(e).__name__}: {e}")
finally:
    arm.close()
