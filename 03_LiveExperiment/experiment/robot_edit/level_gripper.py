"""Keep the gripper's two fingers level (same height) from the grasp to the release of a recorded task: the gripper is
rolled about its own pointing axis (position and pointing direction unchanged), with the arm's own kinematics
(ComputeForwardKinematics / ComputeInverseKinematics over a read-only connection: no motion).

    ..\\..\\.venv_robot\\Scripts\\python.exe -I level_gripper.py Bottle            check only
    ..\\..\\.venv_robot\\Scripts\\python.exe -I level_gripper.py Bottle --save     check, then save (old -> old/)

The fingers open along the tool x axis. Level from where the approach comes within FULL_CM of the grasp until the
departure leaves FULL_CM of the release; eased in from EASE_CM before the grasp and out to EASE_CM after the release
(minimum jerk in time). Outside that the recording is unchanged.
"""
import copy
import math
import sys
from datetime import datetime
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lower_grasp_lib import K, ReadOnlyArm  # noqa: E402

FULL_CM, EASE_CM = 3.0, 12.0
LIMITS = {1: 128.9, 2: 147.8, 4: 120.3}          # Gen3 6 DOF limited joints (0-based 1, 2, 4 = joints 2, 3, 5)


def rot(tx, ty, tz):
    """Kortex pose angles (deg) -> rotation matrix, R = Rz(tz) Ry(ty) Rx(tx) (checked against the arm below)."""
    a, b, c = (math.radians(v) for v in (tx, ty, tz))
    ca, sa, cb, sb, cc, sc = math.cos(a), math.sin(a), math.cos(b), math.sin(b), math.cos(c), math.sin(c)
    return [[cc * cb, cc * sb * sa - sc * ca, cc * sb * ca + sc * sa],
            [sc * cb, sc * sb * sa + cc * ca, sc * sb * ca - cc * sa],
            [-sb, cb * sa, cb * ca]]


def angles(R):
    return [math.degrees(math.atan2(R[2][1], R[2][2])), math.degrees(-math.asin(max(-1.0, min(1.0, R[2][0])))),
            math.degrees(math.atan2(R[1][0], R[0][0]))]


def matmul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def rz(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]


def level_roll(R):
    """The roll about the tool z axis (deg, |roll| <= 90) that makes the finger (tool x) axis horizontal."""
    phi = math.degrees(math.atan2(-R[2][0], R[2][1]))
    return phi - 180.0 if phi > 90.0 else phi + 180.0 if phi <= -90.0 else phi


def finger_tilt(R):
    return math.degrees(math.asin(max(-1.0, min(1.0, -R[2][0]))))


def angle_diff(a, b):
    return max(abs(K.wrap180(x - y)) for x, y in zip(a, b))


def min_jerk(s):
    s = min(max(s, 0.0), 1.0)
    return s * s * s * (10 - 15 * s + 6 * s * s)


def cheb(a, b):
    return max(abs(K.wrap180(x - y)) for x, y in zip(a, b))


if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
    print(__doc__)
    sys.exit(0 if sys.argv[1:2] in (["-h"], ["--help"]) else 1)
task, save = sys.argv[1], "--save" in sys.argv
rec = K.load_task(task)
t, q, pose = rec["t"], rec["q"], rec["pose"]
n = len(t)
g0 = rec.get("gripper_start") or 0.0
evs = sorted(rec["gripper_events"], key=lambda e: e["t"])
close = next(e for e in evs if e["value"] > g0 + 0.05)
release = next(e for e in evs if e["t"] > close["t"] and e["value"] < close["value"] - 0.05)


def still(k):
    a = b = k
    while a > 0 and cheb(q[a - 1], q[k]) < 0.3:
        a -= 1
    while b < n - 1 and cheb(q[b + 1], q[k]) < 0.3:
        b += 1
    return a, b


kg = next(i for i in range(n) if t[i] >= close["t"])
kr = next(i for i in range(n) if t[i] >= release["t"])
ga, gb = still(kg)
ra, rb = still(kr)
PG, PR = pose[kg][:3], pose[kr][:3]
d = lambda i, P: math.dist(pose[i][:3], P) * 100.0  # noqa: E731
i_in1 = ga
while i_in1 > 0 and d(i_in1 - 1, PG) <= FULL_CM:
    i_in1 -= 1
i_in0 = i_in1
while i_in0 > 0 and d(i_in0 - 1, PG) <= EASE_CM:
    i_in0 -= 1
i_out0 = rb
while i_out0 < n - 1 and d(i_out0 + 1, PR) <= FULL_CM:
    i_out0 += 1
i_out1 = i_out0
while i_out1 < n - 1 and d(i_out1 + 1, PR) <= EASE_CM:
    i_out1 += 1


def weight(i):
    if i < i_in0 or i > i_out1:
        return 0.0
    if i < i_in1:
        return min_jerk((t[i] - t[i_in0]) / max(t[i_in1] - t[i_in0], 1e-6))
    if i <= i_out0:
        return 1.0
    return min_jerk((t[i_out1] - t[i]) / max(t[i_out1] - t[i_out0], 1e-6))


print(f"{task}: grasp {close['value'] * 100:.0f} % at {close['t']:.1f} s (still {t[ga]:.1f}-{t[gb]:.1f} s), release "
      f"{release['value'] * 100:.0f} % at {release['t']:.1f} s (still {t[ra]:.1f}-{t[rb]:.1f} s)")
print(f"level from {t[i_in1]:.2f} to {t[i_out0]:.2f} s; eased in {t[i_in0]:.2f}-{t[i_in1]:.2f} s, out "
      f"{t[i_out0]:.2f}-{t[i_out1]:.2f} s")

arm = ReadOnlyArm()
try:
    # 1. the angle convention, on the arm's own kinematics: turning joint 6 must be a roll about the tool z axis
    p0 = arm.fk(q[kg])
    best = None
    for sgn in (1, -1):
        qq = list(q[kg])
        qq[5] = (qq[5] + 10.0) % 360.0
        p1 = arm.fk(qq)
        err = angle_diff(angles(matmul(rot(*p0[3:]), rz(sgn * 10.0))), p1[3:])
        best = min(best or (err, sgn), (err, sgn))
    print(f"check: joint 6 +10 deg = a roll of {best[1] * 10:+.0f} deg about the tool z axis in the assumed angle "
          f"convention, to {best[0]:.3f} deg; the tool point moves {math.dist(p0[:3], p1[:3]) * 1000:.1f} mm")
    if best[0] > 0.05:
        raise RuntimeError("the pose angle convention does not match the arm; nothing changed")

    # 2. roll every sample of the window to level fingers (weighted). A roll about the tool z axis is joint 6 alone
    #    (checked above: exact, and the tool point stays put), so only joint 6 changes; every new pose is then
    #    checked with the arm's forward kinematics
    q_new, pose_new = [list(v) for v in q], [list(p) for p in pose]
    worst_pos = worst_ori = 0.0
    rolls, cache = [], {}
    for i in range(i_in0, i_out1 + 1):
        w = weight(i)
        key = (tuple(round(v, 3) for v in q[i]), round(w, 4))
        if key not in cache:
            base = arm.fk(q[i])
            R = rot(*base[3:])
            roll = w * level_roll(R)
            target = base[:3] + angles(matmul(R, rz(roll)))
            sol = list(q[i])
            sol[5] = (sol[5] + best[1] * roll) % 360.0
            got = arm.fk(sol)
            cache[key] = (sol, target, roll, math.dist(got[:3], target[:3]) * 1000, angle_diff(got[3:], target[3:]),
                          finger_tilt(rot(*got[3:])), finger_tilt(R))
        sol, target, roll, pe, oe, tilt_new, tilt_old = cache[key]
        worst_pos, worst_ori = max(worst_pos, pe), max(worst_ori, oe)
        q_new[i] = [round(v, 3) for v in sol]
        pose_new[i] = pose[i][:3] + [round(v, 5) for v in target[3:]]
        rolls.append((t[i], roll, tilt_old, tilt_new, w))
    change = max(cheb(a, b) for a, b in zip(q_new, q))
    steps = [cheb(q_new[i + 1], q_new[i]) - cheb(q[i + 1], q[i]) for i in range(i_in0 - 1, i_out1 + 1)]
    print(f"joint 6 only: {len(cache)} poses; the arm's kinematics puts every new pose within {worst_pos:.2f} mm and "
          f"{worst_ori:.2f} deg of its target")
    for name, k in (("grasp", kg), ("release", kr)):
        r = next(x for x in rolls if x[0] == t[k])
        print(f"{name} ({t[k]:.1f} s): fingers tilted {r[2]:.1f} deg -> {r[3]:.2f} deg (gripper rolled {r[1]:+.1f} deg)")
    lv = [x for x in rolls if x[4] == 1.0]
    print(f"while level ({t[i_in1]:.1f}-{t[i_out0]:.1f} s): tilt was {min(x[2] for x in lv):.1f}..{max(x[2] for x in lv):.1f}"
          f" deg, now at most {max(abs(x[3]) for x in lv):.2f} deg; roll {min(x[1] for x in lv):+.1f}..{max(x[1] for x in lv):+.1f} deg")
    print(f"joints: largest change {change:.1f} deg (joint by joint "
          f"{[round(max(abs(K.wrap180(a[j] - b[j])) for a, b in zip(q_new, q)), 1) for j in range(len(q[0]))]}); "
          f"largest extra step between samples {max(steps):.2f} deg")
    for j, lim in LIMITS.items():
        vals = [K.wrap180(v[j]) for v in q_new[i_in0:i_out1 + 1]]
        print(f"joint {j + 1} in the changed stretch: {min(vals):.1f}..{max(vals):.1f} deg (limit +-{lim})")
    ok = worst_pos < 1.0 and worst_ori < 0.5 and change < 40.0 and max(steps) < 2.0
    new = copy.deepcopy(rec)
    new["q"], new["pose"] = q_new, pose_new
    new.setdefault("edited", []).append({
        "what": "fingers kept level (gripper rolled about its pointing axis) from the grasp to the release",
        "full_within_cm": FULL_CM, "eased_within_cm": EASE_CM, "ease_in_s": [t[i_in0], t[i_in1]],
        "level_s": [t[i_in1], t[i_out0]], "ease_out_s": [t[i_out0], t[i_out1]],
        "largest_joint_change_deg": round(change, 2), "recording": rec.get("recorded"),
        "on": datetime.now().isoformat(timespec="seconds")})
    for speed in (0.5, 1.0):
        plan = K.plan_trajectory(new, speed=speed)
        logs, total = [], 0.0
        for s in plan["segments"]:
            w = s["waypoints"]
            for k in range(0, len(w), 50):
                total += sum(dd for _, dd in arm.check_waypoints(w[k:k + 50], log=logs.append, probe=True))
        print(f"the arm ACCEPTS the changed {task} at speed {speed}: {total:.1f} s of motion")
        for m in logs:
            if "limit" in m or "slower" in m:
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
