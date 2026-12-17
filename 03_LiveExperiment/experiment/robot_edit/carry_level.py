"""Carry a gripped object at the height it was picked up, in a straight line to where it is released, and release it
at that same height; with the arm's own kinematics over a read-only connection (no motion).

    ..\\..\\.venv_robot\\Scripts\\python.exe -I carry_level.py Plant            check only
    ..\\..\\.venv_robot\\Scripts\\python.exe -I carry_level.py Plant --save     check, then save (old -> old/)

- Carry (from the end of the still stretch at the grasp to the start of the still stretch at the release): straight
  line at the grasp height, minimum jerk in time over the recorded carry time; the gripper turns evenly (slerp) from
  its grasp orientation to its release orientation.
- Release: at the recorded release spot, but at the grasp height.
- Leaving: the recorded way, but no lower than the release height while within FULL_CM of it, easing back onto the
  recording by EASE_CM (so the open fingers never go below where the object was put down).
"""
import copy
import math
import sys
from datetime import datetime
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from kin_lib import K, ReadOnlyArm, angles, cheb, min_jerk, ori_err_deg, rot, slerp, solve_pose  # noqa: E402

FULL_CM, EASE_CM = 3.0, 12.0
LIMITS = {1: 128.9, 2: 147.8, 4: 120.3}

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
print(f"{task}: grip {close['value'] * 100:.0f} % at {close['t']:.1f} s (still {t[ga]:.1f}-{t[gb]:.1f} s); release "
      f"at {release['t']:.1f} s (still {t[ra]:.1f}-{t[rb]:.1f} s); carry {t[gb]:.1f}-{t[ra]:.1f} s")
z_rec = [pose[i][2] for i in range(gb, ra + 1)]
tilt_rec = [abs(pose[i][4]) for i in range(gb, ra + 1)]
print(f"recorded carry: height {min(z_rec):.3f}..{max(z_rec):.3f} m (pick-up {pose[gb][2]:.3f}, put-down "
      f"{pose[ra][2]:.3f}); fingers tilted up to {max(tilt_rec):.1f} deg")

arm = ReadOnlyArm()
try:
    Pg, Pr_rec = arm.fk(q[gb]), arm.fk(q[ra])
    z_place = Pg[2]
    Pr = [Pr_rec[0], Pr_rec[1], z_place] + Pr_rec[3:]
    Rg, Rr = rot(*Pg[3:]), rot(*Pr[3:])
    q_new, p_new, how = [list(v) for v in q], [list(p) for p in pose], {"arm": 0, "numeric": 0}
    worst = [0.0, 0.0]
    guess = list(q[gb])

    def put(i, target, guess):
        sol, pe, oe, h = solve_pose(arm, target, guess)
        how[h] += 1
        worst[0], worst[1] = max(worst[0], pe), max(worst[1], oe)
        q_new[i] = [round(v, 3) for v in sol]
        p_new[i] = [round(v, 5) for v in target]
        return sol

    for i in range(gb + 1, ra):                                  # the carry
        s = min_jerk((t[i] - t[gb]) / (t[ra] - t[gb]))
        target = [Pg[k] + s * (Pr[k] - Pg[k]) for k in range(3)] + angles(slerp(Rg, Rr, s))
        guess = put(i, target, guess)
    q_rel = put(ra, Pr, guess)                                   # the release, at the grasp height
    for i in range(ra + 1, rb + 1):
        q_new[i], p_new[i] = list(q_new[ra]), list(p_new[ra])

    d = lambda i: math.dist(pose[i][:3], Pr_rec[:3]) * 100.0  # noqa: E731
    i_out0 = rb
    while i_out0 < n - 1 and d(i_out0 + 1) <= FULL_CM:
        i_out0 += 1
    i_out1 = i_out0
    while i_out1 < n - 1 and d(i_out1 + 1) <= EASE_CM:
        i_out1 += 1
    dz = Pr_rec[2] - z_place
    offset = [K.wrap180(a - b) for a, b in zip(q_rel, q[ra])]
    for i in range(rb + 1, i_out1 + 1):                          # leaving: never below the release height nearby
        w = 1.0 if i <= i_out0 else min_jerk((t[i_out1] - t[i]) / max(t[i_out1] - t[i_out0], 1e-6))
        base = arm.fk(q[i])
        target = base[:2] + [max(base[2] - w * dz, z_place)] + base[3:]
        sol = put(i, target, [(a + o) % 360.0 for a, o in zip(q[i], offset)])
        offset = [K.wrap180(a - b) for a, b in zip(sol, q[i])]
    print(f"leaving: eased back onto the recording {t[rb]:.1f}-{t[i_out1]:.1f} s (full until {t[i_out0]:.1f} s)")

    # checks: every changed sample through the arm's forward kinematics
    carry_z, carry_ori, step = 0.0, 0.0, 0.0
    for i in range(gb + 1, rb + 1):
        p = arm.fk(q_new[i])
        carry_z = max(carry_z, abs(p[2] - z_place) * 1000)
        carry_ori = max(carry_ori, ori_err_deg(p, p_new[i]))
    for i in range(gb, i_out1 + 1):
        step = max(step, cheb(q_new[i + 1], q_new[i]))
    leave_low = min(arm.fk(q_new[i])[2] for i in range(rb + 1, i_out1 + 1))
    tilt_new = max(abs(p_new[i][4]) for i in range(gb, ra + 1))
    print(f"solved {sum(how.values())} poses ({how['arm']} by the arm, {how['numeric']} numerically); within "
          f"{worst[0]:.2f} mm and {worst[1]:.2f} deg of every target")
    print(f"new carry and release: height within {carry_z:.2f} mm of the pick-up height {z_place:.3f} m; fingers "
          f"tilted at most {tilt_new:.1f} deg (was {max(tilt_rec):.1f}); lowest point while leaving {leave_low:.3f} m")
    print(f"largest joint step {step:.2f} deg per sample; largest change from the recording "
          f"{max(cheb(a, b) for a, b in zip(q_new, q)):.1f} deg")
    for j, lim in LIMITS.items():
        vals = [K.wrap180(v[j]) for v in q_new]
        print(f"joint {j + 1}: {min(vals):.1f}..{max(vals):.1f} deg (limit +-{lim})")
    ok = worst[0] < 1.0 and worst[1] < 0.5 and carry_z < 1.0 and step < 3.0 and leave_low >= z_place - 0.001
    new = copy.deepcopy(rec)
    new["q"], new["pose"] = q_new, p_new
    new.setdefault("edited", []).append({
        "what": f"carried in a straight line at the pick-up height ({z_place:.3f} m) and released at that height "
                f"(was {Pr_rec[2]:.3f}); leaving no lower than it nearby", "carry_s": [t[gb], t[ra]],
        "release_xyz": Pr[:3], "leave_eased_s": [t[rb], t[i_out1]], "recording": rec.get("recorded"),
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
