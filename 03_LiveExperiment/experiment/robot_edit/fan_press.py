"""Replace the Fan recording's button fiddling with a clean double press, with the arm's own kinematics over a
read-only connection (ComputeForwardKinematics / ComputeInverseKinematics: no motion):

    after the arm first stops at the button (end of that still stretch): straight down DOWN m (same orientation),
    up LIFT m, down again to the same point, up to the start; then into the recorded way back at the sample nearest
    the button after --retreat-from s, and on to the end (Home follows as usual). Full stops at the three turns.

    ..\\..\\.venv_robot\\Scripts\\python.exe -I fan_press.py Fan --down 0.0508 --lift 0.0254           check only
    ..\\..\\.venv_robot\\Scripts\\python.exe -I fan_press.py Fan --down 0.0508 --lift 0.0254 --save    (old -> old/)
"""
import copy
import math
import sys
from datetime import datetime
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lower_grasp_lib import K, ReadOnlyArm  # noqa: E402

DT = 0.025                                   # s between made samples (the recordings are 40 Hz)
T_DOWN, T_SMALL, T_UP, T_JOIN = 1.5, 0.8, 1.2, 0.6     # s per move, recorded timing (--speed 0.5 doubles them)
LIMITS = {1: 128.9, 2: 147.8, 4: 120.3}


def arg(name, default):
    return float(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


def min_jerk(s):
    s = min(max(s, 0.0), 1.0)
    return s * s * s * (10 - 15 * s + 6 * s * s)


def cheb(a, b):
    return max(abs(K.wrap180(x - y)) for x, y in zip(a, b))


def rot(tx, ty, tz):
    """Kortex pose angles (deg) -> rotation matrix, R = Rz Ry Rx (checked on the arm 2026-10-19, level_gripper.py)."""
    a, b, c = (math.radians(v) for v in (tx, ty, tz))
    ca, sa, cb, sb, cc, sc = math.cos(a), math.sin(a), math.cos(b), math.sin(b), math.cos(c), math.sin(c)
    return [[cc * cb, cc * sb * sa - sc * ca, cc * sb * ca + sc * sa],
            [sc * cb, sc * sb * sa + cc * ca, sc * sb * ca - cc * sa],
            [-sb, cb * sa, cb * ca]]


def rot_err(Ra, Rb):
    """Small rotation (rad, base frame) that takes Rb to Ra."""
    D = [[sum(Ra[i][k] * Rb[j][k] for k in range(3)) for j in range(3)] for i in range(3)]      # Ra Rb^T
    return [0.5 * (D[2][1] - D[1][2]), 0.5 * (D[0][2] - D[2][0]), 0.5 * (D[1][0] - D[0][1])]


def solve(A, b):
    """Gaussian elimination with partial pivoting."""
    n = len(b)
    M = [list(A[i]) + [b[i]] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[p] = M[p], M[c]
        for r in range(c + 1, n):
            f = M[r][c] / M[c][c]
            for k in range(c, n + 1):
                M[r][k] -= f * M[c][k]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (M[r][n] - sum(M[r][k] * x[k] for k in range(r + 1, n))) / M[r][r]
    return x


def numeric_ik(arm, q0, target, w_o=0.2, lam=0.01, delta=0.2, iters=20):
    """Joint angles near q0 that put the tool at target (xyz m, angles deg), by damped least squares on the arm's own
    forward kinematics (finite differences). Works at the wrist singularity (joint 5 near 0) where the arm's
    ComputeInverseKinematics fails. Returns (q, position error mm, orientation error deg)."""
    q, Rt = list(q0), rot(*target[3:])

    def error(p):
        w = rot_err(Rt, rot(*p[3:]))
        return [target[i] - p[i] for i in range(3)] + [w_o * v for v in w]

    for _ in range(iters):
        p = arm.fk(q)
        e = error(p)
        pe, oe = math.dist(p[:3], target[:3]) * 1000, math.degrees(math.sqrt(sum((v / w_o) ** 2 for v in e[3:])))
        if pe < 0.1 and oe < 0.02:
            break
        R0, cols = rot(*p[3:]), []
        for j in range(len(q)):
            qq = list(q)
            qq[j] += delta
            pj = arm.fk(qq)
            dr = math.radians(delta)
            cols.append([(pj[i] - p[i]) / dr for i in range(3)] + [w_o * v / dr for v in rot_err(rot(*pj[3:]), R0)])
        J = [[cols[j][i] for j in range(len(q))] for i in range(6)]               # 6 x n
        A = [[sum(J[i][k] * J[r][k] for k in range(len(q))) + (lam * lam if i == r else 0.0) for r in range(6)]
             for i in range(6)]
        y = solve(A, e)
        q = [(q[j] + math.degrees(sum(J[i][j] * y[i] for i in range(6)))) % 360.0 for j in range(len(q))]
    p = arm.fk(q)
    return q, math.dist(p[:3], target[:3]) * 1000, math.degrees(math.sqrt(sum(v * v for v in rot_err(Rt, rot(*p[3:])))))


if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
    print(__doc__)
    sys.exit(0 if sys.argv[1:2] in (["-h"], ["--help"]) else 1)
task = sys.argv[1]
down, lift, retreat_from = arg("--down", 0.0508), arg("--lift", 0.0254), arg("--retreat-from", 24.0)
save = "--save" in sys.argv
rec = K.load_task(task)
t, q, pose = rec["t"], rec["q"], rec["pose"]
n = len(t)
g0 = rec.get("gripper_start") or 0.0
close = next(e for e in sorted(rec["gripper_events"], key=lambda e: e["t"]) if e["value"] > g0 + 0.05)

# the still stretches; the button stop is the first one after the stretch where the gripper closed
stills, i = [], 0
while i < n:
    j = i
    while j + 1 < n and cheb(q[j + 1], q[i]) < 0.3:
        j += 1
    if t[j] - t[i] > 1.0:
        stills.append((i, j))
    i = j + 1
kc = next(k for k in range(n) if t[k] >= close["t"])
after = [s for s in stills if s[0] > kc and not s[0] <= kc <= s[1] and math.dist(pose[s[0]][:3], pose[kc][:3]) > 0.03]
k_reach = after[0][1]
P0 = pose[k_reach]
cand = [k for k in range(n) if t[k] >= retreat_from and k < stills[-1][0]]
k_ret = min(cand, key=lambda k: math.dist(pose[k][:3], P0[:3]))
print(f"{task}: gripper closed ({close['value'] * 100:.0f} %) at {close['t']:.1f} s; first stop at the button "
      f"{t[after[0][0]]:.1f}-{t[k_reach]:.1f} s at xyz {[round(v, 3) for v in P0[:3]]}")
print(f"way back joins the recording at {t[k_ret]:.1f} s ({math.dist(pose[k_ret][:3], P0[:3]) * 100:.1f} cm from "
      f"the button stop); recording {t[k_reach]:.1f}-{t[k_ret]:.1f} s removed")
z0 = P0[2]
moves = [(z0 - down, T_DOWN, True), (z0 - down + lift, T_SMALL, True), (z0 - down, T_SMALL, True), (z0, T_UP, True)]
print("press: " + " -> ".join(f"z {z:.3f}" for z in [z0] + [m[0] for m in moves]) + " m (full stops at each)")

arm = ReadOnlyArm()
try:
    # points on the vertical line every GRID_M (plus the turning points), each solved on the arm's forward
    # kinematics, chained from the button stop; between neighbours the joints are interpolated, which over a few mm
    # stays on the line (checked below on every sample)
    GRID_M = 0.005
    zs_grid = sorted({round(z0 - k * GRID_M, 6) for k in range(int(down / GRID_M) + 1)} |
                     {round(z, 6) for z, _, _ in moves} | {round(z0, 6)}, reverse=True)
    keys, worst_key = {zs_grid[0]: list(q[k_reach])}, (0.0, 0.0)
    for zz in zs_grid[1:]:
        prev = keys[min(keys, key=lambda k: abs(k - zz))]
        sol, pe, oe = numeric_ik(arm, prev, [P0[0], P0[1], zz] + list(P0[3:]))
        if pe > 0.5 or oe > 0.2:
            raise RuntimeError(f"could not reach z {zz:.3f} m with the same orientation")
        keys[zz], worst_key = sol, (max(worst_key[0], pe), max(worst_key[1], oe))
    zk = sorted(keys)
    print(f"  {len(keys)} points on the line solved (every {GRID_M * 1000:.0f} mm) to {worst_key[0]:.2f} mm and "
          f"{worst_key[1]:.3f} deg; bottom joints {[round(K.wrap180(a - b), 2) for a, b in zip(keys[zk[0]], q[k_reach])]}"
          f" deg from the button stop")

    def q_at(z):
        z = min(max(z, zk[0]), zk[-1])
        hi = next(i for i in range(1, len(zk)) if zk[i] >= z) if z > zk[0] else 1
        a, b = keys[zk[hi - 1]], keys[zk[hi]]
        s = (z - zk[hi - 1]) / (zk[hi] - zk[hi - 1])
        return [(x + s * K.wrap180(y - x)) % 360.0 for x, y in zip(a, b)]

    made, stops = [], []                      # (dt, q, pose)
    z_prev, worst_pos, worst_ori = z0, 0.0, 0.0
    for z_to, T, stop in moves:
        m = max(2, round(T / DT))
        for k in range(1, m + 1):
            z = z_prev + (z_to - z_prev) * min_jerk(k / m)
            qq = q_at(z)
            got = arm.fk(qq)
            target = [P0[0], P0[1], z] + list(P0[3:])
            worst_pos = max(worst_pos, math.dist(got[:3], target[:3]) * 1000)
            worst_ori = max(worst_ori, math.degrees(math.sqrt(sum(v * v for v in rot_err(rot(*target[3:]),
                                                                                        rot(*got[3:]))))))
            made.append((T / m, [round(v, 3) for v in qq], [round(v, 5) for v in got]))
        z_prev = z_to
        if stop:
            stops.append(len(made) - 1)
    q_top, m = made[-1][1], max(2, round(T_JOIN / DT))
    for k in range(1, m + 1):                 # into the recorded way back, in joint space (about 1 cm)
        s = min_jerk(k / m)
        qq = [(a + s * K.wrap180(b - a)) % 360.0 for a, b in zip(q_top, q[k_ret])]
        made.append((T_JOIN / m, [round(v, 3) for v in qq], [round(v, 5) for v in arm.fk(qq)]))

    new = copy.deepcopy(rec)
    t_new, q_new, p_new = list(t[:k_reach + 1]), [list(v) for v in q[:k_reach + 1]], [list(p) for p in pose[:k_reach + 1]]
    for dt, qq, pp in made:
        t_new.append(round(t_new[-1] + dt, 4))
        q_new.append(qq)
        p_new.append(pp)
    shift = t_new[-1] + DT - t[k_ret + 1]
    for k in range(k_ret + 1, n):
        t_new.append(round(t[k] + shift, 4))
        q_new.append(list(q[k]))
        p_new.append(list(pose[k]))
    k_made0 = k_reach + 1
    new["stops"] = sorted(rec.get("stops", []) + [t_new[k_made0 + s] for s in stops])
    for key in ("gripper", "gripper_current"):
        if rec.get(key):
            v = rec[key]
            new[key] = list(v[:k_reach + 1]) + [v[k_reach]] * len(made) + list(v[k_ret + 1:])
    new["t"], new["q"], new["pose"] = t_new, q_new, p_new
    new["gripper_events"] = [e for e in rec["gripper_events"] if e["t"] <= t[k_reach]]
    assert len(new["t"]) == len(new["q"]) == len(new["pose"]) and all(b > a for a, b in zip(t_new, t_new[1:]))

    steps = max(cheb(q_new[k + 1], q_new[k]) for k in range(k_reach, k_reach + len(made) + 1))
    zs = [p[2] for p in p_new[k_made0:k_made0 + len(made)]]
    print(f"press: {len(made)} samples made; every one within {worst_pos:.2f} mm and {worst_ori:.2f} deg of the "
          f"straight vertical line (same orientation); largest joint step {steps:.2f} deg per {DT * 1000:.0f} ms")
    print(f"lowest point {min(zs):.3f} m ({(z0 - min(zs)) * 100:.2f} cm below the button stop); stops at "
          f"{[round(s, 2) for s in new['stops']]} s; take now {t_new[-1]:.1f} s (was {t[-1]:.1f})")
    for j, lim in LIMITS.items():
        vals = [K.wrap180(v[j]) for v in q_new]
        print(f"joint {j + 1}: {min(vals):.1f}..{max(vals):.1f} deg (limit +-{lim})")
    ok = worst_pos < 1.0 and worst_ori < 0.5 and steps < 3.0
    new.setdefault("edited", []).append({
        "what": f"after the first stop at the button ({t[k_reach]:.1f} s): down {down * 100 / 2.54:.2f} in, up "
                f"{lift * 100 / 2.54:.2f} in, down to the same point, up to the start (full stops); then the "
                f"recorded way back from {t[k_ret]:.1f} s; recording {t[k_reach]:.1f}-{t[k_ret]:.1f} s removed",
        "down_m": down, "lift_m": lift, "button_xyz": P0[:3], "stops_s": new["stops"],
        "recording": rec.get("recorded"), "on": datetime.now().isoformat(timespec="seconds")})
    for speed in (0.5, 1.0):
        plan = K.plan_trajectory(new, speed=speed)
        per_call = K.WAYPOINTS_PER_CALL if plan["precise"] else 50
        logs, total, parts = [], 0.0, 0
        for s in plan["segments"]:
            w = s["waypoints"]
            for k in range(0, len(w), per_call):
                total += sum(dd for _, dd in arm.check_waypoints(w[k:k + per_call], log=logs.append, probe=True))
                parts += 1
        print(f"the arm ACCEPTS the changed {task} at speed {speed}: {parts} parts, {total:.1f} s of motion")
        for mm in logs:
            if "limit" in mm or "slower" in mm:
                print("   ", mm)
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
