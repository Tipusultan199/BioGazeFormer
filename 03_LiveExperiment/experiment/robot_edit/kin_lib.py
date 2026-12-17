"""Shared helpers for editing robot_tasks recordings with the arm's own kinematics (no motion): rotations in the Kortex
pose convention, a damped-least-squares IK on the arm's forward kinematics, and an IK that falls back to it."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lower_grasp_lib import K, ReadOnlyArm  # noqa: E402,F401


def rot(tx, ty, tz):
    """Kortex pose angles (deg) -> rotation matrix, R = Rz(tz) Ry(ty) Rx(tx) (checked on the arm 2026-10-19)."""
    a, b, c = (math.radians(v) for v in (tx, ty, tz))
    ca, sa, cb, sb, cc, sc = math.cos(a), math.sin(a), math.cos(b), math.sin(b), math.cos(c), math.sin(c)
    return [[cc * cb, cc * sb * sa - sc * ca, cc * sb * ca + sc * sa],
            [sc * cb, sc * sb * sa + cc * ca, sc * sb * ca - cc * sa],
            [-sb, cb * sa, cb * ca]]


def angles(R):
    return [math.degrees(math.atan2(R[2][1], R[2][2])), math.degrees(-math.asin(max(-1.0, min(1.0, R[2][0])))),
            math.degrees(math.atan2(R[1][0], R[0][0]))]


def rot_err(Ra, Rb):
    """Small rotation (rad, base frame) that takes Rb to Ra."""
    D = [[sum(Ra[i][k] * Rb[j][k] for k in range(3)) for j in range(3)] for i in range(3)]      # Ra Rb^T
    return [0.5 * (D[2][1] - D[1][2]), 0.5 * (D[0][2] - D[2][0]), 0.5 * (D[1][0] - D[0][1])]


def ori_err_deg(pa, pb):
    """Angle (deg) between two Kortex pose orientations."""
    return math.degrees(math.sqrt(sum(v * v for v in rot_err(rot(*pa[3:6]), rot(*pb[3:6])))))


def quat(R):
    tr = R[0][0] + R[1][1] + R[2][2]
    if tr > 0:
        s = 2.0 * math.sqrt(tr + 1.0)
        return [0.25 * s, (R[2][1] - R[1][2]) / s, (R[0][2] - R[2][0]) / s, (R[1][0] - R[0][1]) / s]
    i = max(range(3), key=lambda k: R[k][k])
    j, k = (i + 1) % 3, (i + 2) % 3
    s = 2.0 * math.sqrt(1.0 + R[i][i] - R[j][j] - R[k][k])
    out = [0.0] * 4
    out[0] = (R[k][j] - R[j][k]) / s
    out[1 + i] = 0.25 * s
    out[1 + j] = (R[j][i] + R[i][j]) / s
    out[1 + k] = (R[k][i] + R[i][k]) / s
    return out


def mat(qt):
    w, x, y, z = qt
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]


def slerp(Ra, Rb, s):
    """Rotation a fraction s of the shortest way from Ra to Rb."""
    qa, qb = quat(Ra), quat(Rb)
    d = sum(a * b for a, b in zip(qa, qb))
    if d < 0:
        qb, d = [-v for v in qb], -d
    if d > 0.9995:
        q = [a + s * (b - a) for a, b in zip(qa, qb)]
    else:
        th = math.acos(d)
        q = [(math.sin((1 - s) * th) * a + math.sin(s * th) * b) / math.sin(th) for a, b in zip(qa, qb)]
    n = math.sqrt(sum(v * v for v in q))
    return mat([v / n for v in q])


def min_jerk(s):
    s = min(max(s, 0.0), 1.0)
    return s * s * s * (10 - 15 * s + 6 * s * s)


def cheb(a, b):
    return max(abs(K.wrap180(x - y)) for x, y in zip(a, b))


def _solve(A, b):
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
    """Joint angles near q0 that put the tool at target (xyz m, angles deg): damped least squares on the arm's own
    forward kinematics (finite differences). Works where ComputeInverseKinematics fails (wrist singularity, joint
    limits nearby). -> (q, position error mm, orientation error deg)."""
    q, Rt = list(q0), rot(*target[3:])

    def error(p):
        return [target[i] - p[i] for i in range(3)] + [w_o * v for v in rot_err(Rt, rot(*p[3:]))]

    for _ in range(iters):
        p = arm.fk(q)
        e = error(p)
        if math.dist(p[:3], target[:3]) * 1000 < 0.1 and ori_err_deg(p, target) < 0.02:
            break
        R0, cols, dr = rot(*p[3:]), [], math.radians(delta)
        for j in range(len(q)):
            qq = list(q)
            qq[j] += delta
            pj = arm.fk(qq)
            cols.append([(pj[i] - p[i]) / dr for i in range(3)] + [w_o * v / dr for v in rot_err(rot(*pj[3:]), R0)])
        J = [[cols[j][i] for j in range(len(q))] for i in range(6)]
        A = [[sum(J[i][k] * J[r][k] for k in range(len(q))) + (lam * lam if i == r else 0.0) for r in range(6)]
             for i in range(6)]
        y = _solve(A, e)
        q = [(q[j] + math.degrees(sum(J[i][j] * y[i] for i in range(6)))) % 360.0 for j in range(len(q))]
    p = arm.fk(q)
    return q, math.dist(p[:3], target[:3]) * 1000, ori_err_deg(p, target)


def solve_pose(arm, target, guess):
    """The arm's inverse kinematics from guess; if it refuses, numeric_ik from guess. -> (q, mm, deg, how)."""
    try:
        q = arm.ik(target, guess)
        p = arm.fk(q)
        pe, oe = math.dist(p[:3], target[:3]) * 1000, ori_err_deg(p, target)
        if cheb(q, guess) < 20.0 and pe < 1.0 and oe < 0.5:
            return q, pe, oe, "arm"
    except Exception:
        pass
    q, pe, oe = numeric_ik(arm, guess, target)
    return q, pe, oe, "numeric"
