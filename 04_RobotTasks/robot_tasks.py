"""robot_tasks.py -- the five robot tasks of the BioGazeFormer live study: summary, portable export and figure.

The files in tasks/ are the task trajectories that the study's Kinova Gen3 arm (6 DOF) replayed with the programs in
../03_LiveExperiment. This script reads them with the Python standard library (Python 3.8 or newer); the plot command
also uses matplotlib.

Commands (run from this folder):
  python robot_tasks.py summary                              one line per task
  python robot_tasks.py export [--out portable]              joint angles in radians, gripper commands, tool poses
  python robot_tasks.py plot [--out figures/robot_tasks.png] joint angles and gripper commands of the five tasks

In Python:
  from robot_tasks import load_task, trajectory
  rows = trajectory(load_task("Clock"))   # one dict per sample: t_s, q1_rad ... q6_rad, gripper_command, x_m ... qw

Conventions of the portable files (README.md, "Portable files"):
  joint angles   radians, wrapped to [-pi, pi); the arm reports degrees in 0-360
  gripper        0 = open, 1 = closed
  tool pose      the arm's base frame: x, y, z in metres; orientation as a unit quaternion (x, y, z, w) of
                 R = Rz(theta_z) Ry(theta_y) Rx(theta_x), the Kortex tool angles in degrees
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK_DIR = HERE / "tasks"
TASKS = ("Clock", "Bottle", "Fan", "Plant", "Wave")
ACTIONS = {
    "Clock": "reaches the tabletop clock, closes the gripper on it, opens it and returns",
    "Bottle": "grasps the dropped bottle below the base level, lifts it and releases it 0.57 m away",
    "Fan": "presses the fan's button twice (on, a 3 s wait, off) with a closed gripper",
    "Plant": "picks up the plant pot, carries it 0.26 m sideways at the same height and places it",
    "Wave": "waves toward the objects through eight key poses",
}
BUILT_BY = {"cartesian": "hand guiding", "gamepad": "gamepad", "imported key poses": "joint key poses"}
STILL_DEG = 0.5     # the replay starts at the first and ends at the last movement larger than this (all joints)
TRAJECTORY_COLUMNS = (["t_s"] + [f"q{j}_rad" for j in range(1, 7)]
                      + ["gripper_command", "gripper_measured", "x_m", "y_m", "z_m", "qx", "qy", "qz", "qw"])


# ------------------------------------------------------------------------------------------------ reading
def load_task(name: str, folder: Path = TASK_DIR) -> dict:
    """The study file of one task (tasks/<name>.json)."""
    return json.loads((Path(folder) / f"{name}.json").read_text(encoding="utf-8"))


def load_home(folder: Path = TASK_DIR) -> dict:
    """The Home pose of the study (tasks/_home.json): every task starts there."""
    return json.loads((Path(folder) / "_home.json").read_text(encoding="utf-8"))


def wrap_deg(a: float) -> float:
    """An angle in degrees, wrapped to [-180, 180)."""
    return (a + 180.0) % 360.0 - 180.0


def joints_rad(q_deg) -> list:
    """Joint angles as the arm reports them (degrees, 0-360) -> radians in [-pi, pi)."""
    return [math.radians(wrap_deg(v)) for v in q_deg]


def gripper_commands(rec: dict) -> list:
    """(t, value) pairs: the gripper value at the start of the replay, then every command (0 open .. 1 closed)."""
    out = [(rec["t"][0], float(rec.get("gripper_start", 0.0)))]
    out += [(float(e["t"]), float(e["value"])) for e in sorted(rec.get("gripper_events", []), key=lambda e: e["t"])]
    return out


def gripper_command_at(commands: list, t: float) -> float:
    """The gripper command in force at time t."""
    value = commands[0][1]
    for tc, v in commands:
        if tc > t + 1e-9:
            break
        value = v
    return value


def full_stops(rec: dict) -> list:
    """(t, wait_s) pairs: the arm comes to rest at t and waits wait_s seconds there."""
    out = []
    for st in rec.get("stops", []):
        out.append((float(st), 0.0) if isinstance(st, (int, float)) else (float(st["t"]), float(st.get("wait_s", 0.0))))
    return out


def _moved(a, b, thr: float) -> bool:
    return max(abs(wrap_deg(x - y)) for x, y in zip(a, b)) > thr


def motion_span(rec: dict, still_deg: float = STILL_DEG) -> tuple:
    """First and last sample time of the part that the replay plays (idle time before and after is skipped)."""
    t, q = rec["t"], rec["q"]
    n = len(t)
    i0 = next(i for i in range(n) if _moved(q[i], q[0], still_deg))
    i1 = next(i for i in range(n - 1, -1, -1) if _moved(q[i], q[-1], still_deg))
    return t[max(0, i0 - 1)], t[min(n - 1, i1 + 1)]


def quaternion(theta_x: float, theta_y: float, theta_z: float) -> tuple:
    """Unit quaternion (x, y, z, w) of R = Rz(theta_z) Ry(theta_y) Rx(theta_x); angles in degrees (Kortex tool pose)."""
    hx, hy, hz = (math.radians(a) / 2.0 for a in (theta_x, theta_y, theta_z))
    cx, sx, cy, sy, cz, sz = math.cos(hx), math.sin(hx), math.cos(hy), math.sin(hy), math.cos(hz), math.sin(hz)
    return (sx * cy * cz - cx * sy * sz,
            cx * sy * cz + sx * cy * sz,
            cx * cy * sz - sx * sy * cz,
            cx * cy * cz + sx * sy * sz)


def trajectory(rec: dict) -> list:
    """One dict per sample: time, joint angles (rad), gripper command and measured gripper (0-1), tool pose.

    The quaternion signs are continuous along the trajectory (the first one has w >= 0). A task without recorded tool
    poses (Wave, built from joint key poses) has None in the pose columns.
    """
    commands = gripper_commands(rec)
    pose, grip = rec.get("pose") or [], rec.get("gripper") or []
    rows, prev = [], None
    for k, t in enumerate(rec["t"]):
        row = {"t_s": round(t, 4)}
        for j, v in enumerate(joints_rad(rec["q"][k]), start=1):
            row[f"q{j}_rad"] = round(v, 6)
        row["gripper_command"] = round(gripper_command_at(commands, t), 4)
        row["gripper_measured"] = round(grip[k] / 100.0, 6) if grip else None
        if pose:
            x, y, z, ax, ay, az = pose[k]
            qt = quaternion(ax, ay, az)
            if (prev is None and qt[3] < 0) or (prev is not None and sum(a * b for a, b in zip(qt, prev)) < 0):
                qt = tuple(-c for c in qt)
            prev = qt
            row.update(x_m=x, y_m=y, z_m=z, qx=round(qt[0], 6), qy=round(qt[1], 6), qz=round(qt[2], 6),
                       qw=round(qt[3], 6))
        else:
            row.update(x_m=None, y_m=None, z_m=None, qx=None, qy=None, qz=None, qw=None)
        rows.append(row)
    return rows


def events(name: str, rec: dict) -> list:
    """The time line of one task: replay start and end, gripper commands, full stops."""
    t0, t1 = motion_span(rec)
    out = [{"task": name, "t_s": round(t0, 4), "event": "motion_start", "gripper_command": "", "wait_s": ""}]
    for i, (t, v) in enumerate(gripper_commands(rec)):
        out.append({"task": name, "t_s": round(t, 4), "event": "gripper_start" if i == 0 else "gripper",
                    "gripper_command": v, "wait_s": ""})
    for t, wait in full_stops(rec):
        out.append({"task": name, "t_s": round(t, 4), "event": "stop", "gripper_command": "", "wait_s": wait})
    out.append({"task": name, "t_s": round(t1, 4), "event": "motion_end", "gripper_command": "", "wait_s": ""})
    order = {"gripper_start": 0, "motion_start": 1}
    return sorted(out, key=lambda e: (e["t_s"], order.get(e["event"], 2)))


def summary_row(name: str, rec: dict) -> dict:
    t = rec["t"]
    steps = sorted(b - a for a, b in zip(t, t[1:]))
    t0, t1 = motion_span(rec)
    stops = full_stops(rec)
    return {"task": name, "robot_action": ACTIONS[name], "built_by": BUILT_BY.get(rec.get("mode"), rec.get("mode")),
            "recorded": rec.get("recorded", ""), "samples": len(t),
            "median_step_ms": round(1000 * steps[len(steps) // 2], 1), "recording_s": round(t[-1], 2),
            "motion_start_s": round(t0, 2), "motion_end_s": round(t1, 2),
            "gripper_commands": len(rec.get("gripper_events", [])), "full_stops": len(stops),
            "planned_wait_s": round(sum((w for _, w in stops), 0.0), 2), "tool_pose": "yes" if rec.get("pose") else "no"}


# ------------------------------------------------------------------------------------------------ commands
def _write_csv(path: Path, rows: list, columns: list) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({c: ("" if r.get(c) is None else r.get(c)) for c in columns})


def cmd_summary(folder: Path) -> None:
    print(f"{'Task':7s} {'Built by':16s} {'Samples':>7s} {'Length':>8s} {'Replayed part':>15s}  Gripper commands; stops")
    for name in TASKS:
        rec = load_task(name, folder)
        s = summary_row(name, rec)
        grip = ", ".join(f"{100 * v:.0f} % at {t:.1f} s" for t, v in gripper_commands(rec)[1:]) or "none"
        stops = ", ".join(f"{t:.1f} s" + (f" (wait {w:.0f} s)" if w else "") for t, w in full_stops(rec)) or "none"
        t0, t1 = motion_span(rec)
        span = f"{t0:.1f}-{t1:.1f} s"
        print(f"{name:7s} {s['built_by']:16s} {s['samples']:7d} {rec['t'][-1]:6.1f} s {span:>15s}  {grip}; stops: {stops}")


def cmd_export(folder: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    all_events, summary = [], []
    for name in TASKS:
        rec = load_task(name, folder)
        _write_csv(out / f"{name}_trajectory.csv", trajectory(rec), TRAJECTORY_COLUMNS)
        all_events += events(name, rec)
        summary.append(summary_row(name, rec))
    _write_csv(out / "events.csv", all_events, ["task", "t_s", "event", "gripper_command", "wait_s"])
    _write_csv(out / "tasks_summary.csv", summary, list(summary[0]))
    home = load_home(folder)
    hq = quaternion(*home["pose"][3:])
    if hq[3] < 0:
        hq = tuple(-c for c in hq)
    row = {f"q{j}_deg": v for j, v in enumerate(home["joints"], start=1)}
    row.update({f"q{j}_rad": round(v, 6) for j, v in enumerate(joints_rad(home["joints"]), start=1)})
    row.update(x_m=home["pose"][0], y_m=home["pose"][1], z_m=home["pose"][2],
               qx=round(hq[0], 6), qy=round(hq[1], 6), qz=round(hq[2], 6), qw=round(hq[3], 6))
    _write_csv(out / "home.csv", [row], list(row))
    print(f"wrote {len(TASKS)} trajectories, events.csv, tasks_summary.csv and home.csv to {out}")


def cmd_plot(folder: Path, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    joint_colors = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
    ink, ink2, grid, idle = "#191919", "#666666", "#e7e7e7", "#f2f2f2"
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9.5, "axes.edgecolor": "#c2c2c2",
                         "axes.linewidth": 0.8, "xtick.color": ink2, "ytick.color": ink2,
                         "axes.labelcolor": ink2, "svg.fonttype": "none"})
    recs = {name: load_task(name, folder) for name in TASKS}
    tmax = math.ceil(max(r["t"][-1] for r in recs.values()) / 5.0) * 5.0
    fig, axes = plt.subplots(2, len(TASKS), figsize=(13.5, 5.4), sharex=True, sharey="row",
                             gridspec_kw={"height_ratios": [3, 1.25], "hspace": 0.12, "wspace": 0.08})
    for c, name in enumerate(TASKS):
        rec = recs[name]
        t = rec["t"]
        t0, t1 = motion_span(rec)
        q = [[wrap_deg(v) for v in row] for row in rec["q"]]
        cmds = gripper_commands(rec)
        ax, axg = axes[0][c], axes[1][c]
        for a in (ax, axg):
            a.axvspan(0, t0, color=idle, lw=0, zorder=0)
            a.axvspan(t1, t[-1], color=idle, lw=0, zorder=0)
            a.grid(True, color=grid, lw=0.8, zorder=0.5)
            a.set_axisbelow(True)
            for side in ("top", "right"):
                a.spines[side].set_visible(False)
            for tc, _ in cmds[1:]:
                a.axvline(tc, color=ink2, lw=1.1, ls=(0, (4, 3)), zorder=1)
            for ts, _ in full_stops(rec):
                a.axvline(ts, color=ink2, lw=0.8, ls=(0, (1, 2.5)), zorder=1)
        for j in range(6):
            ax.plot(t, [row[j] for row in q], color=joint_colors[j], lw=1.6, solid_joinstyle="round",
                    solid_capstyle="round", zorder=2)
        gx = [t[0]]
        gy = [100 * cmds[0][1]]
        for tc, v in cmds[1:]:
            gx += [tc, tc]
            gy += [gy[-1], 100 * v]
        gx.append(t[-1])
        gy.append(gy[-1])
        axg.plot(gx, gy, color=ink, lw=1.6, solid_joinstyle="round", zorder=2)
        ax.set_title(name, fontsize=12, fontweight="bold", color=ink, loc="left", pad=6)
        ax.set_ylim(-180, 180)
        ax.set_yticks([-180, -90, 0, 90, 180])
        axg.set_ylim(-5, 105)
        axg.set_yticks([0, 50, 100])
        axg.set_xlim(0, tmax)
        axg.set_xticks(range(0, int(tmax) + 1, 10))
        axg.set_xlabel("time (s)")
    axes[0][0].set_ylabel("joint angle (deg)")
    axes[1][0].set_ylabel("gripper (% closed)")
    keys = [Line2D([], [], color=joint_colors[j], lw=2, label=f"J{j + 1}") for j in range(6)]
    keys += [Line2D([], [], color=ink, lw=2, label="gripper command"),
             Line2D([], [], color=ink2, lw=1.1, ls=(0, (4, 3)), label="gripper command time"),
             Line2D([], [], color=ink2, lw=0.8, ls=(0, (1, 2.5)), label="full stop"),
             Patch(color=idle, label="before and after the replayed part")]
    fig.legend(handles=keys, loc="upper center", ncol=len(keys), frameon=False, fontsize=9, handlelength=1.8,
               columnspacing=1.2, bbox_to_anchor=(0.5, 1.0))
    fig.subplots_adjust(left=0.06, right=0.995, top=0.86, bottom=0.11)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170, facecolor="white")
    print(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=("summary", "export", "plot"))
    ap.add_argument("--tasks", type=Path, default=TASK_DIR, help="folder with the task files (default: tasks/)")
    ap.add_argument("--out", type=Path, default=None,
                    help="export: output folder (default: portable/); plot: image file (default: figures/robot_tasks.png)")
    a = ap.parse_args()
    if a.command == "summary":
        cmd_summary(a.tasks)
    elif a.command == "export":
        cmd_export(a.tasks, a.out or HERE / "portable")
    else:
        cmd_plot(a.tasks, a.out or HERE / "figures" / "robot_tasks.png")


if __name__ == "__main__":
    main()
