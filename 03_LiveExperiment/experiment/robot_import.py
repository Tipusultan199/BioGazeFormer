"""robot_import.py -- turn key poses (ROS joint-waypoint YAML files, radians) into a task recording that
robot_teach.py play, --fast and the experiment (robot_server.py) replay like a hand-guided one.

    ..\\.venv_robot\\Scripts\\python.exe robot_import.py <folder with *_position<k>.yaml> Wave
    ..\\.venv_robot\\Scripts\\python.exe robot_import.py <folder> Wave --speed 20 --no-home

Each file holds joint_names (joint_1 .. joint_6 [, robotiq_85_left_knuckle_joint]) and positions in radians, as
recorded with ROS 2 Kortex (e.g. github.com/madibabaiasl/SafeIntentDetectionPaper, kinova-joint-tasks-main/
kinova_joint_data/TaskN). The poses are taken in the order of the number after "position".

The robot path: Home (robot_tasks/_home.json) -> the key poses -> Home (--no-home: the key poses only). Between two
poses every joint moves the short way round, with a smooth start and stop (minimum jerk) that keeps every joint
under --speed deg/s; the arm comes to a full stop at each key pose ("stops"), as the original player did, also in
--fast replays. The gripper is set from the first pose's knuckle angle (0 = open, about 0.8 rad = closed).
The previous recording of the task, if any, moves to robot_tasks/old/.

--aim objects (or a joint-1 angle in degrees) turns the poses that face away from the first pose (joint 1 more than
30 deg from it, e.g. the swings of a wave) so that their middle faces the objects; their spread is kept. "objects" is
the mean base (joint 1) angle at which the other recorded tasks reach their object (where the hand is slow and away
from Home). For Task5's wave this moves the swings from the robot's side (joint 1 about -91 deg) to the objects
(about -13 deg).
"""
from __future__ import annotations

import argparse
import math
import re
from datetime import datetime
from pathlib import Path

from kinova_arm import TASKS, load_home, load_task, save_task, task_file, wrap180

ARM = [f"joint_{j}" for j in range(1, 7)]
KNUCKLE = "robotiq_85_left_knuckle_joint"
KNUCKLE_CLOSED_RAD = 0.8                       # Robotiq 2F-85 knuckle angle when fully closed


def read_pose_file(path: Path) -> dict:
    """The two lists of a joint-waypoint YAML file (no YAML library needed for this simple format)."""
    out, key = {"joint_names": [], "positions": []}, None
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s.endswith(":") and s[:-1] in out:
            key = s[:-1]
        elif s.startswith("- ") and key:
            v = s[2:].strip()
            out[key].append(float(v) if key == "positions" else v)
    if len(out["joint_names"]) != len(out["positions"]):
        raise ValueError(f"{path.name}: {len(out['joint_names'])} names but {len(out['positions'])} positions")
    return out


def objects_center(skip: str):
    """Mean joint-1 angle (deg, signed) at which the recorded tasks other than `skip` reach their object: per task
    the median over samples where the gripper is slow (< 2 cm/s) and more than 8 cm from Home."""
    home = load_home()
    if home is None or not home.get("pose"):
        raise SystemExit("--aim objects needs the saved Home (robot_teach.py sethome)")
    hp, per_task = home["pose"], {}
    for task in TASKS:
        if task.lower() == skip.lower():
            continue
        rec = load_task(task)
        if rec is None or not rec.get("pose"):
            continue
        t, q, pose = rec["t"], rec["q"], rec["pose"]
        j1 = [wrap180(q[i][0]) for i in range(1, len(t))
              if math.dist(pose[i][:3], pose[i - 1][:3]) / max(t[i] - t[i - 1], 1e-6) < 0.02
              and math.dist(pose[i][:2], hp[:2]) > 0.08]
        if j1:
            per_task[task] = sorted(j1)[len(j1) // 2]
    if not per_task:
        raise SystemExit("--aim objects: no recorded task reaches an object yet")
    return sum(per_task.values()) / len(per_task), per_task


def aim(poses, center: float, away_deg: float = 30.0):
    """Turn the poses whose joint 1 is more than away_deg from the first pose's so that their mean faces `center`."""
    side = [i for i, p in enumerate(poses) if abs(wrap180(p[0] - poses[0][0])) > away_deg]
    if not side:
        return poses, side, None
    mean = sum(wrap180(poses[i][0]) for i in side) / len(side)
    out = [list(p) for p in poses]
    for i in side:
        out[i][0] = (wrap180(poses[i][0]) - mean + center) % 360.0
    return out, side, mean


def min_jerk(s: float) -> float:
    return s * s * s * (10 - 15 * s + 6 * s * s)


def build(poses, speed: float, rate: float = 40.0):
    """Samples (t, q) through the key poses (deg, 0-360), and the times of the stops."""
    t, q, stops, now = [], [], [], 0.0
    for a, b in zip(poses[:-1], poses[1:]):
        d = [wrap180(y - x) for x, y in zip(a, b)]
        far = max(abs(x) for x in d)
        T = max(1.0, 1.875 * far / speed)         # minimum jerk peaks at 1.875 x the mean speed
        n = max(2, int(math.ceil(T * rate)))
        for k in range(0 if not t else 1, n + 1):
            f = min_jerk(k / n)
            t.append(round(now + T * k / n, 4))
            q.append([round((x + f * dx) % 360.0, 4) for x, dx in zip(a, d)])
        now += T
        stops.append(round(now, 4))
    return t, q, stops[:-1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="folder with the *_position<k>.yaml files")
    ap.add_argument("task", help="task name, e.g. Wave")
    ap.add_argument("--speed", type=float, default=25.0, help="peak joint speed between poses, deg/s (default 25)")
    ap.add_argument("--no-home", action="store_true", help="start and end at the first / last key pose, not Home")
    ap.add_argument("--aim", default=None, help="'objects' or a joint-1 angle (deg): where the turned-away poses face")
    a = ap.parse_args()

    files = sorted(Path(a.folder).glob("*.yaml"),
                   key=lambda p: int(m.group(1)) if (m := re.search(r"position(\d+)", p.name)) else -1)
    if not files:
        raise SystemExit(f"no .yaml files in {a.folder}")
    poses, knuckle = [], None
    for p in files:
        d = read_pose_file(p)
        pos = dict(zip(d["joint_names"], d["positions"]))
        missing = [j for j in ARM if j not in pos]
        if missing:
            raise SystemExit(f"{p.name}: no {missing}")
        poses.append([math.degrees(pos[j]) % 360.0 for j in ARM])
        if knuckle is None and KNUCKLE in pos:
            knuckle = pos[KNUCKLE]
    print(f"{len(poses)} key poses from {a.folder}")
    for p, f in zip(poses, files):
        print(f"   {f.name:24s} " + " ".join(f"{wrap180(v):7.1f}" for v in p) + "   (deg, signed)")
    aimed = None
    if a.aim:
        if a.aim.lower() == "objects":
            center, per_task = objects_center(a.task)
            print("objects: joint 1 at the object in " + ", ".join(f"{k} {v:.1f}" for k, v in per_task.items())
                  + f" -> mean {center:.1f} deg")
        else:
            center, per_task = float(a.aim), None
        poses, side, was = aim(poses, center)
        if not side:
            print("--aim: no pose faces away from the first one; nothing turned")
        else:
            print(f"aimed poses {side}: joint 1 mean {was:.1f} -> {center:.1f} deg")
            for i in side:
                print(f"   {files[i].name:24s} joint 1 now {wrap180(poses[i][0]):7.1f} deg")
            aimed = {"center_deg": round(center, 2), "was_deg": round(was, 2), "poses": side,
                     "objects": per_task}

    if not a.no_home:
        home = load_home()
        if home is None or len(home["joints"]) != 6:
            raise SystemExit("no 6-joint Home saved (robot_teach.py sethome), or use --no-home")
        poses = [home["joints"]] + poses + [home["joints"]]
    t, q, stops = build(poses, a.speed)
    task = next((x for x in TASKS if x.lower() == a.task.lower()), a.task)
    grip = 0.0 if knuckle is None else round(min(max(knuckle / KNUCKLE_CLOSED_RAD, 0.0), 1.0), 3)
    rec = {
        "task": task, "recorded": datetime.now().isoformat(timespec="seconds"), "mode": "imported key poses",
        "source": {"folder": str(Path(a.folder).resolve()), "files": [f.name for f in files],
                   "units": "radians (ROS 2 Kortex)", "speed_deg_s": a.speed, "home_added": not a.no_home,
                   "aimed": aimed},
        "arm": {"n_joints": 6}, "rate_hz": 40.0,
        "units": {"q": "deg (0-360, as the arm reports)", "gripper": "% closed"},
        "t": t, "q": q, "pose": [], "gripper": [round(grip * 100, 1)] * len(t), "gripper_current": [],
        "gripper_start": grip, "gripper_events": [], "stops": stops,
    }
    if task_file(task) is not None:
        print(f"note: replacing the current {task} recording (kept in robot_tasks/old/)")
    path = save_task(rec)
    print(f"saved {path}: {t[-1]:.1f} s through {len(stops) + 2} poses with {len(stops)} stops, gripper "
          f"{grip * 100:.0f} % closed")
    print(f"next: ..\\.venv_robot\\Scripts\\python.exe robot_teach.py play {task} --speed 0.5")


if __name__ == "__main__":
    main()
