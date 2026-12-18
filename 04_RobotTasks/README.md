# 04 · Robot tasks

Part of the [BioGazeFormer repository](../README.md).

The five tasks that the Kinova Gen3 arm performed in the closed-loop study: **Clock, Bottle, Fan, Plant and Wave**.
Each task is a fixed joint trajectory with its gripper commands, recorded on the study's arm and replayed whenever the
decoder selected that task. The study files replay directly on a Kinova Gen3 with the programs in
[`03_LiveExperiment`](../03_LiveExperiment), and the portable copies in radians serve other robots, simulators and
motion analyses.

<p align="center">
  <img src="figures/robot_tasks.png" width="100%" alt="Joint angles and gripper commands of the five robot tasks">
</p>
<p align="center"><sub>Joint angles J1–J6 (top) and gripper command (bottom) of each task. Dashed lines: gripper
commands; dotted lines: full stops; gray: the idle time before and after the part that a replay plays.</sub></p>

## The five tasks

| Task | What the arm does | Built by | Recording | Gripper commands | Execution in the study |
|---|---|---|---|---|---|
| Clock | reaches the tabletop clock, closes the gripper on it, opens it and returns | hand guiding | 27.5 s | close to 26 % at 15.0 s, open at 16.2 s | 34.5 s (29) |
| Bottle | grasps the dropped bottle 0.20 m below the base level, lifts it and releases it 0.57 m away, with level fingers | gamepad | 44.7 s | close to 30 % at 17.7 s, open at 32.0 s | 59.1 s (42) |
| Fan | presses the fan's button twice with a closed gripper: fan on, a 3 s wait one inch above the button, fan off | gamepad | 33.2 s | close to 99 % at 10.1 s | 39.7 s (47) |
| Plant | picks up the plant pot, carries it 0.26 m sideways at its pick-up height and places it | gamepad | 36.6 s | close to 31 % at 12.0 s, open at 23.6 s | 29.7 s (93) |
| Wave | waves toward the objects through eight key poses, from Home back to Home | joint key poses | 33.3 s | none | 39.2 s (118) |

*Execution in the study* is the median time from the start command until the arm was back at Home, over every
execution in the eight study sessions (number of executions in brackets). The arm's trajectory speed limit of 25° per
second per joint sets the pace of the faster parts of a replay. Bottle and Plant move their object: place it back on
its spot before each replay.

## Contents

```
04_RobotTasks/
├── tasks/                       the study files, as the replay programs read them
│   ├── <Task>.json, <Task>.csv  one recording per task (Clock, Bottle, Fan, Plant, Wave)
│   ├── _home.json               the Home pose; every task starts there
│   └── sources/Task5_wave/      the eight ROS 2 key-pose files behind Wave
├── portable/                    the tasks in radians, with gripper commands and tool poses
│   ├── <Task>_trajectory.csv    one row per sample
│   ├── events.csv               replay start and end, gripper commands and full stops
│   ├── tasks_summary.csv        one row per task
│   └── home.csv                 the Home pose
├── figures/robot_tasks.png      the figure above
└── robot_tasks.py               summary and export (standard library); figure (matplotlib)
```

The files in `tasks/` are identical to `03_LiveExperiment/experiment/robot_tasks/`, the folder that the replay
programs use.

## Study files (`tasks/`)

Each `<Task>.json` holds one recording:

| Field | Contents |
|---|---|
| `t` | time of each sample from the start of the recording (s); samples are about 25 ms apart (`rate_hz` holds the requested rate) |
| `q` | joint angles J1–J6 in degrees, as the arm reports them (0–360) |
| `pose` | tool pose in the arm's base frame: x, y, z (m) and θx, θy, θz (deg), with R = Rz(θz)·Ry(θy)·Rx(θx); Wave has none |
| `gripper` | measured gripper position during the recording (% closed) |
| `gripper_current` | gripper motor current during the recording (A) |
| `gripper_start` | gripper command at the start of a replay (0 open … 1 closed) |
| `gripper_events` | gripper commands of the replay, `{"t": s, "value": 0…1}` |
| `stops` | full stops of the replay (s); an entry `{"t": s, "wait_s": s}` also waits there |
| `edited` | the refinements applied after the recording ([How the tasks were made](#how-the-tasks-were-made)) |
| `task`, `recorded`, `mode`, `arm`, `units` | task name, recording time, how the task was built, the arm, units |
| `source` | Wave: its key-pose files and how they were combined |

`<Task>.csv` holds the same samples in columns: `t`, `q1_deg` … `q6_deg`, `gripper_pct`, `x_m`, `y_m`, `z_m`,
`theta_x_deg`, `theta_y_deg`, `theta_z_deg`.

A replay moves the gripper to `gripper_start`, brings the arm slowly to the first pose, and plays the recording from
its first to its last movement as angular waypoints, with a gripper command or a full stop wherever the recording has
one; the arm then returns Home. The `gripper` trace shows the recording itself, and `gripper_events` holds the
commands after the refinements (Bottle, for example, closes to 30 % in a replay).

## Portable files (`portable/`)

`<Task>_trajectory.csv` has one row per sample:

| Column | Contents |
|---|---|
| `t_s` | time from the start of the recording (s) |
| `q1_rad` … `q6_rad` | joint angles in radians, wrapped to [−π, π): the joint positions of the ROS 2 Kortex driver (no joint crosses ±π in these tasks, so every column is continuous) |
| `gripper_command` | the gripper command in force (0 open … 1 closed) |
| `gripper_measured` | measured gripper position during the recording (0 … 1) |
| `x_m`, `y_m`, `z_m` | tool position in the arm's base frame (m), z pointing up |
| `qx`, `qy`, `qz`, `qw` | tool orientation as a unit quaternion, with signs continuous along the trajectory |

Wave was built from joint key poses, so its pose columns are empty. `events.csv` gives the time line of every task:
`gripper_start`, `motion_start` (the first movement, where a replay starts), `gripper` (a command), `stop` (a full
stop, with `wait_s`) and `motion_end`. `python robot_tasks.py export` rebuilds the folder from `tasks/`.

The joints are numbered from the base (J1) to the wrist (J6); the ROS 2 Kortex description names them `joint_1` …
`joint_6`. On the study's 6-DOF Gen3, J2, J3 and J5 have the position limits ±128.9°, ±147.8° and ±120.3°, and J1, J4
and J6 turn without limit. Clock (J3, down to −148.7° at 23.4–23.9 s) and Bottle (J5, up to 120.4° at 21.9–23.2 s)
pass these limits by less than 1°, as hand guiding and the gamepad allow. The files keep the recorded values; the
replay programs hold such a joint 0.3° inside its limit (`kinova_arm.py`), and a replay on another robot or in a
simulator can clamp it the same way.

## Use the tasks

### In Python

```python
from robot_tasks import load_task, trajectory, gripper_commands

rec = load_task("Plant")
rows = trajectory(rec)          # one dict per sample, with the columns of the portable CSV
print(gripper_commands(rec))    # [(0.025, 0.009), (12.006, 0.306), (23.602, 0.009)]
```

The portable files load with any CSV reader, for example `pandas.read_csv("portable/Plant_trajectory.csv")`.

```bash
# one line per task: length, replayed part, gripper commands, stops
python robot_tasks.py summary
```

### On a Kinova Gen3

The programs in [`03_LiveExperiment`](../03_LiveExperiment) replay the tasks over Ethernet; its README covers the
setup (`setup_robot_env.ps1` and the arm's network address). From `03_LiveExperiment\experiment`:

```powershell
# the five tasks (offline)
..\.venv_robot\Scripts\python.exe robot_teach.py list
# move to the study's Home pose
..\.venv_robot\Scripts\python.exe robot_teach.py home
# replay at half speed, then Home
..\.venv_robot\Scripts\python.exe robot_teach.py play Clock --speed 0.5
```

The tasks reach the objects where the study placed them. Arrange the objects to match, and run each task once at half
speed with the emergency stop in hand. `robot_teach.py sethome` saves a Home pose of your own, and
`robot_teach.py record <Task>` records a new task.

### On other robots and in simulation

- Use `t_s` as the time line; a scale factor gives a slower or faster replay.
- Start each task at the Home pose (`portable/home.csv`, also the first row of every trajectory) and return there
  after the last row, as the study's arm did.
- Send the gripper commands at the times in `events.csv`, and come to rest at each `stop` for `wait_s` seconds.
- For a robot with another kinematic structure, the tool poses (`x_m` … `qw`) describe the motion in Cartesian space;
  Wave is defined in joint space.

## How the tasks were made

Clock, Bottle, Fan and Plant were recorded on 19 October 2026 with `robot_teach.py`: Clock by hand guiding, the other
three with a gamepad, each from the Home pose. The tools in `03_LiveExperiment/experiment/robot_edit` then refined
them with the arm's own kinematics, and each file lists its changes under `edited`:

| Task | Refinement | Tool |
|---|---|---|
| Clock | grasp 2.54 cm lower, same orientation | `lower_grasp.py` |
| Bottle | grasp 2.54 cm lower; gripper closes to 30 %; fingers level from the grasp to the release | `lower_grasp.py`, `level_gripper.py` |
| Fan | a double press from the button position: down 2 in, up 1 in, a 3 s wait, down again, up 2 in, then the recorded way back | `fan_press.py` |
| Plant | carried in a straight line at the pick-up height (0.511 m) and released at that height | `carry_level.py` |

Wave (16 October 2026) combines the eight key poses of Task 5 of
[SafeIntentDetectionPaper](https://github.com/madibabaiasl/SafeIntentDetectionPaper/tree/main/kinova-joint-tasks-main/kinova_joint_data/Task5)
(ROS 2 Kortex joint files, copied to `tasks/sources/Task5_wave/`). `robot_import.py` joined them into Home → poses →
Home with minimum-jerk moves at a peak of 25° per second and a full stop at each pose, and turned the four waving
poses toward the objects (joint 1 centered at −13.0°).

## License and citation

The task files are part of this repository and released under its [MIT License](../LICENSE). When you use them, please
cite the paper ([BibTeX](../README.md#citation)) and, for Wave, the source repository above.
