# 03 · Live experiment

Part of the [BioGazeFormer repository](../README.md).

Code of the closed-loop experiment. A participant wears EEG, EMG and eye-tracking sensors. Every 0.248 s the decoder
(BioGazeFormer) estimates which of five tasks the participant intends, or rest, and whether an uncertain estimate comes
from a failing sensor or from unclear intent. A Kinova Gen3 arm follows a cause-aware rule:

| Decoder state | Arm |
|---|---|
| a sensor is failing | STOP; the operator sees which sensor to check |
| intent unclear or changing | HOLD: wait for the participant |
| intent clear for 3 windows in a row (0.75 s) | ACT: perform the task, then return Home |

The folder also contains the tools that recorded the arm's five tasks (Clock, Bottle, Fan, Plant, Wave) and the code
of the paper's live tables. It includes the three trained fold models that the live system used (trained with
[`02_Model`](../02_Model)), so the live system runs directly from this folder.

## Contents

```
setup_env.ps1, requirements.txt   .venv: decoder, session, trials, dashboard, analysis
setup_robot_env.ps1               .venv_robot: the arm programs (Kinova's API uses protobuf 3)
experiment/                       all programs; run them from this folder
  preflight.py                      read-only checks before a session
  live_session.py                   window 2: sensors and live decoder for a whole session
  dashboard.py                      window 3: live view in the browser (dashboard.html)
  run_trial.py                      window 4: runs the trials one by one
  robot_server.py                   window 1: the arm during the experiment
  robot_teach.py                    record, replay and test the arm's tasks; set and go to Home
  robot_import.py                   build a task from key poses (ROS 2 Kortex joint YAML files)
  kinova_arm.py                     the arm: connection, trajectory checks, replay
  robot_tasks/                      the five recorded tasks and the Home pose of the study (../04_RobotTasks)
  robot_edit/                       tools that refine a recorded task with the arm's own kinematics
  realtime_*.py, v4_decoder.py, decision.py, run_preprocessing.py, policies.py, robot.py,
  neon_recording.py, run_experiment.py
                                    the decoder, the stream readers, the robot rules, the protocol
  live_analysis.py                  the analysis of recorded sessions (definitions in its docstring)
  paper_tables.py                   the paper's live decoding and robot tables from a folder of sessions
  make_run_sheets.py                printable run sheet (trial order, cues, faults) per participant
  neon_gaze_video.py                the phone's scene video with the gaze circle, cut per trial
  place_window.py                   places the NIC2 window on one side of the screen
model/                            BioGazeFormer code (a copy of ../02_Model, so this folder runs on its own)
  weights/                          3 fold models (folds 1-3, seed 42), their normalization statistics and the
                                    channel schema (EEG 8, EMG 4, eye tracking 33)
preprocessing/notebooks/          Phase 1A, 1B, 4 and 5 notebooks (the same files as in ../01_Preprocessing); the
                                  live decoder runs their code cells, so live windows come from the same code as
                                  the training windows
```

A session writes everything to `Live/` next to `experiment/` (created on first use).

## Requirements

- **PC:** Windows 10 or 11 (spoken cues use Windows speech), Python 3.12 from python.org with the `py` launcher,
  speakers, and two network connections: one to the eye tracker's phone (Wi-Fi or LAN) and a second Ethernet port for
  the arm. The decoder runs on the CPU (about 8 ms per window per model).
- **Robot arm:** Kinova Gen3 with a gripper (the study used the 6-DOF arm).
- **Eye tracker:** Pupil Labs Neon with the Neon Companion app on its phone, on the same network as the PC.
- **EMG and EEG through iMotions** with Event Forwarding. The decoder reads `Biosignalsplux` (EMG, 4 channels) and
  `Lab Streaming Layer/EEG` (8 channels; the study streamed a Neuroelectrics headset from NIC2 over LSL). For other
  devices, adapt `parse_imotions_line` in `experiment/realtime_streams.py`.

## Installation

In PowerShell, in this folder:

```powershell
powershell -ExecutionPolicy Bypass -File setup_env.ps1
powershell -ExecutionPolicy Bypass -File setup_robot_env.ps1
cd experiment
..\.venv_robot\Scripts\python.exe robot_teach.py list      # lists the five recorded tasks (offline)
..\.venv\Scripts\python.exe preflight.py --name Test       # check 2 reports OK when the decoder loads
```

Before the devices are connected, preflight marks NIC2, the arm, the phone and iMotions as CHECK; check 2, the
decoder, reports OK.

## One-time device setup

1. **Arm network.** Plug the arm into the second Ethernet port and give that port the fixed address `192.168.1.11`,
   mask `255.255.255.0`. The arm is `192.168.1.10` (another address: `--ip` or the `KINOVA_IP` environment variable).
2. **iMotions.** Connect the EMG (Biosignalsplux) and the EEG (LSL). In Global Settings > API, switch Event Forwarding
   on: TCP, port 8088, "Outside slideshow".
3. **Eye tracker.** Open the Companion app with the glasses plugged in and read the phone's IP address in the app.
4. **EEG software.** Keep exactly one copy of NIC2 open, with its LSL outlet on.

## Part 1: recording the robot's tasks

From `experiment\`, with the emergency stop in hand whenever the arm moves (Ctrl+C stops the arm):

```powershell
..\.venv_robot\Scripts\python.exe robot_teach.py status           # read-only: joints, gripper, state
..\.venv_robot\Scripts\python.exe robot_teach.py sethome          # save the current pose as Home
..\.venv_robot\Scripts\python.exe robot_teach.py home             # send the arm Home (asks first)
..\.venv_robot\Scripts\python.exe robot_teach.py record Clock     # record a task by hand guiding
..\.venv_robot\Scripts\python.exe robot_teach.py play Clock --speed 0.5   # replay at half speed, then Home
```

Recording starts at Home. While recording, `c` / `o` close / open the gripper by 1 % (`C` / `O`: 10 %), Enter saves
and `x` discards. Each task is saved as `robot_tasks/<Task>.json` (and `.csv`); the take it replaces moves to
`robot_tasks/old/`. Two further ways to build or refine a task:

- `robot_import.py <folder> Wave` builds a task from ROS 2 Kortex joint-waypoint YAML files (the study's Wave task,
  from `robot_tasks/sources/Task5_wave/`, with `--aim -13.01`).
- `robot_edit\` holds four refinement tools. Run them from that folder with
  `..\..\.venv_robot\Scripts\python.exe -I <tool> ...`; each tool runs as a dry run, and `--save` writes the result:
  `lower_grasp.py Clock 0.0254` lowers the grasp, `level_gripper.py Bottle` keeps the fingers level,
  `carry_level.py Plant` carries the object at its pick-up height, and `fan_press.py Fan --down 0.0508 --lift 0.0254`
  makes a clean double press.

Bottle and Plant move their object: place it back on its spot before each replay and each trial.

[`04_RobotTasks`](../04_RobotTasks) documents the five tasks of the study: what each task does, the file formats,
and portable copies in radians with tool poses for other robots and simulators.

## Part 2: running the experiment

### Protocol

Each participant completes two parts, each with its own trial plan:

| Part | Sensors | Trials |
|---|---|---|
| 1, `--sensors all --practice` | EEG + EMG + eye tracking | 8 practice + 33: A 13, B 11, C 6, D 3 |
| 2, `--sensors noEEG` | EMG + eye tracking (EEG decoded as absent) | 22: A 12, B 6, C 2, D 2 |

Blocks: A clear intent (each task twice, and rest), B changing intent (deliberation between objects, change of mind),
C sensor fault, D sensor fault and changing intent. The plan is drawn from the participant's name, in random order
within each block, so the same name always gives the same plan and a stopped part resumes where it stopped.
`make_run_sheets.py P01` writes a printable sheet of the plan for the operator, kept out of the participant's view.

The participant hears every cue: "Look around", then a task name (perform it at once until two low beeps), "Rest",
"Look between A and B" (until one task name is announced), or "Switch to X". In fault trials, the operator disturbs
one sensor when the screen shows APPLY FAULT and presses Enter (lifting one EMG electrode, lifting the EEG cap, or
pushing the glasses up onto the forehead), and restores it at REMOVE FAULT. The arm follows the cause-aware rule; the
analysis replays the paper's two other policies (confidence only, always act) on the same recorded windows.

### Before the participant arrives

Switch on the arm, the speakers, the EMG, iMotions and, for part 1, NIC2; open the Companion app. Then, from
`experiment\`:

```powershell
..\.venv\Scripts\python.exe preflight.py --phone <PHONE_IP> --name P01                 # part 1
..\.venv\Scripts\python.exe preflight.py --phone <PHONE_IP> --name P01 --part noEEG    # part 2
```

### The four windows

Open four PowerShell windows in `experiment\` and start them in this order, each once the previous one is ready:

| Window | Command | Ready when |
|---|---|---|
| 1 arm | `..\.venv_robot\Scripts\python.exe robot_server.py` | `waiting for run_experiment.py on 127.0.0.1:9999` |
| 2 session | `..\.venv\Scripts\python.exe live_session.py --name P01 --sensors all --phone <PHONE_IP> --practice` | `READY` |
| 3 dashboard | `..\.venv\Scripts\python.exe dashboard.py` | http://localhost:8770 opens |
| 4 trials | `..\.venv\Scripts\python.exe run_trial.py --loop` | the first trial card |

For part 2, use `--sensors noEEG` in window 2, without `--practice`. Window 4 shows a card for each trial; press Enter
when the participant is at rest and the arm is Home. After each trial, Enter keeps it, `r` repeats it (the analysis
counts the last attempt) and `q` stops. After the last trial, press **q in window 2** and wait for the analysis
(1-2 min); then press Ctrl+C in windows 1 and 3.

### Session outputs

```
Live/subjects/<name>/                 plan.csv, progress.csv (every attempt), subject.json
Live/sessions/<date>_live_<name>/     events.csv (trial starts, cues, faults, arm actions), windows.csv (every decoder
                                      window), trials.csv, raw/ (all streams), session.json
Live/analysis/                        the analysis written at the end of each session (live_analysis.py)
```

Corrections to a recording go into `corrections.csv` in the session folder (format in `live_analysis.py`); the
recorded files stay unchanged.

## The paper's live tables

```powershell
..\.venv\Scripts\python.exe paper_tables.py --sessions <folder with the session folders> --out <output folder>
```

`--sessions` is `..\Live\sessions`, or the recordings of the paper (`BioGazeFormer_LiveData`). For each part (all
three sensors; without EEG), the script writes the live decoding table (one row per participant) to
`table14_<part>.csv` and the robot table (the three policies) to `table15_<part>.csv`, both tables to `tables.md`,
their LaTeX rows to `tables_rows.tex`, and the analysis to `analysis/`. It applies the paper's rules: the last attempt
of each trial counts, practice trials count with the block of their type, an execution of the cued task counts as
correct at any time, and rates per minute count from each trial's start until the arm is back Home. A session folder
needs `raw/` or `emg_onsets.csv` (the movement onsets, saved from `raw/` with
`live_analysis.py --session <folder> --write-onsets`).

## Simulation mode

- `..\.venv_robot\Scripts\python.exe robot_server.py --fake` answers like the arm; `--robot sim` in window 2
  simulates the arm inside the session.
- `..\.venv\Scripts\python.exe live_session.py --name Rehearsal --simulate ..\Live\sessions\<session> --robot sim`
  streams a recorded session's `raw/` folder into the decoder in real time; run `run_trial.py --loop` against it.

## Operating notes

| Message or observation | Action |
|---|---|
| Every task returns `INVALID_JOINT_POSITION (joint 5 ...)` | The arm is away from Home (moved by hand past a joint limit): run `robot_teach.py home`. |
| ET `NO DATA` and health `glasses not worn` | The status clears once the participant wears the glasses. |
| `glasses IMU stopped` or IMU rate 0/s | Unplug the glasses from the phone for 5 s and plug them back in. |
| `EMG saturated (electrodes off skin?)` | Normal before the electrodes are attached; afterwards, check the ground electrode first. |
| EEG missing or flat | Keep exactly one NIC2 open; after a NIC2 restart, switch the LSL EEG sensor in iMotions off and on. |
| `robot_server.py is not running on 127.0.0.1:9999` | Start window 1 before window 2, or use `--robot sim`. |
| The arm is silent at 192.168.1.10 | Allow about a minute after power-on; check 192.168.1.11 on the second port. |

## Participant data

`Live/` holds the participants' recordings, plans and analyses and stays on the experiment PC: `.gitignore` keeps it
out of the repository.
