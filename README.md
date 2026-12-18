# BioGazeFormer

**Sensor Fault or Unclear Intent? Reliability-Supervised Evidential Fusion of EEG, EMG and Eye Tracking for Human–Robot Interaction**

Tipu Sultan<sup>1</sup>, Param Sangani<sup>2</sup>, Guangping Liu<sup>1</sup>, Hadi Akbarpour<sup>2</sup>, Madi Babaiasl<sup>1</sup>

<sup>1</sup> Aerospace and Mechanical Engineering Department, Saint Louis University, St. Louis, MO, USA<br>
<sup>2</sup> Computer Science Department, Saint Louis University, St. Louis, MO, USA

[![Documentation](https://img.shields.io/badge/Documentation-website-0b7a5c)](https://tipusultan199.github.io/BioGazeFormer/)
[![Project page](https://img.shields.io/badge/Project_page-video_and_results-1f6feb)](https://tipusultan199.github.io/projects/information-fusion.html)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab)](#installation)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)](#installation)
[![License: MIT](https://img.shields.io/badge/License-MIT-2ea44f)](LICENSE)

This repository contains the code behind the experiments and results of the paper: preprocessing of the EEG, EMG
and eye-tracking recordings, the BioGazeFormer model with all comparison models and analyses, the closed-loop
experiment in which a Kinova Gen3 robot arm responds to the decoder in real time, and the arm's five task
trajectories. The [documentation website](https://tipusultan199.github.io/BioGazeFormer/) walks through every part,
and the [project page](https://tipusultan199.github.io/projects/information-fusion.html) shows a video of the live
study.

## Overview

BioGazeFormer predicts which of five tasks a person intends to perform (clock, bottle, fan, plant, wave), or rest,
from electroencephalography (EEG), electromyography (EMG) and eye tracking (ET). It reads 2-s windows, a new one every
0.248 s, and fuses the evidence of the three sensors, each weighted by its estimated reliability. Two flags explain an
uncertain prediction:

- **Sensor flag.** Reliability scores, trained on controlled sensor faults of known severity, identify the sensor to
  check.
- **Intent flag.** Trained on windows that span movement onset, it marks changing intent.

With these flags, a robot selects its response: **STOP** and request a sensor check, **HOLD** and wait for the person,
or **ACT** and perform the task.

<p align="center">
  <img src="docs/figures/architecture.jpg" width="92%" alt="BioGazeFormer architecture">
</p>
<p align="center"><sub>BioGazeFormer: an encoder and a reliability network for each sensor, evidential fusion, and
the two flags that select the robot's response.</sub></p>

## Results

| Evaluation | Result |
|---|---|
| Six-class balanced accuracy on clean data, leave-one-subject-out cross-validation with 22 participants | **86.7 %** |
| Sensor damage against clean rest-to-task transitions, AUROC for fault types used in training / held-out types | **0.90 / 0.74** (0.58 without fault supervision) |
| Correct cause in the least confident quarter of windows, balanced accuracy | **85.4 %** (confidence alone: 54.6 %) |
| Eight independent participants, fine-tuning with five labeled trials per class from the same session | **83.8 % → 94.4 %** mean balanced accuracy |
| Closed-loop study with four additional participants: cued task executed, task trials with intact sensors | **79.5 %** with all three sensors, **70.3 %** without EEG |
| Inference time per window, one model | **8.1 ms** on a CPU (four threads), **6.3 ms** on a GPU |

## Repository structure

```
BioGazeFormer/
├── 01_Preprocessing/     raw recordings → synchronized, labeled and filtered 2-s windows (Phase 1A–5)
├── 02_Model/             models, training, evaluation, statistics, tables and figures of the paper
├── 03_LiveExperiment/    real-time decoder with trained weights, Kinova Gen3 control, protocol, session analysis
├── 04_RobotTasks/        the arm's five tasks: joint trajectories, gripper commands and tool poses (JSON, CSV)
├── docs/                 documentation website (GitHub Pages) and the figures shown on this page
├── CITATION.cff          citation metadata
└── LICENSE
```

Each folder has its own README with the setup steps and a description of every script.

## Pipeline

<p align="center">
  <img src="docs/figures/offline_pipeline.jpg" width="92%" alt="Offline data pipeline">
</p>
<p align="center"><sub>Offline pipeline: recording through iMotions, synchronization, movement labels, windowing,
filtering, and the crossed evaluation of steady and changing intent on clean and damaged data.</sub></p>

| Stage | Folder | Input | Output |
|---|---|---|---|
| Preprocessing | [`01_Preprocessing`](01_Preprocessing) | raw recordings, one CSV file per trial | 2-s windows, 22 cross-validation folds, calibration and test splits |
| Modeling | [`02_Model`](02_Model) | preprocessing outputs | predictions of every model under every sensor condition; statistics, tables and figures |
| Live experiment | [`03_LiveExperiment`](03_LiveExperiment) | live EEG, EMG and eye-tracking streams | session recordings; live decoding and robot tables |
| Robot tasks | [`04_RobotTasks`](04_RobotTasks) | recordings on the study's arm | the five task trajectories, with portable copies in radians |

## Installation

The preprocessing and model code run with Python 3.10 or newer:

```bash
pip install -r 01_Preprocessing/requirements.txt -r 02_Model/requirements.txt
```

Model training uses a CUDA build of PyTorch. The live experiment runs on Windows 10 or 11 with Python 3.12;
`03_LiveExperiment/setup_env.ps1` and `03_LiveExperiment/setup_robot_env.ps1` build its two environments.

## Reproducing the paper

### Model tables and figures (CPU, about 11 minutes)

1. Download `BioGazeFormer_Model_Output` and `BioGazeFormer_Preprocessing_Output` ([Data](#data)). From the
   preprocessing outputs, the model code reads the window manifest
   `Phase5_Output/_dataset_v1/phase5_windows_v1/phase5_window_manifest.csv`.
2. In `02_Model/config.py`, set `MODEL_OUTPUT_ROOT` and `PREPROCESSING_OUTPUT_ROOT` to the two folders.
3. Run:

   ```bash
   cd 02_Model
   python config.py            # checks the inputs
   python reproduce_paper.py
   ```

`reproduce_paper.py` recomputes the statistics, the LaTeX rows of the model tables, the model figures and the eleven
prespecified success criteria from the saved predictions of every trained model, and writes them to
`MODEL_OUTPUT_ROOT/results`. [`02_Model/README.md`](02_Model/README.md) lists the file behind each table and figure.

### Live decoding and robot tables

After `setup_env.ps1` (see [`03_LiveExperiment`](03_LiveExperiment)):

```powershell
cd 03_LiveExperiment\experiment
..\.venv\Scripts\python.exe paper_tables.py --sessions <BioGazeFormer_LiveData folder> --out <output folder>
```

The script analyzes the eight recorded sessions and writes the live decoding table and the robot table for both parts
(all three sensors; without EEG) as CSV, Markdown and LaTeX rows.

### Full pipeline from the raw data

1. **Preprocessing.** Set the two folders in `01_Preprocessing/config.py` and run the six notebooks in order (about
   three hours on a desktop computer).
2. **Modeling.** On a SLURM cluster with GPUs, set three lines in `02_Model/slurm/env.sh` and run
   `bash slurm/submit_all.sh` from `02_Model`. The jobs export the extra windows, train every model on the 22 folds,
   test the eight independent participants, measure the timing, run the adaptation and negative-control experiments,
   and write the tables and figures.
3. **Live experiment.** [`03_LiveExperiment/README.md`](03_LiveExperiment/README.md) covers the devices, the recording
   of the robot tasks and the session protocol.

## Data

| Package | Contents | Size | Used by |
|---|---|---|---|
| `BioGazeFormer_RawData` | Raw recordings, one CSV file per trial: `Data/` (22 participants, 1,824 trials) and `Adaptation_Data/` (8 independent participants, 663 trials) | 8.0 GB | `01_Preprocessing` |
| `BioGazeFormer_Preprocessing_Output` | Outputs of the six preprocessing notebooks | 16 GB | `02_Model` |
| `BioGazeFormer_Model_Output` | Extra windows, predictions of every trained model, results | 7.2 GB | `02_Model` |
| `BioGazeFormer_LiveData` | Eight closed-loop sessions: four participants, each with all three sensors and without EEG | 8.6 GB | `03_LiveExperiment` |

The de-identified data are available on request through the
[MIRA study data folder](https://sluedu-my.sharepoint.com/shared?id=%2Fpersonal%2Fmadi%5Fbabaiasl%5Fslu%5Fedu%2FDocuments%2FMIRA%20study%20related%2FInformation%20Fusion%202026&listurl=%2Fpersonal%2Fmadi%5Fbabaiasl%5Fslu%5Fedu%2FDocuments&viewid=a9ef8df2%2D4713%2D4cc4%2D9d88%2D1914d4d1bf89),
and a permanent public archive will accompany the published article. The protocol was approved by the Saint Louis
University Institutional Review Board (Federalwide Assurance FWA00005304), and all participants gave written informed
consent.

## Robot tasks

[`04_RobotTasks`](04_RobotTasks) holds the five trajectories that the Kinova Gen3 arm replayed in the closed-loop
study (Clock, Bottle, Fan, Plant and Wave), each with its gripper commands: the study files for a Kinova Gen3, and
portable copies in radians with tool poses for other robots and simulators. The
[robot tasks page](https://tipusultan199.github.io/BioGazeFormer/robot-tasks.html) shows each task in an interactive
viewer.

<p align="center">
  <img src="04_RobotTasks/figures/robot_tasks.png" width="92%" alt="Joint angles and gripper commands of the five robot tasks">
</p>

## Live-experiment hardware

- Kinova Gen3 robot arm (6-DOF) with a gripper
- Pupil Labs Neon eye tracker with the Neon Companion app
- Biosignalsplux EMG (4 channels) and a Neuroelectrics EEG headset (8 channels, streamed from NIC2 over Lab Streaming
  Layer), both recorded through iMotions
- Windows 10 or 11 PC; the decoder runs on the CPU

## Citation

```bibtex
@article{sultan2026biogazeformer,
  title   = {Sensor Fault or Unclear Intent? {R}eliability-Supervised Evidential Fusion of {EEG}, {EMG} and Eye
             Tracking for Human--Robot Interaction},
  author  = {Sultan, Tipu and Sangani, Param and Liu, Guangping and Akbarpour, Hadi and Babaiasl, Madi},
  journal = {Information Fusion},
  year    = {2026},
  note    = {Submitted}
}
```

## License

The code is released under the [MIT License](LICENSE).

## Funding

This work was supported by the Saint Louis University Research Institute under Award-01935, the Clare Boothe Luce
Foundation under Award-01281, and the Saint Louis University Aerospace and Mechanical Engineering Department under
Proj-000480.

## Contact

Tipu Sultan ([tipu.sultan@slu.edu](mailto:tipu.sultan@slu.edu)) and Madi Babaiasl
([madi.babaiasl@slu.edu](mailto:madi.babaiasl@slu.edu)), MechaRithm Lab, Saint Louis University.
