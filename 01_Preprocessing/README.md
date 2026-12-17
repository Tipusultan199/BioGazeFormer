# 01 · Preprocessing

Part of the [BioGazeFormer repository](../README.md).

Six notebooks turn the raw EEG, EMG and eye-tracking recordings (one CSV file per trial) into the 2-s windows that
the models are trained and tested on. They process two groups: the 22 cross-validation participants and the eight
independent participants used for testing and adaptation.

## Notebooks

| Notebook | Step |
|---|---|
| `Phase-1A_Cleaning.ipynb` | Reads task and trial from the file name, converts time stamps, standardizes the EEG, EMG and eye-tracking columns and removes repeated EEG rows. |
| `Phase-1B_Synchronization.ipynb` | Resamples EEG, EMG and eye tracking onto one 250 Hz time grid. |
| `Phase-2A_Movement_Labels.ipynb` | Labels every sample as rest or movement. |
| `Phase-3_Manifest_and_Splits.ipynb` | Lists the usable trials and builds the 22 cross-validation folds and the calibration and test splits. |
| `Phase-4_Filtering.ipynb` | Filters the signals: EEG 1–40 Hz with a 60 Hz notch, EMG envelope, gap filling and smoothing for eye tracking. |
| `Phase-5_Windowing.ipynb` | Cuts 2-s windows and computes the normalization statistics of each fold. |

`config.py` holds the folder settings. `phase3_multidraw_calibration.py` runs in the last cell of Phase 3.

## Run

1. Install Python 3.10 or newer, then run `pip install -r requirements.txt`.
2. Download `BioGazeFormer_RawData` ([Data](../README.md#data)).
3. In `config.py`, set `RAW_DATA_ROOT` to the downloaded folder (the folder that holds `Data` and `Adaptation_Data`)
   and `OUTPUT_ROOT` to an empty folder on a local disk with about 20 GB free. On Windows, a short path such as
   `C:\BGF\outputs` keeps every output path within the 260-character limit.
4. Check the settings: `python config.py`.
5. Start `jupyter lab` in this folder and run the six notebooks in order, each with *Run All*. Phase 1A takes
   1–2 hours; each of the other notebooks takes up to about 20 minutes.

The environment variables `BGF_RAW_DATA_ROOT` and `BGF_OUTPUT_ROOT` set the two folders as well, for example on a
cluster.

## Outputs

`OUTPUT_ROOT` receives one folder per phase. The released package `BioGazeFormer_Preprocessing_Output` has the same
layout.

| Folder | Cross-validation group (22) | Independent group (8) |
|---|---|---|
| `Phase1A_Output` | `_phase1a_cleaned/`: cleaned trials | `_dataset_v1_adaptation/phase1_cleaned/`: cleaned trials |
| `Phase1B_Output` | `_phase1b_synchronized/`: synchronized trials | `_dataset_v1_adaptation/phase1b_synchronized/`: synchronized trials |
| `Phase2A_Output` | `_phase2A_publication_ready/`: labels, and the Phase 4 filtered trials (`*.preproc.npz`) | `_dataset_v1_adaptation/phase2A/`: labels |
| `Phase3_Output` | `_dataset_v1/`: trial list (`manifest_v2.csv`), 22 folds, calibration splits | `_dataset_v1_adaptation/phase3_adaptation_windows/`: trial list, calibration and test splits |
| `Phase4_Output` | `_dataset_v1/`: filtering summaries | `_dataset_v1_adaptation/phase4_preproc/`: filtered trials |
| `Phase5_Output` | `_dataset_v1/phase5_windows_v1/`: windows (`shards/*.npz`) and fold statistics; `_dataset_v1/exports_v1_balanced_outer01_inner01/`: channel order | `_dataset_v1_adaptation/phase5A_adaptation_supervised/`: calibration and test windows of each participant |

`_phase1a_combined`, `_phase1b_combined` and `_phase2a_combined` hold one log table for both groups.
