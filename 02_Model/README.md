# 02 · Model

Part of the [BioGazeFormer repository](../README.md).

BioGazeFormer and the comparison models: training, evaluation under sensor damage, tests on eight independent
participants, adaptation to new participants, timing, and the statistics, tables and figures of the paper. The input
is the output of [`01_Preprocessing`](../01_Preprocessing).

## Scripts

| Script | Purpose |
|---|---|
| `v4_extra_windows.py` | Exports the windows outside the Phase 5 set (movement transitions, recorded eye-tracker loss) and the timing of every trial. |
| `v4_degrade.py` | Defines every sensor-damage condition and its integrity target. |
| `v4_models.py` | BioGazeFormer, its ablations and the comparison models. |
| `v4_train.py` | Trains every model for one cross-validation fold and saves its predictions under every damage condition. |
| `v4_external.py` | Tests the trained models on the eight independent participants. |
| `v4_transfer.py` | Adapts BioGazeFormer to a new participant with a few labeled trials. |
| `v4_negctrl.py` | Negative control: trial- and window-level splits against leave-one-participant-out. |
| `v4_latency.py`, `v4_latency_cpu.py` | Parameters, operations and inference time on the GPU and the CPU. |
| `v4_analysis.py` | Statistics, tables, figures and the eleven success criteria. |
| `v4_subset_details.py` | Clean-data details of the models trained on sensor subsets. |
| `make_paper_tables.py` | LaTeX rows of the model tables of the paper. |
| `reproduce_paper.py` | One command for all model tables and figures (runs the three scripts above). |
| `config.py`, `v4_common.py`, `v4_metrics.py` | Folder settings; shared data and statistics code; metric functions. |
| `slurm/` | Job scripts for a SLURM cluster. |

## Models

| Name in the code | Name in the paper |
|---|---|
| `V4` | BioGazeFormer |
| `V4_HingeRel`, `V4_E2E`, `V4_NoDiscount`, `V4_StdPool`, `V4_NoCtx`, `V4_JointOnly`, `V4_NoTrans` | ablations of BioGazeFormer |
| `EMG_ET_CT`, `GatedFusion_CT`, `MeanFusion_CT`, `LateFusion_CT`, `EarlyFusion_CT`, `TMC_CT` | comparison models: EMG+ET, gated fusion, mean fusion, late fusion, early fusion, TMC |
| `Concat3_Clean` | clean-trained reference |
| `EEG_EMG_Clean`, `EEG_ET_Clean`, `EMG_ET_Clean`, `EEG_Clean`, `EMG_Clean`, `ET_Clean` | sensor-subset models |

## Setup

1. Install Python 3.10 or newer, then run `pip install -r requirements.txt` (for training, a CUDA build of PyTorch).
2. In `config.py`, set `PREPROCESSING_OUTPUT_ROOT` (the folder with `Phase3_Output` and `Phase5_Output`) and
   `MODEL_OUTPUT_ROOT` (the folder for the model outputs). The environment variables `BGF_PREPROCESSING_OUTPUT_ROOT`
   and `BGF_MODEL_OUTPUT_ROOT` set the two folders as well.
3. Check the settings: `python config.py`.

## Reproduce the tables and figures

Download `BioGazeFormer_Model_Output` and `BioGazeFormer_Preprocessing_Output` ([Data](../README.md#data)), set
`MODEL_OUTPUT_ROOT` and `PREPROCESSING_OUTPUT_ROOT` to them, and run

```bash
python reproduce_paper.py
```

From the preprocessing outputs, the script reads the window manifest
`Phase5_Output/_dataset_v1/phase5_windows_v1/phase5_window_manifest.csv`.

The script works from the saved predictions, runs on a CPU and takes about 11 minutes. It writes its outputs to
`MODEL_OUTPUT_ROOT/results`, or to the folder named in the environment variable `BGF_RESULTS_ROOT`:

| Output | Contents |
|---|---|
| `tables/` | every analysis table (CSV) |
| `paper_tables/` | LaTeX rows of the model tables of the paper |
| `figures/` | figures (PDF and PNG) |
| `verdicts_v4.txt` | outcomes of the eleven prespecified success criteria |

Tables of the paper:

| Table | File |
|---|---|
| Six-class balanced accuracy on clean data and under sensor damage | `paper_tables/tab_main.tex` |
| Paired comparisons between BioGazeFormer and each baseline | `paper_tables/tab_stats.tex` |
| Class recall and sensor availability | `paper_tables/tab_details.tex` |
| Window accuracy of the eight independent participants | `paper_tables/tab_unseen.tex` |
| Detection and localization of sensor damage; separation from intent transitions | `paper_tables/tab_reliability.tex` |
| Calibration and movement decisions | `paper_tables/tab_secondary.tex` |
| Adaptation of the eight independent participants: pooled and per participant | `tables/T10d_transfer_external_pooled.csv`, `tables/T10b_transfer_external.csv` |
| Effects of training and fusion choices | `paper_tables/tab_ablations.tex` |
| Computational cost | `paper_tables/tab_cost.tex` |
| Outcomes of the eleven success criteria | `verdicts_v4.txt` |

Figures of the paper (`figures/`, PDF and PNG):

| Figure | File |
|---|---|
| BioGazeFormer outputs aligned to movement onset, eight independent participants | `F12_new_subject_outputs` |
| Sensor-fault detection across severity levels | `F3_reliability_detection` |
| Sensor and intent flags during steady states and transitions | `F5_separation_2x2` |
| Sensitivity of the decoder outputs to sensor damage and intent transitions | `F14_uncertainty_selectivity` |
| Task prediction and sensor reliability around movement onset | `F9_evolving_intent` |
| Trial replay with intact gaze and with 50 % invalid gaze samples | `F15_replay_clean_vs_gaze_loss` |
| Decoding the upcoming task from pre-onset rest windows | `F9b_precue` |
| Contribution of EEG, EMG and ET (Shapley values) | `F13_modality_contribution` |
| Six-class balanced accuracy after loss of one or two sensors | `F7_fallback` |
| Adaptation to a new participant with 2, 5 or 8 labeled trials per class | `F11_transfer_learning` |

## Run the whole pipeline

On a SLURM cluster, set three lines in `slurm/env.sh` and the GPU partition in the job scripts, then run from this
folder

```bash
bash slurm/submit_all.sh
```

The steps also run one by one:

| Step | Command |
|---|---|
| 1. Extra windows | `python v4_extra_windows.py` |
| 2. Training, one job per fold (22 folds) | `python v4_train.py --array-index <0-21>` |
| 3. Eight independent participants | `python v4_external.py` |
| 4. Timing | `python v4_latency.py --device cuda` and, on the decoding PC, `python v4_latency_cpu.py` |
| 5. Transfer to new participants | `python v4_transfer.py --mode loso --array-index <0-21>` and `python v4_transfer.py --mode external` |
| 6. Negative control | `python v4_negctrl.py --array-index <0-21>` |
| 7. Tables and figures | `python reproduce_paper.py` |
