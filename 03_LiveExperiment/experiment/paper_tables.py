"""paper_tables.py -- the paper's live tables from the recorded sessions: Table 14 (tab:live, decoding) and
Table 15 (tab:robot, the robot under three policies).

    ..\\.venv\\Scripts\\python.exe paper_tables.py --sessions <folder> --out <output folder>

<folder> holds the session folders at any depth. A session folder has session.json, events.csv, windows.csv,
trials.csv and raw/ (or emg_onsets.csv, the movement onsets saved from raw/ with live_analysis.py --write-onsets).
The two parts of a participant are matched by the name in session.json (NAME = all sensors, NAME-noEEG = no EEG).

The script runs live_analysis.py on all sessions with the rules of the paper:
  --any-timing        an execution of the cued task counts as correct whatever its timing;
  --trial-windows     the time before a session's first trial is not analysed;
  --max-gap 3         a pause of more than 3 min after a trial is not analysed;
  --experiment-time   rates per minute count only the time from each trial's start until the arm is back home (or
                      until the trial's end when the arm did not move).
A repeated trial counts with its last attempt, and the practice trials count with the block of their type.

Output in <output folder>, for each part (all-sensors = EEG, EMG and ET; no-EEG = EMG and ET):
  table14_<part>.csv    Table 14, one row per participant
  table15_<part>.csv    Table 15, one row per policy
  tables.md             both tables as in the paper (Table 14 with the mean and SD over participants)
  tables_rows.tex       the LaTeX rows of both tables
  analysis/             the output of live_analysis.py
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pandas as pd

PIPE = Path(__file__).resolve().parent
sys.path.insert(0, str(PIPE))
import live_analysis as LA  # noqa: E402

NO_EEG = "-noEEG"
RULES = ["--any-timing", "--trial-windows", "--max-gap", "3", "--experiment-time"]
PARTS = [("all-sensors", "Part 1: EEG, EMG and ET", False), ("no-EEG", "Part 2: EMG and ET", True)]
T14 = [("trials", "Trials", 0), ("acc_clear", "Accuracy: clear (%)", 1), ("acc_B", "Accuracy: changing (%)", 1),
       ("acc_fault", "Accuracy: fault (%)", 1), ("decision_time", "Decision time (s)", 2),
       ("false_moves_per_min", "False moves at rest (/min)", 2), ("detected", "Faults detected (%)", 1),
       ("named", "Faults named (%)", 1), ("time_to_flag", "Time to flag (s)", 2), ("intent_flag", "Intent flag (%)", 1),
       ("false_alarms_per_min", "False sensor alarms (/min)", 2)]
T15 = [("correct_exec_intact", "Correct executions (%)", 1), ("wrong_exec", "Wrong executions (%)", 1),
       ("alert_faults", "Alert during faults (%)", 1), ("wait_delib", "Wait during deliberation (%)", 1),
       ("onset_to_motion", "Onset to motion (s)", 2), ("unnecessary_stops_per_min", "Unnecessary stops (/min)", 2),
       ("recovery", "Recovery after fault (s)", 2)]
N15 = ["trials", "n_intact_task", "n_faults", "n_delib", "n_motion", "n_recovery"]


def find_sessions(root: Path) -> list:
    return [js.parent for js in sorted(root.rglob("session.json"))
            if (js.parent / "events.csv").is_file() and (js.parent / "windows.csv").is_file()]


def rnd(x, d: int) -> str:
    """The printed value, rounded half up (56.25 -> 56.3)."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    return str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP))


def mean_sd(values, d: int) -> str:
    v = [float(x) for x in values if not (isinstance(x, float) and math.isnan(x))]
    if not v:
        return "--"
    m = sum(v) / len(v)
    sd = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else float("nan")
    if d == 0 and (math.isnan(sd) or sd == 0):
        return rnd(m, 0)
    return f"{rnd(m, d)} ± {rnd(sd, d)}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sessions", required=True, help="folder with the session folders (any depth)")
    ap.add_argument("--out", required=True, help="output folder")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    folders = find_sessions(Path(a.sessions).resolve())
    if not folders:
        print(f"no session folder (session.json, events.csv, windows.csv) under {a.sessions}")
        return 1
    missing = [f.name for f in folders if not (f / "raw" / "imotions.txt").is_file() and not (f / "emg_onsets.csv").is_file()]
    if missing:
        print("these sessions have neither raw/ nor emg_onsets.csv, so their movement onsets cannot be found: "
              + ", ".join(missing))
        return 1
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    ana = out / "analysis"
    cmd = [sys.executable, "-B", str(PIPE / "live_analysis.py"), "--out", str(ana)] + RULES
    for f in folders:
        cmd += ["--session", str(f)]
    print(f"live_analysis.py on {len(folders)} session(s) -> {ana}", flush=True)
    if subprocess.run(cmd, cwd=str(PIPE)).returncode != 0:
        return 1

    t14 = pd.read_csv(ana / "table14_live.csv")
    trials = pd.read_csv(ana / "robot_trials.csv", low_memory=False)
    episodes = pd.read_csv(ana / "robot_episodes.csv", low_memory=False)
    names = [json.loads((f / "session.json").read_text(encoding="utf-8")).get("name", f.name) for f in folders]
    bases = sorted({n[:-len(NO_EEG)] if n.endswith(NO_EEG) else n for n in names})
    label = {b: f"L{i + 1}" for i, b in enumerate(bases)}            # L1, L2, ... in name order, as in the paper

    md14 = ["\n## Table 14: decoding (mean ± SD over the participants in the last row of each part)\n"]
    md15 = ["\n## Table 15: the robot under three policies\n"]
    tex14 = ["% ---- Table 14 (tab:live): the rows between \\midrule and \\bottomrule"]
    tex15 = ["% ---- Table 15 (tab:robot): the rows between \\midrule and \\bottomrule"]
    for key, title, no_eeg in PARTS:
        part = [n for n in names if n.endswith(NO_EEG) == no_eeg]
        if not part:
            continue
        if len(tex14) > 1:
            tex14.append(r"\midrule")
            tex15.append(r"\midrule")
        # Table 14: the analysis's own row per participant (one participant name per part)
        rows = t14[t14.participant.isin(part)].copy()
        rows["base"] = [p[:-len(NO_EEG)] if p.endswith(NO_EEG) else p for p in rows.participant]
        rows["label"] = rows.base.map(label)
        rows = rows.sort_values("label")
        cols14 = ["label", "base"] + [k for k, _, _ in T14]
        rows[cols14].rename(columns={"base": "participant"}).to_csv(out / f"table14_{key}.csv", index=False)
        # Table 15: the analysis's robot table on this part's trials and episodes
        t15 = LA.table15_robot(trials[trials.participant.isin(part)], episodes[episodes.participant.isin(part)])
        t15 = t15[t15.policy.isin(LA.POLICIES)].set_index("policy").loc[list(LA.POLICIES)].reset_index()
        t15[["policy", "label"] + [k for k, _, _ in T15] + N15].to_csv(out / f"table15_{key}.csv", index=False)

        cells14 = [(d["label"], [rnd(d[k], n) for k, _, n in T14]) for d in (r._asdict() for r in rows.itertuples(index=False))]
        cells14.append(("Mean ± SD", [mean_sd(rows[k].tolist(), n) for k, _, n in T14]))
        cells15 = [(d["label"], ["n/a" if k == "recovery" and isinstance(d[k], float) and math.isnan(d[k])
                                 else rnd(d[k], n) for k, _, n in T15])
                   for d in (r._asdict() for r in t15.itertuples(index=False))]

        md14 += [f"\n**{title}**\n", "| Participant | " + " | ".join(h for _, h, _ in T14) + " |",
                 "|---" * (len(T14) + 1) + "|"] + [f"| {lab} | " + " | ".join(v) + " |" for lab, v in cells14]
        md15 += [f"\n**{title}**\n", "| Policy | " + " | ".join(h for _, h, _ in T15) + " |",
                 "|---" * (len(T15) + 1) + "|"] + [f"| {lab} | " + " | ".join(v) + " |" for lab, v in cells15]
        tex14.append(rf"\multicolumn{{12}}{{@{{}}l}}{{\textit{{{title}}}}} \\")
        tex14 += [(r"Mean $\pm$ SD" if lab == "Mean ± SD" else lab) + " & "
                  + " & ".join(x.replace(" ± ", r"$\pm$") for x in v) + r" \\" for lab, v in cells14]
        tex15.append(rf"\multicolumn{{8}}{{@{{}}l}}{{\textit{{{title}}}}} \\")
        tex15 += [f"{lab} & " + " & ".join(v) + r" \\" for lab, v in cells15]
    head = ["# Live tables of the paper\n", f"Sessions: {', '.join(f.name for f in folders)}\n",
            "Rules: live_analysis.py " + " ".join(RULES) + "; the last attempt of each trial; practice trials counted.\n"]
    (out / "tables.md").write_text("\n".join(head + md14 + md15) + "\n", encoding="utf-8", newline="\n")
    (out / "tables_rows.tex").write_text("\n".join(tex14 + [""] + tex15) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote table14_<part>.csv, table15_<part>.csv, tables.md and tables_rows.tex in {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
