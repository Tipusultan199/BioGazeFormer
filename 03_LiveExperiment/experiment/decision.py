"""decision.py -- the intent state of one window and the trial decision rule.

Shared by the decoder (v4_decoder.py), the live loop (realtime_app.py) and the analysis (live_analysis.py).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


# ----------------------------------------------------------------- intent state
@dataclass
class IntentState:
    """The robot-ready intent state for one 2-second window (I_t)."""
    posterior: np.ndarray        # b_t   : 6-class calibrated posterior
    p_action: float              # p_act : P(ACTION) = 1 - P(REST)
    label: int                   # y_hat : argmax of the posterior
    confidence: float            # c_t   : max posterior
    margin: float                # m_t   : top-1 minus top-2
    entropy: float               # H_t   : normalised entropy in [0,1]
    reliability: np.ndarray      # r_t   : [r_EEG, r_EMG, r_ET]
    commit: bool                 # commit_t : execute / hold recommendation

    def to_dict(self):
        d = asdict(self)
        d["posterior"] = [round(float(x), 5) for x in self.posterior]
        d["reliability"] = [round(float(x), 5) for x in self.reliability]
        return d


TASK_NAMES = {0: "REST", 1: "Clock", 2: "Bottle", 3: "Fan", 4: "Plant", 5: "Wave"}


def _softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def decide(states, min_action_frac: float = 0.15) -> dict:
    """Turn a trial's per-window states into one intent, action-gated.

    Two steps, in this order, because averaging a whole trial does not work here:
    every movement trial opens with ~4 s of rest, so ~27 % of its windows are
    genuinely REST, and averaging them in drags the posterior toward REST.
    Measured on the four held-out subjects: whole-trial averaging 39.3 %, this
    gate 77.7 %.

    1. Action gate -- keep the windows the model itself calls non-REST. No labels
       are involved, so a deployed system can actually compute this.
    2. Among those windows only, average the posteriors and take the best
       non-REST class.
    """
    P = np.stack([s.posterior for s in states])
    act = np.array([s.label != 0 for s in states])
    frac = float(act.mean())

    if frac < min_action_frac:
        p = P.mean(0)
        srt = np.sort(p)
        return dict(intent=0, name="REST", confidence=float(srt[-1]),
                    margin=float(srt[-1] - srt[-2]), p_action=float(1 - p[0]),
                    action_fraction=frac, n_windows=len(states),
                    n_action_windows=int(act.sum()), commit=False,
                    posterior=p, basis="whole_trial_rest")

    p = P[act].mean(0)
    task = int(np.argmax(p[1:]) + 1)          # a gated decision is never REST
    srt = np.sort(p[1:])
    commit_frac = float(np.mean([s.commit for s in states if s.label != 0]))
    return dict(intent=task, name=TASK_NAMES[task], confidence=float(p[task]),
                margin=float(srt[-1] - srt[-2]), p_action=float(1 - p[0]),
                action_fraction=frac, n_windows=len(states),
                n_action_windows=int(act.sum()),
                commit=bool(commit_frac >= 0.30), posterior=p, basis="action_gated")
