"""policies.py -- what the robot does with each decoded window, under the policies of the paper.

Every 0.248 s the decoder reports the decoded class (label 0 = REST), whether it is sure of it (`commit`: confidence
>= 0.60 and margin >= 0.20), and the message of the cause rule (realtime_app.cause_of: clear / intent unclear or
changing / sensor problem / no usable sensor data). A policy turns that stream into robot commands. All policies
share one decision rule and differ only in their gate:

  decision    the robot starts the task once STABLE_N consecutive windows that pass the gate name the same task
              (3 windows = 0.75 s), and executes at most once per trial (its motions are hard-coded). Once it
              acts it completes the task: the person's signals are ignored until the trial ends (user decision,
              2026-10-12), so a STOP or HOLD can only prevent an action, never interrupt one
  cause-aware sensor problem or no usable data -> STOP and name the sensor
              intent unclear or changing      -> HOLD, wait for the person
              intent clear                    -> pass
  conf-only   decoder not sure -> HOLD (it cannot say why); sure -> pass
  always-act  always pass
  cause+conf  (analysis only) the cause-aware gate, then HOLD when the decoder is not sure

Commands per window:
  IDLE     the person is at rest; the robot waits at home
  CONFIRM  a task is forming; fewer than STABLE_N agreeing windows so far
  ACT      the decision is reached in this window: start the hard-coded trajectory of `task`
  MOVING   executing (or finished) the task of this trial
  HOLD     wait for the person
  STOP     do not move; ask for a sensor check

realtime_app.py logs the commands of the three paper policies for every window (the dashboard shows them);
live_analysis.py re-runs the same classes on the recorded windows, so the live display and the paper's numbers
come from one definition.
"""
from __future__ import annotations

STABLE_N = 3            # agreeing windows before the robot acts (0.75 s at 0.248 s per window)
HOME_N = 4              # between trials: windows at rest after which the robot is home again (1 s)
POLICIES = ("cause_aware", "conf_only", "always_act")
ALL_POLICIES = POLICIES + ("cause_conf",)
LABELS = {"cause_aware": "Cause-aware (BioGazeFormer)", "conf_only": "Confidence only",
          "always_act": "Always act", "cause_conf": "Cause-aware + confidence"}
HALTS = ("STOP", "HOLD")


def cause_kind(cause) -> str:
    """realtime_app.cause_of text -> clear / intent / sensor / nosignal / none (a model without the readout)."""
    c = str(cause or "")
    if not c or c == "nan":
        return "none"
    if c.startswith("no usable"):
        return "nosignal"
    if c.startswith("sensor problem"):
        return "sensor"
    if c.startswith("intent"):
        return "intent"
    return "clear"


def sensors_named(cause) -> list:
    """Sensors named by a 'sensor problem: ...' message, e.g. ['EMG'] or ['EEG', 'ET']."""
    c = str(cause or "")
    if not c.startswith("sensor problem"):
        return []
    body = c.split(":", 1)[1] if ":" in c else ""
    return [m for m in ("EEG", "EMG", "ET") if m in body]


def as_bool(v) -> bool:
    return v is True or str(v).strip().lower() in ("true", "1", "yes")


# ---------------------------------------------------------------- gates: None = pass, else STOP / HOLD
def _gate_cause(commit, cause):
    k = cause_kind(cause)
    if k in ("sensor", "nosignal"):
        return "STOP"
    if k == "intent":
        return "HOLD"
    return None


def _gate_conf(commit, cause):
    return None if commit else "HOLD"


GATES = {"cause_aware": _gate_cause,
         "conf_only": _gate_conf,
         "always_act": lambda commit, cause: None,
         "cause_conf": lambda commit, cause: _gate_cause(commit, cause) or _gate_conf(commit, cause)}


class Policy:
    """One policy's state over a stream of windows."""

    def __init__(self, name: str) -> None:
        self.name, self.gate = name, GATES[name]
        self.reset()

    def reset(self) -> None:
        """New trial: the robot is home and nothing has been executed."""
        self.run_task, self.run_n, self.executed = None, 0, None

    def step(self, label: int, commit: bool, cause: str):
        """One decoded window -> (command, task id or None)."""
        if self.executed is not None:                  # acting: the task is completed, the person is ignored
            return "MOVING", self.executed
        g = self.gate(bool(commit), cause)
        if g is not None:
            self.run_task, self.run_n = None, 0
            return g, None
        if label == 0:
            self.run_task, self.run_n = None, 0
            return "IDLE", None
        if label == self.run_task:
            self.run_n += 1
        else:
            self.run_task, self.run_n = label, 1
        if self.run_n >= STABLE_N:
            self.executed = label
            return "ACT", label
        return "CONFIRM", label


class Robot:
    """The policies driven by one window stream.

    Each policy is reset at the first window of every trial (the robot starts at home). Between trials, with
    free=True, the robot follows the person freely and is home again after HOME_N windows at rest, so the
    dashboard also works without a protocol running. With free=False (the robot experiment), it acts only inside
    trials: between trials it reports its gate (STOP/HOLD) or IDLE.
    """

    def __init__(self, names=POLICIES, free: bool = True) -> None:
        self.policies = [Policy(n) for n in names]
        self.free = free
        self.trial = None
        self.rest_run = 0

    def step(self, label: int, commit: bool, cause: str, trial=None) -> dict:
        """-> {policy name: (command, task id or None)}; trial = trial number, or None between trials."""
        if trial is None and not self.free:
            for p in self.policies:
                p.reset()
            self.trial = None
            return {p.name: (p.gate(bool(commit), cause) or "IDLE", None) for p in self.policies}
        if trial is not None and trial != self.trial:
            for p in self.policies:
                p.reset()
            self.rest_run = 0
        elif trial is None:
            self.rest_run = self.rest_run + 1 if label == 0 else 0
            if self.rest_run >= HOME_N:
                for p in self.policies:
                    if p.executed is not None:
                        p.reset()
        self.trial = trial
        return {p.name: p.step(label, commit, cause) for p in self.policies}
