"""
v4_metrics.py -- classification and calibration metrics used by every V4 script.

The functions are copied unchanged from the metric section of the earlier pipeline's
paper_lib.py, so the numbers match the earlier analysis exactly:
    evaluate_targets            action (rest vs movement), task6 (6 classes), adl (5 tasks)
    classification_metrics      accuracy, balanced accuracy, macro-F1, MCC, kappa, AUROC, ECE,
                                Brier, NLL and per-class precision/recall/F1
    expected_calibration_error  15 equal-width bins
    brier_multiclass, nll, softmax_np, safe_auroc
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

TASK_NAMES: Dict[int, str] = {
    0: "REST", 1: "Clock", 2: "Bottle", 3: "Fan", 4: "Plant", 5: "Wave",
}

TARGET_LABELS: Dict[str, List[int]] = {
    "action": [0, 1],
    "task6": [0, 1, 2, 3, 4, 5],
    "adl": [0, 1, 2, 3, 4],
}


from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


def softmax_np(z: np.ndarray) -> np.ndarray:
    z = z.astype(np.float64)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True).clip(1e-12)


def expected_calibration_error(p: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    conf = p.max(axis=1)
    pred = p.argmax(axis=1)
    correct = (pred == y).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        if i == 0:
            sel = (conf >= edges[i]) & (conf <= edges[i + 1])
        else:
            sel = (conf > edges[i]) & (conf <= edges[i + 1])
        if sel.sum() == 0:
            continue
        ece += float(sel.mean()) * abs(float(correct[sel].mean()) - float(conf[sel].mean()))
    return float(ece)


def brier_multiclass(p: np.ndarray, y: np.ndarray) -> float:
    oh = np.zeros_like(p)
    oh[np.arange(len(y)), y] = 1.0
    return float(((p - oh) ** 2).sum(axis=1).mean())


def nll(p: np.ndarray, y: np.ndarray) -> float:
    return float(-np.log(p[np.arange(len(y)), y].clip(1e-12)).mean())


def safe_auroc(p: np.ndarray, y: np.ndarray, labels: Sequence[int]) -> float:
    """Macro OVR AUROC; NaN when a class is absent from the held-out subject.

    NaN is deliberate. A subject who never performs 'Fan' cannot contribute a
    Fan-vs-rest AUROC, and silently substituting 0.5 would bias every model
    toward chance on exactly the hardest folds.
    """
    try:
        if len(labels) == 2:
            if len(np.unique(y)) < 2:
                return float("nan")
            return float(roc_auc_score(y, p[:, 1]))
        if set(np.unique(y).tolist()) != set(labels):
            return float("nan")
        return float(roc_auc_score(y, p, labels=list(labels), multi_class="ovr", average="macro"))
    except Exception:
        return float("nan")


def classification_metrics(
    logits: np.ndarray,
    y: np.ndarray,
    labels: Sequence[int],
    prefix: str,
) -> Dict[str, float]:
    """Scalar metrics for one target. Superset of the original 6A/6B version.

    Adds, relative to the previous pipeline: per-class precision and per-class
    recall (the previous code saved per-class F1 only), which Table 1 and the
    supplementary per-class figures both require.
    """
    labels = list(labels)
    p = softmax_np(logits)
    pred = p.argmax(axis=1)
    multi = len(set(y.tolist())) > 1

    out: Dict[str, float] = {
        f"{prefix}_accuracy": float(accuracy_score(y, pred)),
        f"{prefix}_balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        f"{prefix}_macro_f1": float(f1_score(y, pred, average="macro", labels=labels, zero_division=0)),
        f"{prefix}_weighted_f1": float(f1_score(y, pred, average="weighted", labels=labels, zero_division=0)),
        f"{prefix}_macro_precision": float(precision_score(y, pred, average="macro", labels=labels, zero_division=0)),
        f"{prefix}_macro_recall": float(recall_score(y, pred, average="macro", labels=labels, zero_division=0)),
        f"{prefix}_mcc": float(matthews_corrcoef(y, pred)) if multi else float("nan"),
        f"{prefix}_kappa": float(cohen_kappa_score(y, pred)) if multi else float("nan"),
        f"{prefix}_auroc": safe_auroc(p, y, labels),
        f"{prefix}_ece": expected_calibration_error(p, y),
        f"{prefix}_brier": brier_multiclass(p, y),
        f"{prefix}_nll": nll(p, y),
    }

    per_f1 = f1_score(y, pred, average=None, labels=labels, zero_division=0)
    per_pr = precision_score(y, pred, average=None, labels=labels, zero_division=0)
    per_rc = recall_score(y, pred, average=None, labels=labels, zero_division=0)
    for lab, vf, vp, vr in zip(labels, per_f1, per_pr, per_rc):
        out[f"{prefix}_f1_class{lab}"] = float(vf)
        out[f"{prefix}_precision_class{lab}"] = float(vp)
        out[f"{prefix}_recall_class{lab}"] = float(vr)
        out[f"{prefix}_support_class{lab}"] = float((y == lab).sum())
    return out


def confusion_normalized(
    logits: np.ndarray, y: np.ndarray, labels: Sequence[int]
) -> np.ndarray:
    """Row-normalised confusion matrix. Rows with no support stay 0, not NaN."""
    labels = list(labels)
    pred = softmax_np(logits).argmax(axis=1)
    cm = confusion_matrix(y, pred, labels=labels).astype(np.float64)
    rs = cm.sum(axis=1, keepdims=True)
    return np.divide(cm, rs, out=np.zeros_like(cm), where=rs > 0)


def split_adl(task_logits: np.ndarray, y_task: np.ndarray):
    """ADL view: the five non-REST classes, conditional on a true non-REST label.

    Returns (logits, y) or (None, None) when the subject has no ADL windows.
    """
    sel = y_task > 0
    if sel.sum() == 0:
        return None, None
    return task_logits[sel][:, 1:], y_task[sel] - 1


def evaluate_targets(
    action_logits: np.ndarray,
    task_logits: np.ndarray,
    y_action: np.ndarray,
    y_task: np.ndarray,
) -> Dict[str, float]:
    """All three evaluation targets.

    action : REST vs ACTION           (binary head)
    task6  : REST + five ADL classes  (6-way head)
    adl    : five ADL classes         (6-way head restricted to y_task > 0)
    """
    m: Dict[str, float] = {}
    m.update(classification_metrics(action_logits, y_action, TARGET_LABELS["action"], "action"))
    m.update(classification_metrics(task_logits, y_task, TARGET_LABELS["task6"], "task6"))
    a_log, a_y = split_adl(task_logits, y_task)
    if a_log is not None:
        m.update(classification_metrics(a_log, a_y, TARGET_LABELS["adl"], "adl"))
    return m
