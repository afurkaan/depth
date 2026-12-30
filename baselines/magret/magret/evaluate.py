"""Metrics for the paper's result tables.

Table 3  per-class F1 and Macro-F1 of the multiclass prediction.
Table 4  binary. The paper's MAGRET rows are not a re-scored binary task: "Human" is the multiclass
         human F1 and "Machine" is the mean of the per-model F1s (docs/PAPER_NOTES.md, section 6.1).
         Both that convention (`paper`) and a real collapse of the predictions (`collapsed`) are
         reported.
Fig. 3   Macro-F1 on the test texts sampled with temperature = top_p = v, for each grid value v
         (human texts are part of every subset).
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

from .config import HUMAN


def multiclass(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]) -> dict:
    labels = list(range(len(classes)))
    f1 = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    present = [i for i in labels if (y_true == i).any()]
    return {"f1": {c: float(f1[i]) for i, c in enumerate(classes)},
            "macro_f1": float(np.mean([f1[i] for i in present])),
            "support": {c: int((y_true == i).sum()) for i, c in enumerate(classes)}}


def binary(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]) -> dict:
    h = classes.index(HUMAN)
    per_class = multiclass(y_true, y_pred, classes)["f1"]
    machine = [per_class[c] for i, c in enumerate(classes) if i != h and (y_true == i).any()]
    paper = {"human": per_class[HUMAN], "machine": float(np.mean(machine))}
    paper["macro_f1"] = (paper["human"] + paper["machine"]) / 2
    t, p = (y_true != h).astype(int), (y_pred != h).astype(int)     # 1 = machine
    f1 = f1_score(t, p, labels=[0, 1], average=None, zero_division=0)
    collapsed = {"human": float(f1[0]), "machine": float(f1[1]), "macro_f1": float(f1.mean())}
    return {"paper": paper, "collapsed": collapsed}


def by_parameter(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str],
                 temperature: np.ndarray, top_p: np.ndarray, grid: list[float]) -> dict:
    """Macro-F1 per grid value v on {human texts} + {texts sampled at v}.

    A text belongs to v when every sampling parameter it was generated with equals v, so the
    diagonal cells (t = p = v) and single-axis settings (t = v or p = v alone) are used and
    off-diagonal cells are not. `temperature` / `top_p` are NaN where not set.
    """
    h = classes.index(HUMAN)
    out = {}
    for v in grid:
        t_ok = np.isnan(temperature) | np.isclose(temperature, v)
        p_ok = np.isnan(top_p) | np.isclose(top_p, v)
        sampled = (y_true != h) & t_ok & p_ok & ~(np.isnan(temperature) & np.isnan(top_p))
        mask = sampled | (y_true == h)
        if sampled.any():
            out[f"{v:g}"] = multiclass(y_true[mask], y_pred[mask], classes)["macro_f1"]
    return out


def report(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str],
           temperature: np.ndarray, top_p: np.ndarray, grid: list[float]) -> dict:
    return {**multiclass(y_true, y_pred, classes),
            "binary": binary(y_true, y_pred, classes),
            "by_parameter": by_parameter(y_true, y_pred, classes, temperature, top_p, grid),
            "confusion": confusion_matrix(y_true, y_pred, labels=list(range(len(classes)))).tolist()}
