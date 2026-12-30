"""The paper's motivating analysis: Table 1, Table 2 and the numbers behind Figure 2.

    python -m magret.analysis                      # every task and model with features
    python -m magret.analysis --tasks eli5 --models qwen

Table 1  relative similarity of a model's sampled text to its *own* greedy text:
         mean sim(T_{m,s}, G_m) / mean over m' != m of sim(T_{m,s}, G_{m'})
Table 2  human-vs-model similarity relative to the same cross-model baseline:
         mean sim(H, T_{m,s})   / mean over m' != m of sim(T_{m,s}, G_{m'})
Fig. 2   Cohen's d between sim(T_{m,s}, G_m) and sim(T_{m,s}, G_{m'}), per metric and model.

Both tables are ratios of means over the samples of a task (the paper does not say whether it
averages ratios or takes the ratio of averages), reported per (top-p, temperature) cell.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import features as F
from .config import HUMAN, OUT_DIR, bench_config, task_names
from .similarity import METRICS, Doc, jaccard

RESULT_DIR = OUT_DIR / "results"


def _cells(feats: F.TaskFeatures, model: str) -> dict[tuple, np.ndarray]:
    """(temperature, top_p) -> indices of that model's instances."""
    cells: dict[tuple, list[int]] = {}
    for idx, inst in enumerate(feats.instances):
        if inst.label == model:
            cells.setdefault((inst.temperature, inst.top_p), []).append(idx)
    return {k: np.array(v) for k, v in cells.items()}


def own_vs_cross(feats: F.TaskFeatures, model: str, metric: str = "jaccard1") -> dict[tuple, dict]:
    """Per cell: mean similarity to the model's own greedy text and to the other models'."""
    j, k = feats.models.index(model), METRICS.index(metric)
    others = [x for x in range(len(feats.models)) if x != j]
    out = {}
    for cell, idx in _cells(feats, model).items():
        own = float(feats.sim[idx, j, k].mean())
        cross = float(feats.sim[idx][:, others, k].mean()) if others else float("nan")
        out[cell] = {"own": own, "cross": cross, "n": int(len(idx))}
    return out


def table1(feats: F.TaskFeatures, model: str, metric: str = "jaccard1") -> dict[tuple, float]:
    return {c: v["own"] / v["cross"] for c, v in own_vs_cross(feats, model, metric).items()}


def table2(feats: F.TaskFeatures, model: str) -> dict[tuple, float]:
    """1-gram Jaccard between the human text and the model's sampled text, over the cross-model
    baseline of Table 1."""
    human = {i.sample_id: Doc(i.text, i.prompt) for i in feats.instances if i.label == HUMAN}
    base = own_vs_cross(feats, model, "jaccard1")
    out = {}
    for cell, idx in _cells(feats, model).items():
        sims = [jaccard(human[feats.instances[i].sample_id],
                        Doc(feats.instances[i].text, feats.instances[i].prompt), 1) for i in idx]
        out[cell] = float(np.mean(sims)) / base[cell]["cross"]
    return out


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return float("nan")
    pooled = ((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2)
    return float((a.mean() - b.mean()) / np.sqrt(pooled)) if pooled > 0 else float("nan")


def figure2(feats: F.TaskFeatures) -> dict[str, dict[str, float]]:
    """model -> metric -> Cohen's d (own-greedy similarity vs other-model-greedy similarity)."""
    out = {}
    labels = feats.labels
    for j, model in enumerate(feats.models):
        idx = np.where(labels == model)[0]
        others = [x for x in range(len(feats.models)) if x != j]
        if len(idx) == 0 or not others:
            continue
        out[model] = {m: cohens_d(feats.sim[idx, j, k], feats.sim[idx][:, others, k].ravel())
                      for k, m in enumerate(METRICS)}
    return out


def grid_markdown(values: dict[tuple, float], grid: list[float], title: str) -> str:
    """Rows top-p, columns temperature, as in the paper. Cells with a missing axis are listed below."""
    lines = [f"**{title}**", "", "| top-p \\ temp | " + " | ".join(f"{t:g}" for t in grid) + " |",
             "|---|" + "---|" * len(grid)]
    for p in grid:
        row = [f"{values[(t, p)]:.2f}" if (t, p) in values else "–" for t in grid]
        lines.append(f"| {p:g} | " + " | ".join(row) + " |")
    single = {c: v for c, v in values.items() if c[0] is None or c[1] is None}
    if single:
        lines.append("")
        lines.append("single-axis settings: " + ", ".join(
            f"{'t' if c[0] is not None else 'p'}={c[0] if c[0] is not None else c[1]:g}: {v:.2f}"
            for c, v in sorted(single.items(), key=lambda kv: (kv[0][0] is None, kv[0]))))
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--tasks", nargs="+", default=task_names(), choices=task_names())
    p.add_argument("--models", nargs="+", help="models for Tables 1-2 (default: all available)")
    p.add_argument("--feature-dir", type=Path, default=F.FEATURE_DIR)
    p.add_argument("--out-dir", type=Path, default=RESULT_DIR)
    args = p.parse_args()
    grid = bench_config()["grid"]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for task in args.tasks:
        if not (args.feature_dir / f"{task}.npz").exists():
            print(f"{task}: no features yet (run python -m magret.features)")
            continue
        feats = F.load(task, args.feature_dir)
        result = {"task": task, "models": feats.models, "table1": {}, "table2": {},
                  "figure2": figure2(feats)}
        print(f"\n## {task}\n")
        for model in args.models or feats.models:
            if model not in feats.models:
                continue
            t1, t2 = table1(feats, model), table2(feats, model)
            result["table1"][model] = {f"{c[0]}|{c[1]}": v for c, v in t1.items()}
            result["table2"][model] = {f"{c[0]}|{c[1]}": v for c, v in t2.items()}
            print(grid_markdown(t1, grid, f"Table 1 — {model}: own-greedy / cross-model 1-gram Jaccard"))
            print()
            print(grid_markdown(t2, grid, f"Table 2 — {model}: human / cross-model 1-gram Jaccard"))
            print()
        print("**Figure 2 — Cohen's d per metric**\n")
        print("| model | " + " | ".join(METRICS) + " |")
        print("|---|" + "---|" * len(METRICS))
        for model, d in result["figure2"].items():
            print(f"| {model} | " + " | ".join(f"{d[m]:.2f}" for m in METRICS) + " |")
        with open(args.out_dir / f"analysis_{task}.json", "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
