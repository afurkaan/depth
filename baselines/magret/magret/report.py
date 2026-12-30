"""Results next to the paper's numbers, plus our versions of Figures 2 and 3.

    python -m magret.report        # outputs/results/REPORT.md, fig2_cohens_d.png, fig3_f1_by_parameter.png

Reads whatever `magret.analysis`, `magret.train`, `magret.seqxgpt` and `magret.qa` have produced so
far; tasks without results are left out. The paper has seven classes (two closed-source models); when ours has fewer, the
paper's Macro-F1 is also recomputed over the classes we share, so the comparison is like for like.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np   # noqa: E402
from matplotlib.colors import LinearSegmentedColormap   # noqa: E402

from .config import HUMAN, OUT_DIR, bench_config, load_yaml, models_config, task_names   # noqa: E402
from .similarity import METRICS   # noqa: E402

RESULT_DIR = OUT_DIR / "results"
VARIANTS = {"seqxgpt": "SeqXGPT", "magret": "MAGRET", "wo_sem": "w/o Sem", "wo_ret": "w/o ReT"}
METRIC_LABELS = {"jaccard1": "1-gram", "jaccard2": "2-gram", "bleu": "BLEU", "rougeL": "ROUGE-L",
                 "cosine": "Cosine", "levenshtein": "Levenshtein"}

# chart tokens (light surface)
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SERIES = {"magret": "#2a78d6", "wo_sem": "#eb6834", "wo_ret": "#1baf7a",   # validated as a set,
          "seqxgpt": "#eda100"}                                              # in this slot order
BLUE_RAMP = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
             "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]


def display(label: str) -> str:
    if label == HUMAN:
        return "Human"
    return models_config()["models"].get(label, {}).get("display", label)


def load_results(result_dir: Path) -> tuple[dict, dict, dict]:
    """MAGRET results (with the SeqXGPT baseline merged in as one more variant), analyses, QA."""
    trained, analysed, checked, baseline = {}, {}, {}, {}
    for task in task_names():
        for store, name in ((trained, f"magret_{task}_full.json"), (analysed, f"analysis_{task}.json"),
                            (checked, f"qa_{task}.json"), (baseline, f"seqxgpt_{task}.json")):
            path = result_dir / name
            if path.exists():
                store[task] = json.loads(path.read_text(encoding="utf-8"))
    for task, base in baseline.items():
        if task in trained and base["classes"] == trained[task]["classes"]:
            trained[task]["mean"]["seqxgpt"] = base["mean"]["seqxgpt"]
            trained[task]["whitebox_models"] = base["whitebox_models"]
    return trained, analysed, checked


def variants(res: dict) -> list[tuple[str, str]]:
    return [(v, name) for v, name in VARIANTS.items() if v in res["mean"]]


def ms(node: dict) -> str:
    return f"{node['mean']:.3f} ± {node['std']:.3f}"


# --------------------------------------------------------------------------- tables

def table3(trained: dict, paper: dict) -> list[str]:
    lines = ["## Table 3 — multiclass F1 (test)", ""]
    for task, res in trained.items():
        classes = res["classes"]
        head = [display(c) for c in classes]
        lines += [f"**{bench_config()['tasks'][task]['display']}**", "",
                  "| | " + " | ".join(head) + " | Macro-F1 |", "|---|" + "---|" * (len(head) + 1)]
        for v, name in variants(res):
            ours = res["mean"][v]
            lines.append(f"| {name} (ours) | " + " | ".join(f"{ours['f1'][c]['mean']:.3f}" for c in classes)
                         + f" | {ms(ours['macro_f1'])} |")
            p = paper["table3"][task][v]
            shared = float(np.mean([p[c] for c in classes]))
            lines.append(f"| {name} (paper) | " + " | ".join(f"{p[c]:.3f}" for c in classes)
                         + f" | {shared:.3f} over these classes ({p['macro']:.3f} over all 7) |")
        lines.append("")
    return lines


def table4(trained: dict, paper: dict) -> list[str]:
    lines = ["## Table 4 — binary F1 (test)", "",
             "\"Paper convention\" is how the paper's MAGRET rows were computed: the human F1 of the "
             "multiclass run and the mean of the per-model F1s. \"Collapsed\" re-scores the "
             "predictions as human vs machine. The SeqXGPT rows are different: there the first three "
             "columns come from a separately trained human-vs-machine model, in the paper and here.", "",
             "| Task | Model | Human | Machine | Macro | Human (collapsed) | Machine (collapsed) | Macro (collapsed) |",
             "|---|---|---|---|---|---|---|---|"]
    for task, res in trained.items():
        for v, name in variants(res):
            b = dict(res["mean"][v]["binary"])
            if v == "seqxgpt":
                b["paper"] = res["mean"][v]["binary_run"]
            lines.append(f"| {task} | {name} (ours) | " + " | ".join(
                f"{b[k][c]['mean']:.3f}" for k in ("paper", "collapsed")
                for c in ("human", "machine", "macro_f1")) + " |")
            p = paper["table4"][task][v]
            lines.append(f"| {task} | {name} (paper) | {p['human']:.3f} | {p['machine']:.3f} | "
                         f"{p['macro']:.3f} | – | – | – |")
    return lines + [""]


def figure3_table(trained: dict, paper: dict) -> list[str]:
    grid = [f"{v:g}" for v in bench_config()["grid"]]
    lines = ["## Figure 3 — Macro-F1 by sampling parameter (temperature = top-p)", "",
             "![Macro-F1 by sampling parameter](fig3_f1_by_parameter.png)", "",
             "| Task | Model | " + " | ".join(grid) + " | paper at 0.3 → 0.9 (read off the plot) |",
             "|---|---|" + "---|" * (len(grid) + 1)]
    for task, res in trained.items():
        for v, name in variants(res):
            by = res["mean"][v]["by_parameter"]
            lo, hi = paper["figure3_approx"][task][v]
            lines.append(f"| {task} | {name} | " + " | ".join(
                f"{by[g]['mean']:.3f}" if g in by else "–" for g in grid) + f" | ≈ {lo:.2f} → {hi:.2f} |")
    return lines + [""]


def tables12(analysed: dict, paper: dict) -> list[str]:
    grid = bench_config()["grid"]
    lines = ["## Tables 1–2 — 1-gram Jaccard ratios on the diagonal (temperature = top-p)", "",
             "Table 1: similarity of a model's sampled text to its own greedy text, relative to the "
             "other models' greedy texts (> 1 expected). Table 2: similarity of the human text to "
             "the model's sampled text, relative to the same baseline (< 1 expected). The paper "
             "reports ChatGPT only, on an unnamed dataset.", "",
             "| Task | Model | Table | " + " | ".join(f"{v:g}" for v in grid) + " |",
             "|---|---|---|" + "---|" * len(grid)]
    for task, res in analysed.items():
        for model in res["models"]:
            for key, label in (("table1", "1: own / cross"), ("table2", "2: human / cross")):
                cells = res[key].get(model, {})
                lines.append(f"| {task} | {display(model)} | {label} | " + " | ".join(
                    f"{cells[f'{v}|{v}']:.2f}" if f"{v}|{v}" in cells else "–" for v in grid) + " |")
    for key, label in (("table1_chatgpt", "1: own / cross"), ("table2_chatgpt", "2: human / cross")):
        diag = [paper[key][v][i] for i, v in enumerate(grid)]
        lines.append(f"| paper | ChatGPT | {label} | " + " | ".join(f"{x:.2f}" for x in diag) + " |")
    return lines + [""]


def qa_table(checked: dict) -> list[str]:
    lines = ["## Generated texts", "",
             "\"= greedy\" is the share of sampled texts that are word for word the greedy text of the "
             "same prompt, i.e. identical to their own rewritten text.", "",
             "| Task | Source | Texts | Words (mean) | Empty | Cut off at the token limit | Refusals | "
             "= greedy at 0.3 | 0.5 | 0.7 | 0.9 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for task, stats in checked.items():
        lines.append(f"| {task} | Human | {stats['human']['texts']} | {stats['human']['words_mean']:.0f} "
                     "| | | | | | | |")
        for model, s in stats.items():
            if model == HUMAN:
                continue
            same = [s["same_as_greedy"].get(f"t{v:g}_p{v:g}") for v in bench_config()["grid"]]
            lines.append(f"| {task} | {display(model)} | {s['texts']} | {s['words_mean']:.0f} | {s['empty']} "
                         f"| {s['cut_off']} | {s['refusals']} | "
                         + " | ".join("–" if x is None else f"{100 * x:.0f} %" for x in same) + " |")
    return lines + [""]


def figure2_table(analysed: dict) -> list[str]:
    lines = ["## Figure 2 — Cohen's d of each similarity metric", "",
             "How strongly a metric separates \"similarity to the text's own model's greedy "
             "rewrite\" from \"similarity to another model's greedy rewrite\" (higher = more useful).",
             "", "![Cohen's d per metric and model](fig2_cohens_d.png)", "",
             "| Task | Model | " + " | ".join(METRIC_LABELS[m] for m in METRICS) + " |",
             "|---|---|" + "---|" * len(METRICS)]
    for task, res in analysed.items():
        for model, d in res["figure2"].items():
            lines.append(f"| {task} | {display(model)} | " + " | ".join(f"{d[m]:.2f}" for m in METRICS) + " |")
    return lines + [""]


# --------------------------------------------------------------------------- figures

def _style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
        "axes.edgecolor": AXIS, "axes.linewidth": 1, "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.labelcolor": INK2, "ytick.labelcolor": INK2, "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "axes.titlesize": 11,
        "axes.titleweight": "bold", "axes.titlelocation": "left"})


def plot_figure3(trained: dict, path: Path) -> None:
    """Lines: Macro-F1 vs sampling parameter, one panel per task, shared y axis."""
    _style()
    grid = bench_config()["grid"]
    keys = [f"{v:g}" for v in grid]
    fig, axes = plt.subplots(1, len(trained), figsize=(3.5 * len(trained) + 0.6, 3.5), sharey=True,
                             squeeze=False)
    lowest = 1.0
    for ax, (task, res) in zip(axes[0], trained.items()):
        ends = []
        for v, name in variants(res):
            by = res["mean"][v]["by_parameter"]
            mean = np.array([by[k]["mean"] for k in keys])
            std = np.array([by[k]["std"] for k in keys])
            lowest = min(lowest, float((mean - std).min()))
            ax.fill_between(grid, mean - std, mean + std, color=SERIES[v], alpha=0.10, linewidth=0)
            ax.plot(grid, mean, color=SERIES[v], linewidth=2, solid_capstyle="round",
                    solid_joinstyle="round", marker="o", markersize=7, markeredgecolor=SURFACE,
                    markeredgewidth=1.5, label=name, zorder=3)
            ends.append((float(mean[-1]), v))
        # value at the line end, only where the ends are far enough apart to stay readable
        ends.sort()
        for i, (y, v) in enumerate(ends):
            gaps = [abs(y - o) for j, (o, _) in enumerate(ends) if j != i]
            if not gaps or min(gaps) >= 0.02:
                ax.annotate(f"{y:.2f}", (grid[-1], y), xytext=(7, 0), textcoords="offset points",
                            va="center", fontsize=9, color=INK2)
        ax.set_title(bench_config()["tasks"][task]["display"])
        ax.set_xticks(grid)
        ax.set_xlim(grid[0] - 0.05, grid[-1] + 0.11)
        ax.set_xlabel("temperature = top-p")
        ax.grid(axis="y", color=GRID, linewidth=1)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
    axes[0][0].set_ylabel("Macro-F1 on test texts")
    axes[0][0].set_ylim(max(0.0, np.floor(lowest * 20) / 20 - 0.05), 1.0)
    by_label = {}
    for ax in axes[0]:
        by_label.update(zip(*reversed(ax.get_legend_handles_labels())))
    ncol = len(by_label) if len(trained) > 1 else min(len(by_label), 3)     # one panel is narrow
    legend_rows = -(-len(by_label) // ncol)
    fig.legend(by_label.values(), by_label.keys(), loc="upper left", bbox_to_anchor=(0.01, 0.985),
               ncol=ncol, frameon=False, handlelength=1.6, columnspacing=1.6, labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.98 - 0.07 * legend_rows))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_figure2(analysed: dict, path: Path) -> None:
    """Heatmap: Cohen's d per model (rows) and metric (columns), one panel per task."""
    _style()
    tasks = [t for t, r in analysed.items() if r["figure2"]]
    if not tasks:
        return
    cmap = LinearSegmentedColormap.from_list("blue_ramp", BLUE_RAMP)
    vmax = max(d[m] for t in tasks for d in analysed[t]["figure2"].values() for m in METRICS)
    vmax = max(1.0, float(np.ceil(vmax * 2) / 2))
    rows = max(len(analysed[t]["figure2"]) for t in tasks)
    fig, axes = plt.subplots(1, len(tasks), figsize=(4.3 * len(tasks) + 1.0, 0.5 * rows + 1.9),
                             sharey=True, squeeze=False)
    mesh = None
    for ax, task in zip(axes[0], tasks):
        models = list(analysed[task]["figure2"])
        data = np.array([[analysed[task]["figure2"][m][k] for k in METRICS] for m in models])
        mesh = ax.pcolormesh(data, cmap=cmap, vmin=0, vmax=vmax, edgecolors=SURFACE, linewidth=2)
        for r in range(data.shape[0]):
            for c in range(data.shape[1]):
                dark = cmap(min(max(data[r, c] / vmax, 0), 1))[:3]
                luminance = 0.2126 * dark[0] + 0.7152 * dark[1] + 0.0722 * dark[2]
                ax.text(c + 0.5, r + 0.5, f"{data[r, c]:.2f}", ha="center", va="center", fontsize=9,
                        color="#ffffff" if luminance < 0.45 else INK)
        ax.set_title(bench_config()["tasks"][task]["display"])
        ax.set_xticks(np.arange(len(METRICS)) + 0.5, [METRIC_LABELS[m] for m in METRICS],
                      rotation=30, ha="right")
        ax.set_yticks(np.arange(len(models)) + 0.5, [display(m) for m in models])
        ax.invert_yaxis()
        ax.tick_params(length=0)
        for side in ax.spines.values():
            side.set_visible(False)
    bar = fig.colorbar(mesh, ax=axes[0].tolist(), fraction=0.03, pad=0.02)
    bar.set_label("Cohen's d", color=INK2)
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--result-dir", type=Path, default=RESULT_DIR)
    args = p.parse_args()
    trained, analysed, checked = load_results(args.result_dir)
    paper = load_yaml("paper_targets.yaml")
    if not trained and not analysed:
        print("no results yet")
        return
    lines = ["# MAGRET reproduction — results", ""]
    if trained:
        first = next(iter(trained.values()))
        sizes = ", ".join(f"{t}: {sum(r['runs'][0]['magret']['support'].values())} test texts"
                          for t, r in trained.items())
        lines += [f"Classes: {', '.join(display(c) for c in first['classes'])}. "
                  f"Rewritten texts from: {', '.join(display(m) for m in first['rewrite_models'])}. "
                  f"Seeds: {first['seeds']} (mean ± std over seeds). {sizes}.", ""]
        if any("whitebox_models" in r for r in trained.values()):
            used = next(r["whitebox_models"] for r in trained.values() if "whitebox_models" in r)
            lines += ["SeqXGPT is our re-implementation of the baseline, fed with word-level "
                      f"log-probabilities from: {', '.join(display(m) for m in used)}.", ""]
        lines += ["Our choices and deviations are listed in [README.md](../README.md#choices).", ""]
        lines += table3(trained, paper) + table4(trained, paper) + figure3_table(trained, paper)
        plot_figure3(trained, args.result_dir / "fig3_f1_by_parameter.png")
    if analysed:
        lines += tables12(analysed, paper) + figure2_table(analysed)
        plot_figure2(analysed, args.result_dir / "fig2_cohens_d.png")
    if checked:
        lines += qa_table(checked)
    out = args.result_dir / "REPORT.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
