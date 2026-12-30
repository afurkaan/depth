"""Train and evaluate MAGRET and its two ablations on one task.

    python -m magret.train --tasks squad eli5 yelp            # Tables 3-4, Fig. 3
    python -m magret.train --tasks eli5 --ood                 # Table 5: open-source rewrites only
    python -m magret.train --tasks eli5 --seeds 0 --device cuda:1

Needs outputs/features/<task>.npz (python -m magret.features). Writes one JSON per task and
variant to outputs/results/.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import evaluate, features as F
from .config import (HUMAN, OUT_DIR, bench_config, load_yaml, models_config, runtime_config,
                     task_names)
from .model import (Standardizer, encode, predict_head, rewrite_cosines, train_head,
                    train_semantic)
from .thermal import Cooldown

RESULT_DIR = OUT_DIR / "results"
VARIANTS = ("magret", "wo_sem", "wo_ret")


def fit_seed(feats: F.TaskFeatures, rewrite_models: list[str], cfg: dict, seed: int, device,
             log=print, cooldown=None) -> tuple[dict, dict[str, np.ndarray]]:
    """One training run. Returns the trained parts and, for every instance, the logits of MAGRET
    and of both ablations."""
    classes = [HUMAN] + feats.models
    y = np.array([classes.index(i.label) for i in feats.instances])
    fit, val = (np.where(feats.splits == s)[0] for s in ("train", "val"))
    cols = [feats.models.index(m) for m in rewrite_models]
    sample_ids = [i.sample_id for i in feats.instances]
    texts = [i.text for i in feats.instances]
    n_classes = len(classes)

    # statistical module (w/o Sem): similarities to each rewrite
    x_stat = feats.sim[:, cols, :].reshape(len(y), -1)
    scale_stat = Standardizer(x_stat[fit])
    x_stat = scale_stat(x_stat)
    sc = cfg["statistical"]
    stat = train_head(x_stat[fit], y[fit], n_classes, epochs=sc["epochs"], hidden=sc["hidden"],
                      dropout=sc["dropout"], lr=sc["lr"], weight_decay=sc["weight_decay"],
                      seed=seed, x_val=x_stat[val], y_val=y[val])
    stat_logits = predict_head(stat, x_stat)

    # semantic module (w/o ReT): contrastive encoder + classifier; uses rewrites only in training
    positive = np.array([rewrite_models.index(i.label) if i.label in rewrite_models else -1
                         for i in feats.instances])
    rewrites = {sid: [texts_by_model[m] for m in rewrite_models]
                for sid, texts_by_model in feats.rewrites.items()}
    t0 = time.time()
    encoder, store = train_semantic(texts, y, sample_ids, positive, rewrites, fit, val, n_classes,
                                    cfg["semantic"], seed, device, log, cooldown)
    emb, sem_logits = encode(encoder, store, texts, device)
    flat = [t for sid in rewrites for t in rewrites[sid]]
    flat_emb, _ = encode(encoder, store, flat, device)
    k = len(rewrite_models)
    rewrite_emb = {sid: flat_emb[i * k:(i + 1) * k] for i, sid in enumerate(rewrites)}
    sem_cos = rewrite_cosines(emb, sample_ids, rewrite_emb)
    log(f"  semantic module done in {(time.time() - t0) / 60:.1f} min")

    # fusion (MAGRET): both modules' predictions + encoder cosines to the rewrites
    fc = cfg["fusion"]
    fuse_idx = {"val": val, "train": fit, "train+val": np.concatenate([fit, val])}[fc["fit_on"]]
    x_fuse = np.concatenate([sem_logits, stat_logits, sem_cos], axis=1)
    scale_fuse = Standardizer(x_fuse[fuse_idx])
    x_fuse = scale_fuse(x_fuse)
    fusion = train_head(x_fuse[fuse_idx], y[fuse_idx], n_classes, epochs=fc["epochs"],
                        hidden=fc["hidden"], dropout=fc["dropout"], lr=fc["lr"],
                        weight_decay=fc["weight_decay"], seed=seed)
    parts = {"classes": classes, "rewrite_models": rewrite_models, "statistical": stat,
             "scale_statistical": scale_stat, "encoder": encoder, "tokenizer": store.tok,
             "fusion": fusion, "scale_fusion": scale_fuse}
    return parts, {"magret": predict_head(fusion, x_fuse), "wo_sem": stat_logits, "wo_ret": sem_logits}


def score_seed(feats: F.TaskFeatures, logits: dict[str, np.ndarray]) -> dict:
    """Test metrics (and the validation Macro-F1) of MAGRET and both ablations."""
    classes = [HUMAN] + feats.models
    y = np.array([classes.index(i.label) for i in feats.instances])
    val, test = (np.where(feats.splits == s)[0] for s in ("val", "test"))
    temperature = np.array([np.nan if i.temperature is None else i.temperature
                            for i in feats.instances], dtype=float)
    top_p = np.array([np.nan if i.top_p is None else i.top_p for i in feats.instances], dtype=float)
    grid = bench_config()["grid"]
    out = {}
    for name in VARIANTS:
        pred = logits[name].argmax(1)
        out[name] = evaluate.report(y[test], pred[test], classes, temperature[test], top_p[test], grid)
        out[name]["val_macro_f1"] = evaluate.multiclass(y[val], pred[val], classes)["macro_f1"]
    return out


def run_seed(feats: F.TaskFeatures, rewrite_models: list[str], cfg: dict, seed: int, device,
             log=print, cooldown=None) -> dict:
    """One training run. Returns test metrics for MAGRET and both ablations."""
    parts, logits = fit_seed(feats, rewrite_models, cfg, seed, device, log, cooldown)
    del parts
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return score_seed(feats, logits)


def aggregate(runs: list[dict]) -> dict:
    """Mean and standard deviation over seeds of every number in the per-seed reports."""
    def walk(nodes):
        first = nodes[0]
        if isinstance(first, dict):
            return {k: walk([n[k] for n in nodes]) for k in first}
        if isinstance(first, list):
            return np.mean(np.array(nodes, dtype=float), axis=0).tolist()
        return {"mean": float(np.mean(nodes)), "std": float(np.std(nodes))}
    return walk(runs)


def markdown(result: dict) -> str:
    classes = result["classes"]
    lines = ["| model | " + " | ".join(classes) + " | Macro |", "|---|" + "---|" * (len(classes) + 1)]
    for v in VARIANTS:
        r = result["mean"][v]
        cells = [f"{r['f1'][c]['mean']:.3f}" for c in classes]
        lines.append(f"| {v} | " + " | ".join(cells)
                     + f" | {r['macro_f1']['mean']:.3f} ± {r['macro_f1']['std']:.3f} |")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--tasks", nargs="+", default=task_names(), choices=task_names())
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--ood", action="store_true",
                   help="rewritten texts from open-source models only (Table 5)")
    p.add_argument("--device", default=f"cuda:{runtime_config()['gpus'][0]}"
                   if torch.cuda.is_available() else "cpu",
                   help="default: first GPU of configs/runtime.yaml")
    p.add_argument("--skip-existing", action="store_true",
                   help="skip tasks whose result file already exists")
    p.add_argument("--feature-dir", type=Path, default=F.FEATURE_DIR)
    p.add_argument("--out-dir", type=Path, default=RESULT_DIR)
    p.add_argument("--config", default="train.yaml")
    args = p.parse_args()
    cfg = load_yaml(args.config)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    log = lambda s: print(s, flush=True)   # noqa: E731
    cooldown = Cooldown(args.device, log)
    for task in args.tasks:
        if args.skip_existing and (args.out_dir / f"magret_{task}_{'ood' if args.ood else 'full'}.json").exists():
            print(f"== {task}: result exists, skipped", flush=True)
            continue
        feats = F.load(task, args.feature_dir)
        rewrite_models = feats.models
        if args.ood:
            open_models = models_config()["models"]
            rewrite_models = [m for m in feats.models if open_models[m].get("open_source")]
        tag = f"{task}_{'ood' if args.ood else 'full'}"
        print(f"== {tag}: classes {[HUMAN] + feats.models}, rewrites from {rewrite_models}, "
              f"{len(feats.instances)} instances", flush=True)
        runs = []
        for seed in args.seeds or cfg["seeds"]:
            print(f" seed {seed}", flush=True)
            runs.append(run_seed(feats, rewrite_models, cfg, seed, args.device, log, cooldown))
            print("  test macro-F1: " + ", ".join(f"{v} {runs[-1][v]['macro_f1']:.4f}"
                                                 for v in VARIANTS), flush=True)
        result = {"task": task, "ood": args.ood, "classes": [HUMAN] + feats.models,
                  "rewrite_models": rewrite_models, "seeds": args.seeds or cfg["seeds"],
                  "config": cfg, "mean": aggregate(runs), "runs": runs}
        path = args.out_dir / f"magret_{tag}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print(markdown(result))
        print(f"-> {path}  (GPU peak {cooldown.peak} C, paused {cooldown.paused_s:.0f} s for cooling)",
              flush=True)


if __name__ == "__main__":
    main()
