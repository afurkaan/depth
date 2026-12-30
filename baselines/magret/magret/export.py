"""Train one seed of every task and keep what the app needs: weights and test predictions.

    python -m magret.export                      # MAGRET and its two ablations, seed 0
    python -m magret.export --seqxgpt            # the SeqXGPT baseline, multiclass and human-vs-machine

`magret.train` writes metrics only. This runs the same training once per task and saves
  weights/<task>.pt              feature heads and their scaling (small, in git)
  models/encoder-<task>/         the fine-tuned BERT, fp16 (220 MB each, not in git)
  weights/seqxgpt-<task>.pt      both SeqXGPT networks
  results/predictions_<task>.json, results/predictions_seqxgpt_<task>.json
                                 probabilities of every test text
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import evaluate, features as F, seqxgpt, train, whitebox
from .config import HUMAN, ROOT, load_yaml, runtime_config, task_names
from .thermal import Cooldown

WEIGHTS_DIR, MODELS_DIR, RESULTS_DIR = ROOT / "weights", ROOT / "models", ROOT / "results"


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def rows(feats: F.TaskFeatures, idx: np.ndarray, probs: dict[str, np.ndarray]) -> list[dict]:
    """One row per text: where it comes from and the class probabilities of each variant."""
    return [{"id": feats.instances[i].sample_id, "label": feats.instances[i].label,
             "setting": feats.instances[i].setting,
             **{name: [round(float(v), 4) for v in p[i]] for name, p in probs.items()}} for i in idx]


def write_predictions(path: Path, classes: list[str], seed: int, metrics: dict, table: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"classes": classes, "seed": seed, "metrics": metrics, "test": table}), encoding="utf-8")


def export_magret(task: str, feats: F.TaskFeatures, cfg: dict, seed: int, device, log, cooldown) -> None:
    parts, logits = train.fit_seed(feats, feats.models, cfg, seed, device, log, cooldown)
    metrics = train.score_seed(feats, logits)
    log("  test macro-F1: " + ", ".join(f"{v} {metrics[v]['macro_f1']:.4f}" for v in train.VARIANTS))
    WEIGHTS_DIR.mkdir(exist_ok=True)
    scale = lambda s: {"mean": torch.from_numpy(s.mean), "std": torch.from_numpy(s.std)}   # noqa: E731
    torch.save({"task": task, "seed": seed, "classes": parts["classes"], "rewrite_models": parts["rewrite_models"],
                "statistical": parts["statistical"].state_dict(), "scale_statistical": scale(parts["scale_statistical"]),
                "fusion": parts["fusion"].state_dict(), "scale_fusion": scale(parts["scale_fusion"]),
                "classifier": {k: v.cpu() for k, v in parts["encoder"].classifier.state_dict().items()},
                "pooling": cfg["semantic"]["pooling"], "max_len": cfg["semantic"]["max_len"]}, WEIGHTS_DIR / f"{task}.pt")
    out = MODELS_DIR / f"encoder-{task}"
    parts["encoder"].bert.half().cpu().save_pretrained(out)
    parts["tokenizer"].save_pretrained(out)
    test = np.where(feats.splits == "test")[0]
    write_predictions(RESULTS_DIR / f"predictions_{task}.json", parts["classes"], seed,
                      {v: {k: metrics[v][k] for k in ("macro_f1", "f1", "binary")} for v in train.VARIANTS},
                      rows(feats, test, {v: softmax(logits[v]) for v in train.VARIANTS}))


def export_seqxgpt(task: str, feats: F.TaskFeatures, cfg: dict, seed: int, device, log, cooldown, whitebox_dir: Path) -> None:
    models = whitebox.available_models(task, whitebox_dir)
    x = whitebox.word_features(task, feats.instances, models, cfg["max_words"], whitebox_dir)
    classes = [HUMAN] + feats.models
    y = np.array([classes.index(i.label) for i in feats.instances])
    values, mask = (t.to(device) for t in seqxgpt.pad(x))
    fit, val, test = (np.where(feats.splits == s)[0] for s in ("train", "val", "test"))
    lr = cfg["lr"][0] if isinstance(cfg["lr"], list) else cfg["lr"]        # the value validation chose on every task
    saved, probs, metrics = {}, {}, {}
    for name, labels, target in (("seqxgpt", classes, y), ("seqxgpt_binary", [HUMAN, "machine"], (y > 0).astype(np.int64))):
        net, _ = seqxgpt.train_model(values, mask, target, fit, val, len(labels), cfg, lr, seed, cooldown)
        share = seqxgpt.vote_shares(net, values, mask, np.arange(len(y)))
        probs[name] = share
        m = evaluate.multiclass(target[test], share[test].argmax(1), labels)
        metrics[name] = {"macro_f1": m["macro_f1"], "f1": m["f1"]}
        saved[name] = {"labels": labels, "state": {k: v.cpu() for k, v in net.state_dict().items()}}
        log(f"  {name}: test macro-F1 {m['macro_f1']:.4f}")
    torch.save({"task": task, "seed": seed, "whitebox_models": models, "max_words": values.shape[1],
                "max_tokens": cfg["whitebox"]["max_tokens"], **saved}, WEIGHTS_DIR / f"seqxgpt-{task}.pt")
    write_predictions(RESULTS_DIR / f"predictions_seqxgpt_{task}.json", classes, seed, metrics, rows(feats, test, probs))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--tasks", nargs="+", default=task_names(), choices=task_names())
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--seqxgpt", action="store_true")
    p.add_argument("--device", default=f"cuda:{runtime_config()['gpus'][0]}" if torch.cuda.is_available() else "cpu")
    p.add_argument("--feature-dir", type=Path, default=F.FEATURE_DIR)
    p.add_argument("--whitebox-dir", type=Path, default=whitebox.WHITEBOX_DIR)
    p.add_argument("--config", default="train.yaml")
    args = p.parse_args()
    cfg = load_yaml(args.config)
    log = lambda s: print(s, flush=True)   # noqa: E731
    cooldown = Cooldown(args.device, log)
    for task in args.tasks:
        feats = F.load(task, args.feature_dir)
        log(f"== {task}: {len(feats.instances)} texts, seed {args.seed}")
        if args.seqxgpt:
            export_seqxgpt(task, feats, cfg["seqxgpt"], args.seed, args.device, log, cooldown, args.whitebox_dir)
        else:
            export_magret(task, feats, cfg, args.seed, args.device, log, cooldown)
        torch.cuda.empty_cache()
    log(f"done (GPU peak {cooldown.peak} C, paused {cooldown.paused_s:.0f} s for cooling)")


if __name__ == "__main__":
    main()
