"""SeqXGPT baseline (Wang et al., EMNLP 2023) on the benchmark, at document level.

    python -m magret.whitebox      # per-word log-probabilities under each local model, first
    python -m magret.seqxgpt       # -> outputs/results/seqxgpt_<task>.json

Network as in the original `ModelWiseTransformerClassifier`: each model's word-level NLL sequence
goes through the same five 1-D convolutions, the per-model outputs are concatenated, then
positions, LayerNorm, two self-attention layers and a linear classifier per word. Every word
carries its document's label and a document gets the label most of its words are given. (The
original decodes BMES tags with a CRF because it labels sentences inside mixed documents; whole
documents need neither.)

Two models are trained per seed: the multiclass one (Table 3, Fig. 3) and a human-vs-machine one,
which is what the paper's SeqXGPT rows of Table 4 are.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import get_linear_schedule_with_warmup

from . import evaluate, features as feat, whitebox
from .config import HUMAN, OUT_DIR, bench_config, load_yaml, runtime_config, task_names
from .model import class_weights, macro_f1
from .thermal import Cooldown
from .train import aggregate

RESULT_DIR = OUT_DIR / "results"
CONV_LAYERS = [(64, 5), (128, 3), (128, 3), (128, 3), (64, 3)]      # (channels, kernel), as upstream


class SeqXGPT(nn.Module):
    def __init__(self, n_models: int, n_classes: int, max_words: int, heads: int = 16,
                 feedforward: int = 512, layers: int = 2, dropout: float = 0.1):
        super().__init__()
        blocks, n_in = [], 1
        for n_out, kernel in CONV_LAYERS:
            blocks += [nn.Conv1d(n_in, n_out, kernel, padding=kernel // 2, bias=False), nn.ReLU()]
            n_in = n_out
        self.conv = nn.Sequential(*blocks)                 # shared by all models
        dim = n_models * n_in
        position = torch.arange(max_words).unsqueeze(1)
        freq = torch.exp(torch.arange(0, dim, 2) * (-math.log(10000.0) / dim))
        table = torch.zeros(max_words, dim)
        table[:, 0::2], table[:, 1::2] = torch.sin(position * freq), torch.cos(position * freq)
        self.register_buffer("position", table, persistent=False)
        self.norm = nn.LayerNorm(dim)
        layer = nn.TransformerEncoderLayer(dim, heads, feedforward, dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(dim, n_classes)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """x: (B, T, n_models) word NLLs, mask: (B, T) True at real words -> (B, T, n_classes)."""
        streams = [self.conv(x[:, :, j].unsqueeze(1)).transpose(1, 2) for j in range(x.shape[2])]
        h = torch.cat(streams, dim=2) + self.position[:x.shape[1]]
        h = self.encoder(self.norm(h), src_key_padding_mask=~mask)
        return self.classifier(self.dropout(h))


def pad(x: list[np.ndarray]) -> tuple[torch.Tensor, torch.Tensor]:
    """Ragged (n_words, n_models) arrays -> (N, T, n_models) values and (N, T) mask."""
    width = max(len(a) for a in x)
    values = torch.zeros(len(x), width, x[0].shape[1])
    mask = torch.zeros(len(x), width, dtype=torch.bool)
    for i, a in enumerate(x):
        values[i, :len(a)] = torch.from_numpy(a)
        mask[i, :len(a)] = True
    return values, mask


@torch.no_grad()
def vote_shares(net: SeqXGPT, values: torch.Tensor, mask: torch.Tensor, idx: np.ndarray,
                batch_size: int = 256) -> np.ndarray:
    """Share of each document's words given to each class, shape (len(idx), n_classes)."""
    net.eval()
    out = []
    for i in range(0, len(idx), batch_size):
        b = torch.as_tensor(idx[i:i + batch_size], device=values.device)
        words = net(values[b], mask[b]).argmax(2)
        votes = (F.one_hot(words, net.classifier.out_features) * mask[b].unsqueeze(2)).sum(1).float()
        out.append((votes / votes.sum(1, keepdim=True).clamp(min=1)).cpu())
    return torch.cat(out).numpy()


def predict(net: SeqXGPT, values: torch.Tensor, mask: torch.Tensor, idx: np.ndarray,
            batch_size: int = 256) -> np.ndarray:
    """Document labels by majority vote over the word predictions."""
    return vote_shares(net, values, mask, idx, batch_size).argmax(1)


def train_model(values: torch.Tensor, mask: torch.Tensor, y: np.ndarray, fit: np.ndarray,
                val: np.ndarray, n_classes: int, cfg: dict, lr: float, seed: int,
                cooldown: Cooldown | None = None) -> tuple[SeqXGPT, float]:
    """AdamW with linear warm-up and decay; returns the weights of the best validation epoch."""
    torch.manual_seed(seed)
    device = values.device
    net = SeqXGPT(values.shape[2], n_classes, values.shape[1], dropout=cfg["dropout"]).to(device)
    decay = [p for n, p in net.named_parameters() if p.ndim > 1]
    rest = [p for n, p in net.named_parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg["weight_decay"]},
                             {"params": rest, "weight_decay": 0.0}], lr=lr)
    steps = cfg["epochs"] * math.ceil(len(fit) / cfg["batch_size"])
    sched = get_linear_schedule_with_warmup(opt, int(cfg["warmup"] * steps), steps)
    weight = class_weights(y[fit], n_classes).to(device) if cfg["balanced"] else None
    labels = torch.as_tensor(y, device=device).unsqueeze(1).expand(-1, values.shape[1])
    labels = labels.masked_fill(~mask, -1)                 # every word carries the document label
    gen = torch.Generator().manual_seed(seed)
    best, best_state = -1.0, None
    for _ in range(cfg["epochs"]):
        net.train()
        order = torch.as_tensor(fit)[torch.randperm(len(fit), generator=gen)]
        for i in range(0, len(order), cfg["batch_size"]):
            b = order[i:i + cfg["batch_size"]].to(device)
            logits = net(values[b], mask[b])
            loss = F.cross_entropy(logits.flatten(0, 1), labels[b].flatten(), weight=weight,
                                   ignore_index=-1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            if cooldown is not None:
                cooldown.check()
        score = macro_f1(y[val], predict(net, values, mask, val))
        if score > best:
            best, best_state = score, copy.deepcopy(net.state_dict())
    net.load_state_dict(best_state)
    return net, best


def run_seed(values, mask, y, splits, classes, temperature, top_p, cfg, lr, seed, cooldown=None) -> dict:
    fit, val, test = (np.where(splits == s)[0] for s in ("train", "val", "test"))
    net, val_score = train_model(values, mask, y, fit, val, len(classes), cfg, lr, seed, cooldown)
    pred = predict(net, values, mask, test)
    out = evaluate.report(y[test], pred, classes, temperature[test], top_p[test], bench_config()["grid"])
    out["val_macro_f1"] = val_score
    # separately trained detector: human vs machine
    yb = (y != classes.index(HUMAN)).astype(np.int64)
    net, _ = train_model(values, mask, yb, fit, val, 2, cfg, lr, seed, cooldown)
    b = evaluate.multiclass(yb[test], predict(net, values, mask, test), [HUMAN, "machine"])
    out["binary_run"] = {"human": b["f1"][HUMAN], "machine": b["f1"]["machine"], "macro_f1": b["macro_f1"]}
    return out


def run_task(feats: feat.TaskFeatures, x: list[np.ndarray], cfg: dict, seeds: list[int], device,
             log=print, cooldown=None) -> dict:
    classes = [HUMAN] + feats.models
    y = np.array([classes.index(i.label) for i in feats.instances])
    temperature = np.array([np.nan if i.temperature is None else i.temperature
                            for i in feats.instances], dtype=float)
    top_p = np.array([np.nan if i.top_p is None else i.top_p for i in feats.instances], dtype=float)
    values, mask = (t.to(device) for t in pad(x))
    splits = feats.splits
    lrs = cfg["lr"] if isinstance(cfg["lr"], list) else [cfg["lr"]]
    lr = lrs[0]
    if len(lrs) > 1:        # learning rate chosen on the validation set, first seed
        fit, val = np.where(splits == "train")[0], np.where(splits == "val")[0]
        scores = {c: train_model(values, mask, y, fit, val, len(classes), cfg, c, seeds[0], cooldown)[1]
                  for c in lrs}
        lr = max(scores, key=scores.get)
        log("  validation macro-F1 by learning rate: "
            + ", ".join(f"{c:g}: {s:.4f}" for c, s in scores.items()) + f" -> {lr:g}")
    runs = []
    for seed in seeds:
        runs.append({"seqxgpt": run_seed(values, mask, y, splits, classes, temperature, top_p,
                                         cfg, lr, seed, cooldown)})
        r = runs[-1]["seqxgpt"]
        log(f"  seed {seed}: test macro-F1 {r['macro_f1']:.4f} (val {r['val_macro_f1']:.4f}), "
            f"binary run human {r['binary_run']['human']:.3f} machine {r['binary_run']['machine']:.3f}")
    return {"task": feats.task, "classes": classes, "seeds": seeds, "lr": lr,
            "mean": aggregate(runs), "runs": runs}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--tasks", nargs="+", default=task_names(), choices=task_names())
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--device", default=f"cuda:{runtime_config()['gpus'][0]}"
                   if torch.cuda.is_available() else "cpu",
                   help="default: first GPU of configs/runtime.yaml")
    p.add_argument("--feature-dir", type=Path, default=feat.FEATURE_DIR)
    p.add_argument("--whitebox-dir", type=Path, default=whitebox.WHITEBOX_DIR)
    p.add_argument("--out-dir", type=Path, default=RESULT_DIR)
    p.add_argument("--config", default="train.yaml")
    args = p.parse_args()
    full = load_yaml(args.config)
    cfg, seeds = full["seqxgpt"], args.seeds or full["seeds"]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    log = lambda s: print(s, flush=True)   # noqa: E731
    cooldown = Cooldown(args.device, log)
    for task in args.tasks:
        models = whitebox.available_models(task, args.whitebox_dir)
        if not (args.feature_dir / f"{task}.npz").exists() or not models:
            log(f"== {task}: no white-box features yet (python -m magret.whitebox), skipped")
            continue
        feats = feat.load(task, args.feature_dir)
        x = whitebox.word_features(task, feats.instances, models, cfg["max_words"], args.whitebox_dir)
        log(f"== {task}: {len(x)} texts, white-box models {models}, "
            f"{np.mean([len(a) for a in x]):.0f} words per text on average")
        result = run_task(feats, x, cfg, seeds, args.device, log, cooldown)
        result.update(whitebox_models=models, config=cfg)
        path = args.out_dir / f"seqxgpt_{task}.json"
        path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        r = result["mean"]["seqxgpt"]
        log("  " + ", ".join(f"{c} {r['f1'][c]['mean']:.3f}" for c in result["classes"])
            + f", macro {r['macro_f1']['mean']:.3f} ± {r['macro_f1']['std']:.3f}")
        log(f"-> {path}")


if __name__ == "__main__":
    main()
