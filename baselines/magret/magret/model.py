"""MAGRET's three trainable parts (paper Sec. 4 and "Implementation Details").

* statistical module  - classifier on the similarities between a text and each model's rewrite
                        (alone, this is the `w/o Sem` ablation)
* semantic module     - BERT encoder fine-tuned with contrastive learning plus a source classifier
                        (alone, this is the `w/o ReT` ablation: it needs no rewritten text)
* fusion              - integrates the two modules' predictions and the encoder's text-to-rewrite
                        cosine similarities (full MAGRET)

The paper fixes none of the architectural details below; see configs/train.yaml for the choices.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


def class_weights(y: np.ndarray, n_classes: int) -> torch.Tensor:
    """Inverse-frequency weights: a prompt has one human text but several texts per model."""
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    w = np.where(counts > 0, len(y) / (n_classes * np.maximum(counts, 1)), 0.0)
    return torch.tensor(w, dtype=torch.float32)


# --------------------------------------------------------------------------- feature heads

def make_head(n_in: int, n_classes: int, hidden: int, dropout: float) -> nn.Module:
    if hidden <= 0:
        return nn.Linear(n_in, n_classes)
    return nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Dropout(dropout),
                         nn.Linear(hidden, n_classes))


class Standardizer:
    def __init__(self, x: np.ndarray):
        self.mean = x.mean(axis=0, keepdims=True)
        self.std = x.std(axis=0, keepdims=True) + 1e-6

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / self.std).astype(np.float32)


def train_head(x_fit: np.ndarray, y_fit: np.ndarray, n_classes: int, *, epochs: int, hidden: int,
               dropout: float, lr: float, weight_decay: float, seed: int,
               x_val: np.ndarray | None = None, y_val: np.ndarray | None = None,
               balanced: bool = True) -> nn.Module:
    """Full-batch Adam on a small feature classifier.

    With a validation set the weights of the best validation Macro-F1 epoch are returned
    ("selecting the best weights from the evaluation dataset"); without one, the final weights.
    """
    torch.manual_seed(seed)
    net = make_head(x_fit.shape[1], n_classes, hidden, dropout)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
    weight = class_weights(y_fit, n_classes) if balanced else None
    xf, yf = torch.from_numpy(x_fit), torch.from_numpy(y_fit).long()
    best, best_state = -1.0, None
    for _ in range(epochs):
        net.train()
        opt.zero_grad()
        F.cross_entropy(net(xf), yf, weight=weight).backward()
        opt.step()
        if x_val is not None:
            score = macro_f1(y_val, predict_head(net, x_val).argmax(1))
            if score > best:
                best, best_state = score, copy.deepcopy(net.state_dict())
    if best_state is not None:
        net.load_state_dict(best_state)
    return net.eval()


@torch.no_grad()
def predict_head(net: nn.Module, x: np.ndarray) -> np.ndarray:
    net.eval()
    return net(torch.from_numpy(x)).numpy()


# --------------------------------------------------------------------------- semantic module

class SemanticEncoder(nn.Module):
    def __init__(self, encoder_name: str, n_classes: int, pooling: str = "mean"):
        super().__init__()
        self.bert = AutoModel.from_pretrained(encoder_name)
        self.pooling = pooling
        self.classifier = nn.Linear(self.bert.config.hidden_size, n_classes)

    def embed(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden = self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        if self.pooling == "cls":
            return hidden[:, 0]
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        return (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)


def contrastive_loss(anchors: torch.Tensor, rewrites: torch.Tensor, positive: torch.Tensor,
                     tau: float, margin: float) -> torch.Tensor:
    """Alignment of sampled texts with greedy rewrites of the same prompt.

    anchors (n, d), rewrites (m, d); positive[i] is the column of the rewrite produced by the same
    model as anchor i, or -1 when there is none (human text, or a model without rewrites).

    * anchor with a positive: InfoNCE over the m rewrites - pull towards its own model's greedy
      text, push from the other models' greedy texts.
    * anchor without a positive: every rewrite is a negative pair; hinge on cosine > margin.
    """
    sim = F.normalize(anchors, dim=-1) @ F.normalize(rewrites, dim=-1).T
    has_pos = positive >= 0
    loss = sim.new_zeros(())
    if has_pos.any():
        loss = loss + F.cross_entropy(sim[has_pos] / tau, positive[has_pos])
    if (~has_pos).any():
        loss = loss + F.relu(sim[~has_pos] - margin).mean()
    return loss


class TokenStore:
    """Tokenises each distinct text once."""

    def __init__(self, encoder_name: str, max_len: int):
        self.tok = AutoTokenizer.from_pretrained(encoder_name)
        self.max_len = max_len
        self.cache: dict[str, list[int]] = {}

    def batch(self, texts: list[str], device) -> tuple[torch.Tensor, torch.Tensor]:
        new = [t for t in dict.fromkeys(texts) if t not in self.cache]
        if new:
            enc = self.tok(new, truncation=True, max_length=self.max_len)["input_ids"]
            self.cache.update(zip(new, enc))
        ids = [self.cache[t] for t in texts]
        width = max(len(i) for i in ids)
        input_ids = torch.full((len(ids), width), self.tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(ids), width), dtype=torch.long)
        for r, i in enumerate(ids):
            input_ids[r, :len(i)] = torch.tensor(i)
            mask[r, :len(i)] = 1
        return input_ids.to(device), mask.to(device)


@torch.no_grad()
def encode(model: SemanticEncoder, store: TokenStore, texts: list[str], device,
           batch_size: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Embeddings and classifier logits for `texts` (deduplicated internally)."""
    model.eval()
    unique = list(dict.fromkeys(texts))
    order = sorted(range(len(unique)), key=lambda i: len(unique[i]))
    emb = np.zeros((len(unique), model.bert.config.hidden_size), dtype=np.float32)
    logits = np.zeros((len(unique), model.classifier.out_features), dtype=np.float32)
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        e = model.embed(*store.batch([unique[i] for i in idx], device))
        emb[idx] = e.float().cpu().numpy()
        logits[idx] = model.classifier(e).float().cpu().numpy()
    pos = {t: i for i, t in enumerate(unique)}
    rows = [pos[t] for t in texts]
    return emb[rows], logits[rows]


def train_semantic(texts: list[str], y: np.ndarray, sample_ids: list[str], positive: np.ndarray,
                   rewrites: dict[str, list[str]], fit: np.ndarray, val: np.ndarray, n_classes: int,
                   cfg: dict, seed: int, device, log=print, cooldown=None
                   ) -> tuple[SemanticEncoder, TokenStore]:
    """Contrastive fine-tuning of the encoder with a joint source classifier.

    texts / y / sample_ids / positive describe every instance; `fit` and `val` are index arrays.
    rewrites[sample_id] lists the greedy texts of the rewrite models, in column order.
    A batch is a group of instances of one prompt plus that prompt's rewrites, so negatives
    differ from the positive by generating model only, not by topic.
    `cooldown` (magret.thermal.Cooldown) is consulted every step and may pause the training.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SemanticEncoder(cfg["encoder"], n_classes, cfg["pooling"]).to(device)
    store = TokenStore(cfg["encoder"], cfg["max_len"])
    weight = class_weights(y[fit], n_classes).to(device)

    by_sample: dict[str, list[int]] = {}
    for i in fit:
        by_sample.setdefault(sample_ids[i], []).append(int(i))

    def batches():
        out = []
        for sid, idx in by_sample.items():
            idx = list(rng.permutation(idx))
            out += [(sid, idx[s:s + cfg["batch_size"]]) for s in range(0, len(idx), cfg["batch_size"])]
        return [out[i] for i in rng.permutation(len(out))]

    steps = cfg["epochs"] * len(batches())
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = get_linear_schedule_with_warmup(opt, int(cfg["warmup"] * steps), steps)
    y_t, pos_t = torch.from_numpy(y).long(), torch.from_numpy(positive).long()

    best, best_state, stale = -1.0, None, 0
    for epoch in range(cfg["epochs"]):
        model.train()
        total = 0.0
        plan = batches()
        for sid, idx in plan:
            if cooldown is not None:
                cooldown.check()
            emb = model.embed(*store.batch([texts[i] for i in idx] + rewrites[sid], device))
            anchors, refs = emb[:len(idx)], emb[len(idx):]
            loss = F.cross_entropy(model.classifier(anchors), y_t[idx].to(device), weight=weight)
            if cfg["contrastive_weight"] > 0 and len(refs):
                loss = loss + cfg["contrastive_weight"] * contrastive_loss(
                    anchors, refs, pos_t[idx].to(device), cfg["tau"], cfg["margin"])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += float(loss)
        _, val_logits = encode(model, store, [texts[i] for i in val], device)
        score = macro_f1(y[val], val_logits.argmax(1))
        log(f"  semantic epoch {epoch + 1:3d}: loss {total / len(plan):.4f}  val macro-F1 {score:.4f}")
        if score > best:
            best, stale = score, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if cfg["patience"] and stale >= cfg["patience"]:
                log(f"  early stop (no validation gain for {stale} epochs); best {best:.4f}")
                break
    model.load_state_dict(best_state)
    return model.eval(), store


def rewrite_cosines(emb: np.ndarray, sample_ids: list[str], rewrite_emb: dict[str, np.ndarray]
                    ) -> np.ndarray:
    """cos(E(text), E(rewrite of model j)) for every instance: shape (n, n_rewrite_models)."""
    def unit(x):
        return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)
    return np.stack([unit(rewrite_emb[sid]) @ unit(emb[i]) for i, sid in enumerate(sample_ids)])
