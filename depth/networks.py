"""Trained DEPTH: small networks on the token-by-layer map of a text. They run on the CPU.

The frozen language model gives a few numbers for every token at every layer. That table is the input:

  map        the token axis is resized to 96 columns, a 1-D CNN over the tokens gives one logit per text
  token      no resizing: dilated convolutions over the tokens as they are, one logit per text
  sentence   the same without pooling: one logit per token, averaged over each sentence

Each (quantity, layer) pair is one input channel. Quantities:
  surp       surprisal of the token at the layer
  logrank    log rank of the token in the layer's prediction
  ent        entropy of the layer's prediction
  curv       log-probability of the token against what the layer expects, in standard deviations
  surp_in    surprisal of the current input token (LensCT)
  surp_n2    surprisal of the token two ahead (LensCT)

One file per trained network in weights/networks/: five seeds, whose logits are averaged. Higher = AI.
A network that saw only the last layer ("final") is the control that shows what the layers below add.
"""
import glob
import json
import os
import re

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn

FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights", "networks")
WIDTH, MIN_TOKENS = 96, 20              # columns of a map; texts with fewer scored tokens get no score
SENTENCE_END = re.compile(r'[.!?]["\')\]]*\s+')


def quantity(name, table):
    """Scaled (tokens, layers) values of one quantity. The scalings are fixed numbers, not data statistics."""
    if name == "logrank":
        return (np.log(np.maximum(table["rank"], 1)) - 2.5) / 2.5
    if name == "ent":
        return (np.clip(table["ent"], 0, 12) - 3) / 3
    if name == "curv":
        return np.clip((table["ent"] - table["surp"]) / np.sqrt(np.maximum(table["var"], 1e-3)), -6, 6) / 2
    return (np.clip(np.nan_to_num(table[name], nan=4.0), 0, 30) - 4) / 4         # surp, surp_in, surp_n2


def layer_slice(layers, n_layers):
    """'all' (0..L), 'final' (L), 'upto:k' (0..k), 'band:a-b' (a..b)."""
    if layers == "all":
        return slice(0, n_layers + 1)
    if layers == "final":
        return slice(n_layers, n_layers + 1)
    kind, _, spec = layers.partition(":")
    a, b = (0, int(spec)) if kind == "upto" else map(int, spec.split("-"))
    return slice(a, b + 1)


class MapNet(nn.Module):
    def __init__(self, channels, width=64):
        super().__init__()
        w = width
        self.f = nn.Sequential(nn.Conv1d(channels, w, 5, padding=2), nn.BatchNorm1d(w), nn.ReLU(),
                               nn.Conv1d(w, w, 5, stride=2, padding=2), nn.BatchNorm1d(w), nn.ReLU(),
                               nn.Conv1d(w, w * 3 // 2, 3, stride=2, padding=1), nn.BatchNorm1d(w * 3 // 2), nn.ReLU())
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(w * 3, 1))

    def forward(self, x):                       # (1, channels, 96) -> logit
        h = self.f(x)
        return self.head(torch.cat([h.mean(2), h.amax(2)], 1)).squeeze()


class TokenNet(nn.Module):
    def __init__(self, channels, width=96):
        super().__init__()
        self.blocks = nn.ModuleList()
        for dilation in (1, 2, 4, 8):
            self.blocks.append(nn.Sequential(nn.Conv1d(channels, width, 5, padding=2 * dilation, dilation=dilation),
                                             nn.BatchNorm1d(width), nn.ReLU()))
            channels = width
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(2 * width, 1))

    def forward(self, x):                       # (1, channels, tokens) -> logit
        for block in self.blocks:
            x = block(x)
        return self.head(torch.cat([x.mean(2), x.amax(2)], 1)).squeeze()


class SentenceNet(nn.Module):
    def __init__(self, channels, width=96):
        super().__init__()
        layers = []
        for dilation in (1, 2, 4, 8):
            layers += [nn.Conv1d(channels, width, 5, padding=2 * dilation, dilation=dilation), nn.BatchNorm1d(width), nn.ReLU()]
            channels = width
        self.f = nn.Sequential(*layers, nn.Dropout(0.2), nn.Conv1d(width, 1, 1))

    def forward(self, x):                       # (1, channels, tokens) -> (tokens,)
        return self.f(x)[0, 0]


KINDS = {"map": MapNet, "token": TokenNet, "sentence": SentenceNet}
FIRST = {"map": "f.0.weight", "token": "blocks.0.0.weight", "sentence": "f.0.weight"}


class Network:
    """One trained run: the mean logit of its seeds."""

    def __init__(self, path):
        with safe_open(path, "pt") as f:
            self.info = {k: json.loads(v) for k, v in f.metadata().items()}
            tensors = {k: f.get_tensor(k) for k in f.keys()}
        self.kind, self.layers, self.quantities = (self.info[k] for k in ("kind", "layers", "quantities"))
        self.nets = []
        for seed in range(self.info["seeds"]):
            state = {k.split("/", 1)[1]: v.float() if v.is_floating_point() else v
                     for k, v in tensors.items() if k.startswith(f"{seed}/")}
            net = KINDS[self.kind](state[FIRST[self.kind]].shape[1])
            net.load_state_dict(state)
            self.nets.append(net.eval())

    def _input(self, tables, n_layers):
        """(1, channels, tokens or 96). `tables` keeps what other networks computed for the same text."""
        sl = layer_slice(self.layers, n_layers)
        parts = []
        for q in self.quantities:
            key = (q, "map" if self.kind == "map" else "tokens")
            if key not in tables:
                x = quantity(q, tables["table"]).astype(np.float32)
                if self.kind == "map":
                    x = torch.from_numpy(x).T[None, :, None]                    # (1, layers, 1, tokens)
                    x = F.interpolate(x, size=(1, WIDTH), mode="bilinear", align_corners=False, antialias=True)[0, :, 0]
                else:
                    x = torch.from_numpy(x.astype(np.float16).astype(np.float32)).T     # float16, as in training
                tables[key] = x
            parts.append(tables[key][sl])
        return torch.cat(parts)[None]

    @torch.inference_mode()
    def logits(self, tables, n_layers):
        """One number for map and token networks, one per token for sentence networks."""
        x = self._input(tables, n_layers)
        return np.mean([net(x).numpy() for net in self.nets], 0)


def load(proxy, folder=FOLDER, names=None):
    """{name: Network} of the networks trained on readouts of `proxy` ("gpt2-xl" or "llama2-chat")."""
    out = {}
    for path in sorted(glob.glob(os.path.join(folder, "*.safetensors"))):
        name = os.path.basename(path)[:-len(".safetensors")]
        if names is None or name in names:
            with safe_open(path, "pt") as f:
                if json.loads(f.metadata()["proxy"]) != proxy:
                    continue
            out[name] = Network(path)
    return out


def score_all(networks, table):
    """{name: logit(s)} for one text. `table`: arrays (scored tokens, layers + 1) named surp, rank and, for the
    networks that need them, ent, var, surp_in, surp_n2. Empty for a text that is too short."""
    if len(table["surp"]) < MIN_TOKENS:
        return {}
    tables, n_layers = {"table": table}, table["surp"].shape[1] - 1
    return {name: net.logits(tables, n_layers) for name, net in networks.items()}


def sentences(text, spans, token_logits, min_tokens=3):
    """[{start, end, score}] for each sentence that was read. `spans`: characters of each scored token.
    The score is the mean logit of the sentence's tokens, None if it has fewer than `min_tokens`."""
    read = int(spans[-1][1])
    ends = [m.end() for m in SENTENCE_END.finditer(text) if m.end() < read] + [read]
    which = np.searchsorted([m.end() for m in SENTENCE_END.finditer(text)], [s for s, _ in spans], side="right")
    rows, start = [], 0
    for k, end in enumerate(ends):
        mine = token_logits[which == k]
        rows.append({"start": start, "end": end, "score": float(mine.mean()) if len(mine) >= min_tokens else None})
        start = end
    return rows
