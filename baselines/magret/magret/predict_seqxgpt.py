"""Score one text with the trained SeqXGPT baseline (weights written by `magret.export --seqxgpt`).

Word-level surprisals of the text under the four generator models are the input, so the models are loaded one
after another in 4-bit on an NVIDIA GPU (about 8 GB for the largest). One pass serves the networks of all tasks.
"""
from __future__ import annotations

import gc
from typing import Iterator

import numpy as np
import torch

from .config import ROOT, load_yaml, models_config
from .seqxgpt import SeqXGPT, vote_shares
from .whitebox import load_scorer, score_texts

WEIGHTS_DIR = ROOT / "weights"


def missing(names: list[str]) -> list[str]:
    """Generator checkpoints that are not in the local Hugging Face cache."""
    from huggingface_hub import try_to_load_from_cache
    cfg = models_config()["models"]
    return [cfg[n]["repo"] for n in names
            if not isinstance(try_to_load_from_cache(cfg[n]["repo"], "config.json", revision=cfg[n].get("revision")), str)]


def surprisals(texts: list[str], names: list[str], device: str) -> Iterator[tuple[str, list[np.ndarray]]]:
    """Yields (model, surprisal of every word of every text) as each model finishes."""
    cfg = load_yaml("train.yaml")["seqxgpt"]["whitebox"]
    for name in names:
        tok, model = load_scorer(name, device)
        try:
            yield name, score_texts(model, tok, texts, device, cfg["max_tokens"], cfg["batch_tokens"])
        finally:
            del tok, model
            gc.collect()
            torch.cuda.empty_cache()


def word_surprisals(text: str, names: list[str], device: str) -> Iterator[tuple[str, np.ndarray]]:
    """Yields (model, surprisal of every word) of one text."""
    for name, words in surprisals([text], names, device):
        yield name, words[0]


class Predictor:
    def __init__(self, task: str):
        self.w = torch.load(WEIGHTS_DIR / f"seqxgpt-{task}.pt", map_location="cpu", weights_only=True)
        self.models = self.w["whitebox_models"]
        self.nets = {}
        for name in ("seqxgpt", "seqxgpt_binary"):
            net = SeqXGPT(len(self.models), len(self.w[name]["labels"]), self.w["max_words"])
            net.load_state_dict(self.w[name]["state"])
            self.nets[name] = net.eval()

    def predict(self, words: dict[str, np.ndarray]) -> dict:
        """Share of the words given to each class, for both networks."""
        n = min(self.w["max_words"], *(len(words[m]) for m in self.models))
        x = torch.from_numpy(np.stack([words[m][:n] for m in self.models], axis=1))[None]
        mask = torch.ones(1, n, dtype=torch.bool)
        return {name: {"labels": self.w[name]["labels"], "shares": vote_shares(net, x, mask, np.array([0]))[0].tolist()}
                for name, net in self.nets.items()}
