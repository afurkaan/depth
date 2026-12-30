"""Score one text with the trained MAGRET of one task (weights written by magret.export).

    from magret.predict import Predictor
    Predictor("squad").predict(text, prompt, {"llama": ..., "wizard": ..., "qwen": ..., "glm": ...})

Returns the class probabilities of MAGRET and of its two ablations and the six similarities to every rewrite.
"""
from __future__ import annotations

import numpy as np
import torch

from .config import ROOT, bench_config
from .model import make_head, predict_head
from .similarity import METRICS, Doc, similarity_vector

WEIGHTS_DIR, MODELS_DIR = ROOT / "weights", ROOT / "models"


def files(task: str) -> list:
    return [WEIGHTS_DIR / f"{task}.pt", MODELS_DIR / f"encoder-{task}" / "model.safetensors"]


def _head(state: dict) -> torch.nn.Module:
    """A feature head rebuilt from its weights (one hidden layer, or linear)."""
    if "weight" in state:
        net = make_head(state["weight"].shape[1], state["weight"].shape[0], 0, 0.0)
    else:
        net = make_head(state["0.weight"].shape[1], state["3.weight"].shape[0], state["0.weight"].shape[0], 0.0)
    net.load_state_dict(state)
    return net.eval()


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


class Predictor:
    def __init__(self, task: str, device: str = "cpu"):
        from transformers import AutoModel, AutoTokenizer
        self.task, self.device, self.kind = task, device, bench_config()["tasks"][task]["kind"]
        self.w = torch.load(WEIGHTS_DIR / f"{task}.pt", map_location="cpu", weights_only=True)
        self.classes, self.models = self.w["classes"], self.w["rewrite_models"]
        self.statistical, self.fusion = _head(self.w["statistical"]), _head(self.w["fusion"])
        self.classifier = torch.nn.Linear(self.w["classifier"]["weight"].shape[1], len(self.classes))
        self.classifier.load_state_dict(self.w["classifier"])
        folder = MODELS_DIR / f"encoder-{task}"
        self.tok = AutoTokenizer.from_pretrained(folder)
        self.bert = AutoModel.from_pretrained(folder, dtype=torch.float32).to(device).eval()

    def _scale(self, name: str, x: np.ndarray) -> np.ndarray:
        s = self.w[f"scale_{name}"]
        return ((x - s["mean"].numpy()) / s["std"].numpy()).astype(np.float32)

    @torch.inference_mode()
    def _embed(self, text: str) -> torch.Tensor:
        enc = self.tok([text], truncation=True, max_length=self.w["max_len"], return_tensors="pt").to(self.device)
        hidden = self.bert(**enc).last_hidden_state[0].float().cpu()
        return hidden[0] if self.w["pooling"] == "cls" else hidden.mean(0)

    def semantic(self, text: str) -> tuple[np.ndarray, np.ndarray]:
        """Embedding and class logits of the encoder alone (the w/o ReT ablation: no rewrites needed)."""
        e = self._embed(text)
        with torch.inference_mode():
            return e.numpy(), self.classifier(e[None]).numpy()[0]

    def predict(self, text: str, prompt: str, rewrites: dict[str, str]) -> dict:
        doc = Doc(text, prompt)
        sim = np.array([similarity_vector(doc, Doc(rewrites[m], prompt)) for m in self.models], dtype=np.float32)
        stat = predict_head(self.statistical, self._scale("statistical", sim.reshape(1, -1)))[0]
        emb, sem = self.semantic(text)
        unit = lambda v: v / max(float(np.linalg.norm(v)), 1e-9)      # noqa: E731
        cos = np.array([unit(emb) @ unit(self._embed(rewrites[m]).numpy()) for m in self.models], dtype=np.float32)
        fused = predict_head(self.fusion, self._scale("fusion", np.concatenate([sem, stat, cos])[None]))[0]
        return {"classes": self.classes, "models": self.models, "metrics": list(METRICS),
                "probabilities": {"magret": _softmax(fused).tolist(), "wo_sem": _softmax(stat).tolist(), "wo_ret": _softmax(sem).tolist()},
                "similarity": sim.tolist(), "encoder_cosine": cos.tolist()}
