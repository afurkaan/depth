"""Text-generation backends: local transformers models and the two closed-source APIs."""
from __future__ import annotations

from dataclasses import dataclass

from ..config import models_config
from ..settings import Setting


@dataclass
class Generation:
    text: str                 # raw model output
    finish_reason: str        # stop | length | refusal | content_filter
    n_tokens: int | None      # completion tokens, when the backend reports them


class Backend:
    """One generator model. `generate` answers each user message independently."""

    def __init__(self, name: str, cfg: dict):
        self.name = name
        self.cfg = cfg
        self.sampling: str = cfg.get("sampling", "both")
        self.batch_size: int = int(cfg.get("batch_size", cfg.get("concurrency", 4)))

    @property
    def model_id(self) -> str:
        raise NotImplementedError

    def generate(self, messages: list[str], setting: Setting, max_new_tokens: int,
                 seed: int) -> list[Generation]:
        raise NotImplementedError

    def close(self) -> None:
        pass


def make_backend(name: str, **overrides) -> Backend:
    cfg = dict(models_config()["models"][name])
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    kind = cfg["backend"]
    if kind == "hf":
        from .hf import HFBackend
        return HFBackend(name, cfg)
    if kind == "llamacpp":
        from .llamacpp import LlamaCppBackend
        return LlamaCppBackend(name, cfg)
    if kind == "openai":
        from .openai_api import OpenAIBackend
        return OpenAIBackend(name, cfg)
    if kind == "anthropic":
        from .anthropic_api import AnthropicBackend
        return AnthropicBackend(name, cfg)
    if kind == "dummy":
        from .dummy import DummyBackend
        return DummyBackend(name, cfg)
    raise ValueError(f"unknown backend {kind!r} for model {name!r}")
