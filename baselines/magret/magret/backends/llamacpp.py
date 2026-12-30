"""Local open-source generators served by llama.cpp's `llama-server` (see magret.serve).

The server speaks the OpenAI Chat Completions protocol, so this only adds llama.cpp's sampler
switches and two safeguards:

* the server must be serving the GGUF file configured for this model (servers are addressed by
  port, so a mix-up would silently mislabel a whole model's texts);
* greedy texts are requested one at a time unless `llamacpp.greedy_parallel` is set. Parallel
  slots are batched on the GPU, and the resulting floating-point noise occasionally flips an
  argmax, so batched greedy decoding is not reproducible; single-stream decoding is.
"""
from __future__ import annotations

import os
from pathlib import Path

from ..config import models_config
from ..serve import http_json
from . import Generation
from .openai_api import OpenAIBackend


class LlamaCppBackend(OpenAIBackend):
    def __init__(self, name: str, cfg: dict):
        base_url = cfg.get("base_url") or os.environ.get(f"MAGRET_BASE_URL_{name.upper()}")
        if not base_url:
            raise ValueError(
                f"model {name!r} is served by llama.cpp: start it with `python -m magret.serve "
                f"{name} --gpu N` and pass --base-url (or use `python -m magret.run_local`)")
        cfg = dict(cfg, base_url=base_url, model=name, concurrency=cfg.get("slots", 8),
                   api_key="none", max_retries=2, timeout=900)
        cfg.setdefault("batch_size", 6 * cfg["concurrency"])   # keep every slot busy
        super().__init__(name, cfg)
        self.extra_body = dict(models_config()["llamacpp"]["request"])
        self.greedy_parallel = bool(models_config()["llamacpp"].get("greedy_parallel", False))

        props = http_json(base_url.rstrip("/").removesuffix("/v1") + "/props")
        served = Path(props["model_path"]).name
        if served != cfg["gguf"]["file"]:
            raise RuntimeError(f"{base_url} serves {served}, but model {name!r} is configured "
                               f"as {cfg['gguf']['file']}")
        self._model_id = f"llama.cpp[{props.get('build_info', '?')}]:{served}"

    @property
    def model_id(self) -> str:
        return self._model_id

    def _one(self, message, setting, max_new_tokens, seed) -> Generation:
        kwargs: dict = dict(model=self.model, max_tokens=max_new_tokens, seed=seed,
                            messages=[{"role": "user", "content": message}],
                            extra_body=self.extra_body)
        if setting.greedy:
            kwargs.update(temperature=0, top_p=1)
        else:
            kwargs.update(temperature=1.0 if setting.temperature is None else setting.temperature,
                          top_p=1.0 if setting.top_p is None else setting.top_p)
        response = self.client.chat.completions.create(**kwargs)
        choice = response.choices[0]
        return Generation(choice.message.content or "", choice.finish_reason or "stop",
                          response.usage.completion_tokens if response.usage else None)

    def generate(self, messages, setting, max_new_tokens, seed):
        if setting.greedy and not self.greedy_parallel:
            return [self._one(m, setting, max_new_tokens, seed) for m in messages]
        return super().generate(messages, setting, max_new_tokens, seed)
