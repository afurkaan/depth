"""ChatGPT generator through the OpenAI Chat Completions API.

Also serves any OpenAI-compatible endpoint (llama.cpp server, Ollama, ...) via `base_url`.
Credentials come from OPENAI_API_KEY.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from openai import OpenAI

from ..settings import Setting
from . import Backend, Generation


class OpenAIBackend(Backend):
    def __init__(self, name: str, cfg: dict):
        super().__init__(name, cfg)
        self.model = cfg["model"]
        # api_key=None -> the SDK reads OPENAI_API_KEY
        self.client = OpenAI(base_url=cfg.get("base_url"), api_key=cfg.get("api_key"),
                             max_retries=int(cfg.get("max_retries", 6)),
                             timeout=float(cfg.get("timeout", 180)))
        self.pool = ThreadPoolExecutor(max_workers=int(cfg.get("concurrency", 4)))

    @property
    def model_id(self) -> str:
        return self.model

    def _one(self, message: str, setting: Setting, max_new_tokens: int, seed: int) -> Generation:
        kwargs: dict = dict(model=self.model, max_tokens=max_new_tokens, seed=seed,
                            messages=[{"role": "user", "content": message}])
        if setting.greedy:
            kwargs.update(temperature=0, top_p=1)   # paper: temperature=1e-10, top_p=1
        else:
            if setting.temperature is not None:
                kwargs["temperature"] = setting.temperature
            if setting.top_p is not None:
                kwargs["top_p"] = setting.top_p
        response = self.client.chat.completions.create(**kwargs)
        choice = response.choices[0]
        n = response.usage.completion_tokens if response.usage else None
        return Generation(choice.message.content or "", choice.finish_reason or "stop", n)

    def generate(self, messages, setting, max_new_tokens, seed):
        futures = [self.pool.submit(self._one, m, setting, max_new_tokens, seed + i)
                   for i, m in enumerate(messages)]
        return [f.result() for f in futures]

    def close(self) -> None:
        self.pool.shutdown(wait=False)
