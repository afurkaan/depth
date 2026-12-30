"""Local open-source models loaded in-process with Hugging Face transformers.

Sized for two 11 GB GTX 1080 Ti cards: either unquantised fp16 weights spread over both GPUs
(`fp16_split`), or bitsandbytes 4-/8-bit weights on a single GPU. Generation normally goes
through llama.cpp instead (magret.backends.llamacpp), which is ~3x faster on these cards; this
backend remains for `backend: hf` and as the loader for white-box scoring.
"""
from __future__ import annotations

import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from ..config import models_config
from ..settings import Setting
from . import Backend, Generation

VICUNA_SYSTEM = (
    "A chat between a curious user and an artificial intelligence assistant. The assistant gives "
    "helpful, detailed, and polite answers to the user's questions."
)


class HFBackend(Backend):
    def __init__(self, name: str, cfg: dict):
        super().__init__(name, cfg)
        hf_cfg = models_config().get("hf", {})
        self.load_mode = cfg.get("load_mode") or os.environ.get("MAGRET_HF_LOAD_MODE") \
            or hf_cfg.get("load_mode", "fp16_split")
        self.repo = cfg["repo"]
        self.revision = cfg.get("revision")
        self.template = cfg.get("hf_chat_template", "tokenizer")

        self.tok = AutoTokenizer.from_pretrained(self.repo, revision=self.revision)
        self.tok.padding_side = "left"   # decoder-only batching
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.unk_token or self.tok.eos_token

        kwargs: dict = dict(revision=self.revision, low_cpu_mem_usage=True)
        if self.load_mode == "fp16_split":
            max_memory = {int(k): v for k, v in hf_cfg.get("max_memory", {}).items()} or None
            kwargs.update(dtype=torch.float16, device_map="auto", max_memory=max_memory)
        elif self.load_mode == "fp16":
            kwargs.update(dtype=torch.float16, device_map={"": int(cfg.get("device", 0))})
        elif self.load_mode in ("4bit", "8bit"):
            if self.load_mode == "4bit":
                quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                           bnb_4bit_compute_dtype=torch.float16)
            else:
                quant = BitsAndBytesConfig(load_in_8bit=True)
            kwargs.update(quantization_config=quant, device_map={"": int(cfg.get("device", 0))})
        else:
            raise ValueError(f"unknown load_mode {self.load_mode!r}")
        self.model = AutoModelForCausalLM.from_pretrained(self.repo, **kwargs)
        self.model.eval()
        self.input_device = self.model.get_input_embeddings().weight.device

        eos = self.model.generation_config.eos_token_id
        eos = [eos] if isinstance(eos, int) else list(eos or [])
        if self.tok.eos_token_id is not None:
            eos.append(self.tok.eos_token_id)
        self.eos_ids = sorted(set(eos))

    @property
    def model_id(self) -> str:
        rev = f"@{self.revision[:10]}" if self.revision else ""
        return f"{self.repo}{rev}[{self.load_mode}]"

    def format_prompt(self, message: str) -> tuple[str, bool]:
        """Return (prompt text, whether the tokenizer should add special tokens)."""
        if self.template == "tokenizer":
            text = self.tok.apply_chat_template([{"role": "user", "content": message}],
                                                tokenize=False, add_generation_prompt=True)
            return text, False
        if self.template == "llama2":
            return f"[INST] {message.strip()} [/INST]", True
        if self.template == "vicuna":
            return f"{VICUNA_SYSTEM} USER: {message.strip()} ASSISTANT:", True
        raise ValueError(f"unknown chat_template {self.template!r}")

    @torch.inference_mode()
    def _generate_batch(self, messages, setting: Setting, max_new_tokens: int, seed: int):
        formatted = [self.format_prompt(m) for m in messages]
        add_special = formatted[0][1]
        enc = self.tok([t for t, _ in formatted], return_tensors="pt", padding=True,
                       add_special_tokens=add_special).to(self.input_device)
        kwargs = dict(max_new_tokens=max_new_tokens, pad_token_id=self.tok.pad_token_id,
                      eos_token_id=self.eos_ids, repetition_penalty=1.0)
        if setting.greedy:
            kwargs.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        else:
            # top_k=0 switches top-k off so that only temperature and top-p shape the sampling
            kwargs.update(do_sample=True, top_k=0,
                          temperature=1.0 if setting.temperature is None else setting.temperature,
                          top_p=1.0 if setting.top_p is None else setting.top_p)
        torch.manual_seed(seed)
        out = self.model.generate(**enc, **kwargs)
        new = out[:, enc["input_ids"].shape[1]:].cpu()
        eos = torch.tensor(self.eos_ids)
        results = []
        for row in new:
            hits = torch.isin(row, eos).nonzero()
            if len(hits):
                n, finish = int(hits[0]), "stop"
            else:
                n, finish = int((row != self.tok.pad_token_id).sum()), "length"
            text = self.tok.decode(row[:n], skip_special_tokens=True)
            results.append(Generation(text, finish, n))
        return results

    def generate(self, messages, setting, max_new_tokens, seed):
        try:
            return self._generate_batch(messages, setting, max_new_tokens, seed)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(messages) == 1:
                raise
            half = len(messages) // 2
            return (self.generate(messages[:half], setting, max_new_tokens, seed)
                    + self.generate(messages[half:], setting, max_new_tokens, seed + 1))

    def close(self) -> None:
        del self.model
        torch.cuda.empty_cache()
