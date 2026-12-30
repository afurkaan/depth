"""Deterministic stand-in generator for tests and dry runs (no GPU, no network)."""
from __future__ import annotations

import random

from . import Backend, Generation

WORDS = ("the of and to in is that it for as with was on be by this are or from at which but not "
         "have an they you were their one all we can has there been if more when will would who "
         "so no out up into than them only its some could time these two may then do first any "
         "new now such like other how our over also after most made many before must through").split()


class DummyBackend(Backend):
    """Each model has its own word preferences; sampling settings add noise on top."""

    @property
    def model_id(self) -> str:
        return f"dummy:{self.name}"

    def generate(self, messages, setting, max_new_tokens, seed):
        out = []
        for m in messages:
            base = random.Random(f"{self.name}|{m}")
            vocab = base.sample(WORDS, 30)
            words = [base.choice(vocab) for _ in range(60)]
            if not setting.greedy:
                noise = max(setting.temperature or 1.0, setting.top_p or 1.0)
                rnd = random.Random(f"{self.name}|{m}|{setting.name}|{seed}")
                words = [rnd.choice(vocab) if rnd.random() < 0.6 * noise else w for w in words]
            out.append(Generation(" ".join(words), "stop", len(words)))
        return out
