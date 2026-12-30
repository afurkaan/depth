"""Claude generator through the Anthropic Messages API.

MAGRET needs texts sampled at chosen temperature / top-p values, which constrains the model:

* Current models (Opus 4.7 and later, Sonnet 5 / 5.5, Haiku 5.5, Fable) reject non-default
  sampling parameters. Opus 4.6, Sonnet 4.6 and Haiku 4.5 still accept them.
* They are accepted only on API version 2023-06-01; version 2026-10-21, which SDK 2.x sends by
  default, rejects them on every model. So the client pins the older version, and the values go
  through `extra_body` because the SDK no longer has the keyword arguments.
* A request may carry temperature or top_p, never both (hence `sampling: single_axis`).

Extended thinking is left off: it restricts the sampling parameters and is not part of the text
being studied. Credentials are resolved by the SDK (ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN or an
`ant auth login` profile).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import anthropic

from ..settings import Setting
from . import Backend, Generation

FINISH = {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length"}


class AnthropicBackend(Backend):
    def __init__(self, name: str, cfg: dict):
        super().__init__(name, cfg)
        self.model = cfg["model"]
        self.api_version = cfg.get("api_version")
        headers = {"anthropic-version": self.api_version} if self.api_version else None
        self.client = anthropic.Anthropic(max_retries=6, default_headers=headers)
        self.pool = ThreadPoolExecutor(max_workers=int(cfg.get("concurrency", 4)))

    @property
    def model_id(self) -> str:
        return self.model

    @staticmethod
    def sampling_body(setting: Setting) -> dict:
        if setting.greedy:
            return {"temperature": 0}
        if setting.temperature is not None and setting.top_p is not None:
            raise ValueError(
                f"setting {setting.name}: Claude accepts temperature or top_p, not both")
        if setting.temperature is not None:
            return {"temperature": setting.temperature}
        return {"top_p": setting.top_p}

    def _one(self, message: str, setting: Setting, max_new_tokens: int) -> Generation:
        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=max_new_tokens,
                messages=[{"role": "user", "content": message}],
                extra_body=self.sampling_body(setting),
            )
        except anthropic.BadRequestError as e:
            raise RuntimeError(
                f"{self.model} rejected the request ({e.message}). If this is about temperature / "
                "top_p, the model or API version does not accept sampling parameters; see "
                "configs/models.yaml.") from e
        except anthropic.AuthenticationError as e:
            raise RuntimeError("Anthropic credentials are missing or invalid.") from e
        except anthropic.PermissionDeniedError as e:
            raise RuntimeError(f"No access to {self.model}: {e.message}") from e
        except anthropic.NotFoundError as e:
            raise RuntimeError(f"Model {self.model!r} is not served: {e.message}") from e
        except anthropic.RateLimitError as e:
            raise RuntimeError("Still rate limited after retries; rerun to resume.") from e
        except anthropic.APIStatusError as e:
            raise RuntimeError(f"Anthropic API error {e.status_code}: {e.message}") from e
        except anthropic.APIConnectionError as e:
            raise RuntimeError("Could not reach the Anthropic API; rerun to resume.") from e

        n = response.usage.output_tokens
        if response.stop_reason == "refusal":
            return Generation("", "refusal", n)
        text = "".join(block.text for block in response.content if block.type == "text")
        return Generation(text, FINISH.get(response.stop_reason, str(response.stop_reason)), n)

    def generate(self, messages, setting, max_new_tokens, seed):
        # the Messages API has no seed parameter; `seed` is unused
        futures = [self.pool.submit(self._one, m, setting, max_new_tokens) for m in messages]
        return [f.result() for f in futures]

    def close(self) -> None:
        self.pool.shutdown(wait=False)
