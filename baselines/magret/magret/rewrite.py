"""Rewritten texts for one prompt: the greedy answer of every generator model.

    python -m magret.rewrite --kind writing --prompt "Tensor completion is a challenging ..."

The four models run one after another in llama.cpp (one 7 to 9 GB model at a time fits on an 11 GB card),
with the settings of the benchmark. Needs `llama-server` and the GGUF files of configs/models.yaml.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from pathlib import Path
from typing import Iterator

from .config import bench_config, models_config, runtime_config
from .prompts import build_user_message, postprocess
from .run_local import wait_healthy
from .serve import base_url_for, http_json, server_command
from .thermal import Cooldown

PROMPT_WORDS = 30          # writing task: the model continues the first 30 words of the text


def rebuild_prompt(kind: str, text: str, given: str = "") -> str:
    """The prompt behind a text. Writing: its first 30 words. Question answering and reviews: the question, or
    the object with key words, cannot be read off the text and must be given."""
    if given.strip():
        return given.strip()
    if kind == "writing":
        return " ".join(re.findall(r"\S+", text)[:PROMPT_WORDS])
    raise ValueError(f"the {kind} task needs the prompt of the text")


def missing(names: list[str]) -> list[str]:
    """What is not on this machine: the server program or model files (not downloaded here)."""
    from huggingface_hub import try_to_load_from_cache
    cfg, out = models_config(), []
    server = Path(cfg["llamacpp"]["server_bin"]).expanduser()
    if not server.exists():
        out.append(str(cfg["llamacpp"]["server_bin"]))
    for name in names:
        gguf = cfg["models"][name]["gguf"]
        if not isinstance(try_to_load_from_cache(gguf["repo"], gguf["file"]), str):
            out.append(gguf["file"])
    return out


def answers(requests: list[tuple[str, str]], names: list[str], gpu: int, log=print) -> Iterator[tuple[str, list[str]]]:
    """Yields (model, greedy text for every (kind, prompt)) as each model finishes. The server is stopped in every case."""
    cfg = models_config()["llamacpp"]
    cooldown = Cooldown(f"cuda:{gpu}", log)
    for name in names:
        t0 = time.time()
        cmd, env = server_command(name, gpu)
        for flag, value in (("-np", "1"), ("-c", str(cfg["ctx_per_slot"]))):       # one request: one slot
            cmd[cmd.index(flag) + 1] = value
        server = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            wait_healthy(server, gpu)
            texts = []
            for kind, prompt in requests:
                answer = http_json(base_url_for(gpu) + "/chat/completions", {
                    "messages": [{"role": "user", "content": build_user_message(kind, prompt)}],
                    "temperature": 0, "top_p": 1, "max_tokens": bench_config()["max_new_tokens"], **cfg["request"]}, timeout=600)
                texts.append(postprocess(kind, prompt, answer["choices"][0]["message"]["content"] or ""))
                cooldown.check()
        finally:
            server.terminate()
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
        log(f"  {name}: {sum(len(t.split()) for t in texts)} words in {time.time() - t0:.0f} s")
        yield name, texts
        cooldown.last = 0           # read the temperature between two models in any case
        cooldown.check()


def rewrites(kind: str, prompt: str, names: list[str], gpu: int, log=print) -> Iterator[tuple[str, str]]:
    """Yields (model, greedy text) of one prompt."""
    for name, texts in answers([(kind, prompt)], names, gpu, log):
        yield name, texts[0]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--kind", choices=["writing", "qa", "review"], default="writing")
    p.add_argument("--prompt", required=True)
    p.add_argument("--models", nargs="+", default=["llama", "wizard", "qwen", "glm"])
    p.add_argument("--gpu", type=int, default=runtime_config()["gpus"][0])
    args = p.parse_args()
    import sys
    log = lambda s: print(s, file=sys.stderr, flush=True)      # noqa: E731
    print(json.dumps(dict(rewrites(args.kind, args.prompt, args.models, args.gpu, log)), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
