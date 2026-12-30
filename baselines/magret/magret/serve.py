"""Serve one local generator with llama.cpp on one GPU.

    python -m magret.serve qwen --gpu 1        # http://127.0.0.1:18081/v1

The conda-forge llama.cpp build contains both a CUDA and a Vulkan backend; without `--device` it
spreads the model over every device it can see through either, so the GPU is pinned twice: by
CUDA_VISIBLE_DEVICES and by `--device CUDA0`.
"""
from __future__ import annotations

import argparse
import json
import os
import urllib.request
from pathlib import Path

from huggingface_hub import hf_hub_download

from .config import models_config


def port_for(gpu: int) -> int:
    return int(models_config()["llamacpp"]["base_port"]) + gpu


def base_url_for(gpu: int) -> str:
    return f"http://127.0.0.1:{port_for(gpu)}/v1"


def http_json(url: str, payload: dict | None = None, timeout: float = 30) -> dict:
    """GET (or POST when `payload` is given) a JSON endpoint of a local llama-server."""
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def server_command(name: str, gpu: int) -> tuple[list[str], dict]:
    cfg = models_config()
    model, lc = cfg["models"][name], cfg["llamacpp"]
    if model["backend"] != "llamacpp":
        raise ValueError(f"{name!r} is not a llama.cpp model")
    gguf = hf_hub_download(model["gguf"]["repo"], model["gguf"]["file"])   # cached after first call
    slots = int(model.get("slots", 8))
    cmd = [str(Path(lc["server_bin"]).expanduser()), "-m", gguf, "--device", "CUDA0", "-ngl", "99",
           "-np", str(slots), "-c", str(slots * int(lc["ctx_per_slot"])), "--no-context-shift",
           "--host", "127.0.0.1", "--port", str(port_for(gpu))]
    if model.get("chat_template"):
        cmd += ["--chat-template", model["chat_template"]]
    return cmd, dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), CUDA_DEVICE_ORDER="PCI_BUS_ID")       # numbers as in nvidia-smi


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("model")
    p.add_argument("--gpu", type=int, required=True)
    args = p.parse_args()
    cmd, env = server_command(args.model, args.gpu)
    print(" ".join(cmd), flush=True)
    os.execvpe(cmd[0], cmd, env)


if __name__ == "__main__":
    main()
