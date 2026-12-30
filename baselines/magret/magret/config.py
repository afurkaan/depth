"""Paths and config loading."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "configs"
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw" / "sico"
BENCH_DIR = DATA_DIR / "bench"
GEN_DIR = DATA_DIR / "gen"
OUT_DIR = ROOT / "outputs"

HUMAN = "human"


@lru_cache(maxsize=None)
def load_yaml(name: str) -> dict:
    with open(CONFIG_DIR / name, encoding="utf-8") as f:
        return yaml.safe_load(f)


def bench_config() -> dict:
    return load_yaml("bench.yaml")


def models_config() -> dict:
    return load_yaml("models.yaml")


def runtime_config() -> dict:
    """GPUs and thermal limits of this machine. Another machine names its own file in MAGRET_RUNTIME_CONFIG."""
    return load_yaml(os.environ.get("MAGRET_RUNTIME_CONFIG", "runtime.yaml"))


def model_names(only_open_source: bool = False) -> list[str]:
    """Enabled generator labels, in the column order of the paper's tables."""
    cfg = models_config()
    names = [m for m in cfg["order"]
             if m in cfg["models"] and cfg["models"][m].get("enabled", True)]
    if only_open_source:
        names = [m for m in names if cfg["models"][m].get("open_source")]
    return names


def task_names() -> list[str]:
    return list(bench_config()["tasks"])
