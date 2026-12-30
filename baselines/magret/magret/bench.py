"""Assemble detection instances from the benchmark prompts and the generated texts.

For a sample (one prompt) the benchmark holds one human text and, per generator model, one greedy
text plus one text per sampled setting. Detection instances are the human text and every *sampled*
machine text; the greedy texts are the rewritten texts T'_m shared by all instances of the sample.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .config import GEN_DIR, HUMAN, model_names
from .data import load_bench
from .generate import gen_path, read_records


@dataclass(frozen=True)
class Instance:
    sample_id: str
    task: str
    split: str
    label: str                  # "human" or a model name
    setting: str                # "human" or a sampled setting name
    temperature: float | None
    top_p: float | None
    text: str
    prompt: str


@dataclass
class TaskData:
    task: str
    models: list[str]                       # generators with complete greedy coverage, table order
    instances: list[Instance]
    rewrites: dict[str, dict[str, str]]     # sample_id -> model -> greedy text
    dropped: dict[str, int]                 # reason -> count


def load_task(task: str, models: list[str] | None = None, splits: list[str] | None = None,
              gen_dir: Path = GEN_DIR, require_complete: bool = True) -> TaskData:
    """Load one task. A model is used only if it has a non-empty greedy text for every sample
    (otherwise its rewrite feature would be missing); with `require_complete=False` samples
    lacking a rewrite are dropped instead."""
    samples = load_bench(task, splits)
    candidates = models if models is not None else model_names()
    records = {m: read_records(gen_path(task, m, gen_dir)) for m in candidates}
    dropped: dict[str, int] = {}

    def drop(reason: str, n: int = 1) -> None:
        dropped[reason] = dropped.get(reason, 0) + n

    greedy = {m: {r["id"]: r["text"] for r in recs if r["setting"] == "greedy" and r["text"]}
              for m, recs in records.items()}
    ids = {s.id for s in samples}
    used = []
    for m in candidates:
        missing = len(ids - greedy[m].keys())
        if missing == 0 or (not require_complete and greedy[m]):
            used.append(m)
        elif greedy[m]:
            drop(f"model {m}: greedy incomplete ({missing} of {len(ids)} missing)", 0)

    instances, rewrites = [], {}
    prompts = {s.id: s.prompt for s in samples}
    for s in samples:
        if any(s.id not in greedy[m] for m in used):
            drop("sample without all rewrites")
            continue
        rewrites[s.id] = {m: greedy[m][s.id] for m in used}
        instances.append(Instance(s.id, task, s.split, HUMAN, HUMAN, None, None, s.human, s.prompt))
    for m in used:
        for r in records[m]:
            if r["setting"] == "greedy" or r["id"] not in rewrites:
                continue
            if not r["text"]:
                drop(f"empty text ({r['finish_reason']})")
                continue
            instances.append(Instance(r["id"], task, r["split"], m, r["setting"],
                                      r["temperature"], r["top_p"], r["text"], prompts[r["id"]]))
    return TaskData(task, used, instances, rewrites, dropped)
