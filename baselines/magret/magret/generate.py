"""Build MAGRET-Bench: greedy and sampled generations for every prompt, model and setting.

Resumable: one JSONL record per (sample, setting) in data/gen/<task>/<model>.jsonl; finished
records are skipped on rerun.

    python -m magret.generate --models chatgpt claude --phases greedy diagonal
    python -m magret.generate --models qwen --base-url http://127.0.0.1:18081/v1 --limit 4

Local models need a running llama.cpp server; `python -m magret.run_local` starts the servers
and calls this module for every local model.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import zlib
from pathlib import Path

from .backends import Backend, make_backend
from .config import GEN_DIR, bench_config, model_names, models_config, task_names
from .data import Sample, load_bench
from .prompts import build_user_message, postprocess
from .settings import PHASES, Setting, phase_settings


def gen_path(task: str, model: str, gen_dir: Path = GEN_DIR) -> Path:
    return gen_dir / task / f"{model}.jsonl"


def read_records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def done_keys(path: Path) -> set[tuple[str, str]]:
    return {(r["id"], r["setting"]) for r in read_records(path)}


def batch_seed(base: int, model: str, setting: str, first_id: str) -> int:
    return zlib.crc32(f"{base}|{model}|{setting}|{first_id}".encode()) & 0x7FFFFFFF


def run_setting(backend: Backend, samples: list[Sample], setting: Setting, path: Path,
                max_new_tokens: int, base_seed: int, batch_size: int, stats: dict) -> None:
    done = done_keys(path)
    todo = [s for s in samples if (s.id, setting.name) not in done]
    if not todo:
        return
    # similar prompt lengths per batch -> less padding
    todo.sort(key=lambda s: len(s.prompt), reverse=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for i in range(0, len(todo), batch_size):
            batch = todo[i:i + batch_size]
            seed = batch_seed(base_seed, backend.name, setting.name, batch[0].id)
            t0 = time.time()
            gens = backend.generate([build_user_message(s.kind, s.prompt) for s in batch],
                                    setting, max_new_tokens, seed)
            dt = time.time() - t0
            for s, g in zip(batch, gens):
                f.write(json.dumps({
                    "id": s.id, "task": s.task, "split": s.split, "idx": s.idx,
                    "model": backend.name, "setting": setting.name,
                    "temperature": setting.temperature, "top_p": setting.top_p,
                    "text": postprocess(s.kind, s.prompt, g.text), "raw": g.text,
                    "finish_reason": g.finish_reason, "n_tokens": g.n_tokens,
                    "backend_model": backend.model_id, "seed": seed,
                }, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
            stats["texts"] += len(batch)
            stats["tokens"] += sum(g.n_tokens or 0 for g in gens)
            stats["seconds"] += dt
            stats["remaining"] -= len(batch)
            rate = stats["texts"] / max(stats["seconds"], 1e-9)
            print(f"[{backend.name}] {path.parent.name} {setting.name:10s} "
                  f"{min(i + batch_size, len(todo)):4d}/{len(todo):4d}  "
                  f"{stats['tokens'] / max(stats['seconds'], 1e-9):6.1f} tok/s  "
                  f"{stats['remaining']} left, eta {stats['remaining'] / rate / 3600:5.2f} h",
                  flush=True)


def run_model(name: str, tasks: list[str], splits: list[str], phases: list[str],
              limit: int | None = None, batch_size: int | None = None,
              gen_dir: Path = GEN_DIR, **backend_overrides) -> dict:
    bench = bench_config()
    sampling = models_config()["models"][name].get("sampling", "both")
    samples = {}
    for task in tasks:
        per_split = [load_bench(task, [sp])[:limit] for sp in splits]
        samples[task] = [s for part in per_split for s in part]

    plan = [(task, setting) for phase in phases
            for setting in phase_settings(phase, bench["grid"], sampling) for task in tasks]
    remaining = sum(
        sum((s.id, setting.name) not in done_keys(gen_path(task, name, gen_dir))
            for s in samples[task])
        for task, setting in plan)
    stats = {"texts": 0, "tokens": 0, "seconds": 0.0, "remaining": remaining}
    print(f"[{name}] {remaining} generations to do "
          f"({len(plan)} task x setting cells, sampling={sampling})", flush=True)
    if remaining == 0:
        return stats

    backend = make_backend(name, **backend_overrides)
    print(f"[{name}] backend ready: {backend.model_id}", flush=True)
    try:
        for task, setting in plan:
            run_setting(backend, samples[task], setting, gen_path(task, name, gen_dir),
                        bench["max_new_tokens"], bench["seed"], batch_size or backend.batch_size,
                        stats)
    finally:
        backend.close()
    return stats


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--models", nargs="+", required=True, choices=model_names(),
                   help="enabled models only (see `enabled` in configs/models.yaml)")
    p.add_argument("--tasks", nargs="+", default=task_names(), choices=task_names())
    p.add_argument("--splits", nargs="+", default=list(bench_config()["splits"]))
    p.add_argument("--phases", nargs="+", default=list(bench_config()["phases"]), choices=PHASES)
    p.add_argument("--limit", type=int, help="first N samples per task and split (smoke tests)")
    p.add_argument("--batch-size", type=int)
    p.add_argument("--load-mode", choices=["fp16_split", "fp16", "4bit", "8bit"],
                   help="override hf.load_mode for local models")
    p.add_argument("--device", type=int, help="GPU index for single-GPU load modes")
    p.add_argument("--base-url", help="llama.cpp server of a local model (see magret.serve)")
    p.add_argument("--gen-dir", type=Path, default=GEN_DIR)
    args = p.parse_args()
    for name in args.models:
        stats = run_model(name, args.tasks, args.splits, args.phases, args.limit, args.batch_size,
                          args.gen_dir, load_mode=args.load_mode, device=args.device,
                          base_url=args.base_url)
        print(f"[{name}] finished: {stats['texts']} texts, {stats['tokens']} tokens, "
              f"{stats['seconds'] / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
