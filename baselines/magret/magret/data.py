"""SICO source data -> benchmark samples (prompt + human text) with stable ids."""
from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass

from .config import BENCH_DIR, RAW_DIR, bench_config


@dataclass(frozen=True)
class Sample:
    id: str            # "<task>/<split>/<idx:04d>"
    task: str
    split: str
    idx: int
    kind: str          # writing | qa | review
    prompt: str        # the rebuilt prompt P shared by every text of this sample
    human: str         # human-written text
    sico_ai: str       # gpt-3.5-turbo-0301 text shipped with SICO (reference only)


def load_raw(task: str, split: str) -> list[Sample]:
    cfg = bench_config()
    kind = cfg["tasks"][task]["kind"]
    path = RAW_DIR / task / f"{cfg['splits'][split]}.tsv"
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f, delimiter="\t"))
    header, rows = rows[0], rows[1:]
    if header[:3] != ["prompt", "human", "ai"]:
        raise ValueError(f"unexpected header in {path}: {header}")
    samples = []
    for i, row in enumerate(rows):
        prompt, human, ai = (c.strip() for c in row[:3])
        if not prompt or not human:
            raise ValueError(f"empty prompt/human in {path} row {i}")
        samples.append(Sample(f"{task}/{split}/{i:04d}", task, split, i, kind, prompt, human, ai))
    return samples


def build_bench() -> dict[str, int]:
    """Write data/bench/<task>.jsonl for every task; returns sample counts."""
    cfg = bench_config()
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    counts = {}
    for task in cfg["tasks"]:
        samples = [s for split in cfg["splits"] for s in load_raw(task, split)]
        with open(BENCH_DIR / f"{task}.jsonl", "w", encoding="utf-8") as f:
            for s in samples:
                f.write(json.dumps(asdict(s), ensure_ascii=False) + "\n")
        counts[task] = len(samples)
    return counts


def load_bench(task: str, splits: list[str] | None = None) -> list[Sample]:
    """Samples of a task, restricted to `splits` and to the per-split `limits` of bench.yaml."""
    path = BENCH_DIR / f"{task}.jsonl"
    if not path.exists():
        build_bench()
    limits = bench_config().get("limits") or {}
    with open(path, encoding="utf-8") as f:
        samples = [Sample(**json.loads(line)) for line in f]
    return [s for s in samples
            if (splits is None or s.split in splits)
            and (limits.get(s.split) is None or s.idx < limits[s.split])]


if __name__ == "__main__":
    for task, n in build_bench().items():
        by_split = {}
        for s in load_bench(task):
            by_split[s.split] = by_split.get(s.split, 0) + 1
        print(f"{task}: {n} samples {by_split}")
