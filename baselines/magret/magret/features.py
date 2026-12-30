"""Statistical features: similarity of every instance to every model's rewritten text.

    python -m magret.features                 # all tasks -> outputs/features/<task>.npz

`sim[i, j, k]` is METRICS[k] between instance i and the greedy rewrite of models[j].
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from .bench import Instance, TaskData, load_task
from .config import GEN_DIR, OUT_DIR, task_names
from .similarity import METRICS, Doc, similarity_vector

FEATURE_DIR = OUT_DIR / "features"


@dataclass
class TaskFeatures:
    task: str
    models: list[str]                 # rewrite models = second axis of `sim`
    instances: list[Instance]
    sim: np.ndarray                   # (n_instances, n_models, n_metrics), float32
    rewrites: dict[str, dict[str, str]]

    @property
    def labels(self) -> np.ndarray:
        return np.array([i.label for i in self.instances])

    @property
    def splits(self) -> np.ndarray:
        return np.array([i.split for i in self.instances])

    @property
    def settings(self) -> np.ndarray:
        return np.array([i.setting for i in self.instances])


def _sample_features(args) -> list[list[list[float]]]:
    prompt, texts, rewrites = args
    refs = [Doc(r, prompt) for r in rewrites]
    return [[similarity_vector(doc, ref) for ref in refs] for doc in (Doc(t, prompt) for t in texts)]


def compute(data: TaskData, workers: int = 8) -> TaskFeatures:
    by_sample: dict[str, list[int]] = {}
    for idx, inst in enumerate(data.instances):
        by_sample.setdefault(inst.sample_id, []).append(idx)
    jobs = [(data.instances[idxs[0]].prompt, [data.instances[i].text for i in idxs],
             [data.rewrites[sid][m] for m in data.models]) for sid, idxs in by_sample.items()]
    sim = np.zeros((len(data.instances), len(data.models), len(METRICS)), dtype=np.float32)
    if workers > 1 and len(jobs) > 8:
        with Pool(workers) as pool:
            results = pool.map(_sample_features, jobs, chunksize=4)
    else:
        results = [_sample_features(j) for j in jobs]
    for idxs, block in zip(by_sample.values(), results):
        sim[idxs] = np.asarray(block, dtype=np.float32)
    return TaskFeatures(data.task, data.models, data.instances, sim, data.rewrites)


def save(feats: TaskFeatures, out_dir: Path = FEATURE_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{feats.task}.npz"
    meta = {"task": feats.task, "models": feats.models, "metrics": list(METRICS),
            "instances": [asdict(i) for i in feats.instances], "rewrites": feats.rewrites}
    np.savez_compressed(path, sim=feats.sim, meta=json.dumps(meta, ensure_ascii=False))
    return path


def load(task: str, out_dir: Path = FEATURE_DIR) -> TaskFeatures:
    with np.load(out_dir / f"{task}.npz") as z:
        meta = json.loads(str(z["meta"]))
        if meta["metrics"] != list(METRICS):
            raise ValueError("feature file was built with a different metric list; rebuild it")
        return TaskFeatures(task, meta["models"], [Instance(**i) for i in meta["instances"]],
                            z["sim"], meta["rewrites"])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--tasks", nargs="+", default=task_names(), choices=task_names())
    p.add_argument("--models", nargs="+", help="default: every model with complete greedy texts")
    p.add_argument("--gen-dir", type=Path, default=GEN_DIR)
    p.add_argument("--out-dir", type=Path, default=FEATURE_DIR)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--allow-incomplete", action="store_true",
                   help="use partially generated models; samples lacking a rewrite are dropped")
    args = p.parse_args()
    for task in args.tasks:
        data = load_task(task, args.models, gen_dir=args.gen_dir,
                         require_complete=not args.allow_incomplete)
        if not data.models:
            print(f"{task}: no model with greedy texts yet, skipped")
            continue
        feats = compute(data, args.workers)
        path = save(feats, args.out_dir)
        counts = {lab: int((feats.labels == lab).sum()) for lab in ["human", *feats.models]}
        print(f"{task}: {len(feats.instances)} instances {counts} -> {path}")
        for reason, n in data.dropped.items():
            print(f"  dropped: {reason}" + (f" x{n}" if n else ""))


if __name__ == "__main__":
    main()
