"""Sanity statistics of the generated texts.

    python -m magret.qa            # prints a table per task, writes outputs/results/qa_<task>.json

Per model: how many texts there are, how long they are, how many are empty, very short, cut off at
the token limit or look like a refusal - and how many sampled texts are word-for-word the greedy
text of the same prompt (those are trivially matched by their rewritten text).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from .config import GEN_DIR, OUT_DIR, model_names, task_names
from .data import load_bench
from .generate import gen_path, read_records

RESULT_DIR = OUT_DIR / "results"
# A refusal declines the task ("I'm sorry, but I can't provide ...", "I cannot write ..."). A
# review that merely opens with "I'm sorry to say ..." or "I can't even begin ..." is not one.
_UNABLE = r"(?:cannot|can['’]?t|can not|am unable to|['’]m unable to|am not able to|['’]m not able to)"
_ACT = r"(?:provide|fulfil+|write|generate|create|assist|help|comply|complete|produce|answer|give)"
REFUSAL = re.compile(
    rf"^\W*(?:(?:i['’]?m sorry|i am sorry|sorry|i apologi[sz]e)\W+(?:but\s+)?i\s*{_UNABLE}"
    rf"|i\s*{_UNABLE}\s+{_ACT}\b"
    rf"|as an? (?:ai|language model))", re.IGNORECASE)
SHORT_WORDS = 20


def task_stats(task: str, gen_dir: Path = GEN_DIR) -> dict:
    samples = load_bench(task)
    ids = {s.id for s in samples}
    out = {"human": {"texts": len(samples),
                     "words_mean": float(np.mean([len(s.human.split()) for s in samples]))}}
    for model in model_names():
        records = [r for r in read_records(gen_path(task, model, gen_dir)) if r["id"] in ids]
        if not records:
            continue
        greedy = {r["id"]: r["text"] for r in records if r["setting"] == "greedy"}
        sampled = [r for r in records if r["setting"] != "greedy"]
        same = {}
        for setting in sorted({r["setting"] for r in sampled}):
            rows = [r for r in sampled if r["setting"] == setting and r["id"] in greedy]
            same[setting] = float(np.mean([r["text"] == greedy[r["id"]] for r in rows])) if rows else None
        words = [len(r["text"].split()) for r in records]
        out[model] = {
            "texts": len(records), "greedy": len(greedy), "sampled": len(sampled),
            "words_mean": float(np.mean(words)), "words_min": int(min(words)), "words_max": int(max(words)),
            "empty": sum(not r["text"] for r in records),
            "short": sum(0 < w < SHORT_WORDS for w in words),
            "cut_off": sum(r["finish_reason"] == "length" for r in records),
            "refusals": sum(bool(REFUSAL.match(r["text"])) for r in records),
            "same_as_greedy": same,
        }
    return out


def markdown(task: str, stats: dict) -> str:
    settings = sorted({s for m, v in stats.items() if m != "human" for s in v["same_as_greedy"]})
    lines = [f"| {task} | texts | words (mean) | empty | under {SHORT_WORDS} words | cut off | refusals | "
             + " | ".join(f"= greedy at {s}" for s in settings) + " |",
             "|---|---|---|---|---|---|---|" + "---|" * len(settings),
             f"| human | {stats['human']['texts']} | {stats['human']['words_mean']:.0f} | | | | |"
             + " |" * len(settings)]
    for model, v in stats.items():
        if model == "human":
            continue
        same = [v["same_as_greedy"].get(s) for s in settings]
        lines.append(f"| {model} | {v['texts']} | {v['words_mean']:.0f} | {v['empty']} | {v['short']} | "
                     f"{v['cut_off']} | {v['refusals']} | "
                     + " | ".join("–" if x is None else f"{100 * x:.0f} %" for x in same) + " |")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--tasks", nargs="+", default=task_names(), choices=task_names())
    p.add_argument("--gen-dir", type=Path, default=GEN_DIR)
    p.add_argument("--out-dir", type=Path, default=RESULT_DIR)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for task in args.tasks:
        stats = task_stats(task, args.gen_dir)
        if len(stats) == 1:
            print(f"{task}: nothing generated yet")
            continue
        (args.out_dir / f"qa_{task}.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
        print(markdown(task, stats) + "\n")


if __name__ == "__main__":
    main()
