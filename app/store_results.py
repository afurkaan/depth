"""Compute the results of the example texts and keep them in app/stored/<id>.json.gz.

    python app/store_results.py                      # every detector this computer can run
    python app/store_results.py --only gpt2 llama2   # some of them; stored results of the others stay

The page shows stored results where a detector cannot run or would take minutes. Run this again after a change to an
example text, to a detector or to option_scores.json.
"""
import argparse
import gzip
import hashlib
import json
import os
import time

import gpu
import runner as runners
from detectors import DETECTORS, MAGRET, SeqXGPT, free_memory
from server import STORED, samples, stored

DRAWN = {49: 4, 33: 3}          # the page shows the guesses of every 4th or 3rd layer, and those of the last one


def slim(events):
    """Events without the guesses that are never drawn."""
    layers = [e["layer"] for e in events if e["type"] == "layer"]
    drawn = {*layers[::DRAWN.get(len(layers), 1)], *layers[-1:]}
    return [{**e, "guesses": []} if e["type"] == "layer" and e["layer"] not in drawn else e for e in events]


def prompt_for(d, s):
    """MAGRET knows the prompt of its own test texts. For other texts only a continuation needs none."""
    return s["prompt"] if s.get("task") == d.task else ""


def rewrite_all(detectors, texts):
    """MAGRET's language models write for all texts in one go, instead of starting again for every text."""
    wanted, table = {}, {}
    for d in detectors:
        for s in texts:
            try:
                wanted[d.kind, d.rewrite.rebuild_prompt(d.kind, s["text"].strip(), prompt_for(d, s))] = None
            except ValueError:
                pass                                                    # needs a prompt that nobody knows
    for name, answers in detectors[0].rewrite.answers(list(wanted), ["llama", "wizard", "qwen", "glm"], gpu.DEVICES[0].ask("index")):
        table[name] = dict(zip(wanted, answers))
    for d in detectors:
        d.rewrite.rewrites = lambda kind, prompt, names, *_: ((n, table[n][kind, prompt]) for n in names)


def read_all(d, texts):
    """The same for SeqXGPT, which reads the texts with these four models."""
    lines = [s["text"].strip() for s in texts]
    table = {name: dict(zip(lines, words)) for name, words in d.module.surprisals(lines, d.predictors["squad"].models, gpu.DEVICES[0].name)}
    d.module.word_surprisals = lambda text, names, device: ((n, table[n][text]) for n in names)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--only", nargs="+", metavar="DETECTOR", choices=[d.id for d in DETECTORS])
    args = ap.parse_args()
    runners.KEEP = 10_000                                               # combined verdicts ask for earlier results again
    runner, texts = runners.Runner(), samples()
    results = {s["id"]: stored(s) for s in texts}
    chosen = [d for d in DETECTORS if not args.only or d.id in args.only]

    def store(d):
        start = time.time()
        for s in texts:
            events = list(runner.job(d.id, s["text"], **({"prompt": prompt_for(d, s)} if isinstance(d, MAGRET) else {})))
            if events[-1]["type"] == "result" and not events[-1].get("needs_prompt"):
                results[s["id"]][d.id] = slim(events)
        os.makedirs(STORED, exist_ok=True)
        for s in texts:
            order = [d.id for d in DETECTORS if d.id in results[s["id"]]]
            saved = {"sha256": hashlib.sha256(s["text"].encode()).hexdigest(), "results": {i: results[s["id"]][i] for i in order}}
            with open(os.path.join(STORED, f"{s['id']}.json.gz"), "wb") as raw, gzip.GzipFile("", "wb", 9, raw, mtime=0) as f:
                f.write(json.dumps(saved, ensure_ascii=False, separators=(",", ":")).encode())
        print(f"{d.id}: stored, {time.time() - start:.0f} s", flush=True)

    quick = [d for d in DETECTORS if not d.slow and (d in chosen or any(d in x.needs for x in chosen))]
    for d in quick:
        runner.load(d)
        if d in chosen and runner.state[d.id] == "ready":
            store(d)
    for d in quick:                                                     # the others need the whole card
        if runner.state[d.id] == "ready":
            d.unload()
            runner.state[d.id] = "off"
    free_memory()

    slow = [d for d in chosen if d.slow]
    for d in slow:
        d.slow = 0                                                      # M-Range's larger models: loaded once for all texts
        if d.memory:
            runner.load(d)
            if runner.state[d.id] == "ready":
                store(d)
                d.unload()
                runner.state[d.id] = "off"
                free_memory()
    rest = [d for d in slow if not d.memory]
    for d in rest:
        runner.load(d)
    rest = [d for d in rest if runner.state[d.id] == "ready"]
    if any(isinstance(d, MAGRET) for d in rest):
        rewrite_all([d for d in rest if isinstance(d, MAGRET)], texts)
    for d in rest:
        if isinstance(d, SeqXGPT):
            read_all(d, texts)
        store(d)


if __name__ == "__main__":
    main()
