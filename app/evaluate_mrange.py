"""Test AUROC of the M-RangeDetector weights used in the app, saved in app/mrange_metrics.json. The page shows the
Ghostbuster values from app/option_scores.json, together with the results of all other versions.

  * Ghostbuster: the baseline's own test split, by domain
  * MAGE: the same test texts DEPTH is measured on, a data set M-RangeDetector was not trained on

    .venv/bin/python app/evaluate_mrange.py
"""
import csv
import gzip
import json
import os
import sys
import time

from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from app.detectors import ROOT, MRangeDetector  # noqa: E402
from depth.fit import sample_mage  # noqa: E402

GHOSTBUSTER = os.path.join(ROOT, "baselines/mrange/datasets/ghostbuster-indomain/all/test.jsonl.000.gz")
DOMAIN = {"essay": "essay", "wp": "cw", "reuter": "news"}


def ghostbuster():
    with gzip.open(GHOSTBUSTER, "rt", encoding="utf-8") as f:
        for r in map(json.loads, f):
            yield DOMAIN[r["domain"]], r["text"], r["label"]


def mage():
    with open(os.path.join(ROOT, "depth/data/mage_test.csv"), encoding="utf-8-sig", newline="") as f:
        raw = [row["text"] for row in csv.DictReader(f)]
    seen = {r[1].lower() for r in sample_mage("mage_train.csv", 500)}
    for i, text, human, _ in sample_mage("mage_test.csv", 250):
        if text.lower() not in seen:
            yield "mage", raw[i], int(not human)


def main():
    detector = MRangeDetector()
    detector.load()
    groups, start = {}, time.time()
    for n, (group, text, label) in enumerate([*mage(), *ghostbuster()], 1):
        p = list(detector.run(text))[-1]["p_ai"]
        groups.setdefault(group, []).append((label, p))
        if n % 200 == 0:
            print(f"{n} texts, {time.time() - start:.0f} s", flush=True)
    out = {}
    for group, rows in groups.items():
        y, p = zip(*rows)
        humans, machines = [q for t, q in rows if not t], [q for t, q in rows if t]
        out[group] = {"auroc": roc_auc_score(y, p), "accuracy": sum((q > 0.5) == t for t, q in rows) / len(rows),
                      "human_called_ai": sum(q > 0.5 for q in humans) / len(humans),
                      "ai_called_human": sum(q <= 0.5 for q in machines) / len(machines), "n": len(rows)}
    with open(os.path.join(HERE, "mrange_metrics.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
