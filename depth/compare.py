"""Compare two DEPTH classifiers on exactly the same cached MAGE test rows."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from depth.fit import sample_mage

ROOT = Path(__file__).parent


def scores(path, x):
    c = json.loads(Path(path).read_text())["classifier"]
    return ((x - c["mean"]) / c["scale"]) @ c["coef"] + c["intercept"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("old")
    parser.add_argument("new")
    args = parser.parse_args()
    cache = {r["row"]: r for r in map(json.loads, (ROOT / "cache/mage_test.jsonl").read_text().splitlines())}
    rows = [cache[i] for i, _, _, _ in sample_mage("mage_test.csv", 250)]
    x = np.array([r["features"] for r in rows])
    y = np.array([not r["human"] for r in rows])
    n = np.array([r["tokens"] for r in rows])
    domains = np.array([r["domain"] for r in rows])
    old, new = scores(args.old, x), scores(args.new, x)
    groups = {"All": n >= 0, "<65 tokens": n < 65, "65–255 tokens": (65 <= n) & (n < 256),
              "256+ tokens": n >= 256}
    groups.update({d: domains == d for d in sorted(set(domains))})
    print("| MAGE | n | Old AUROC | New AUROC | Old accuracy | New accuracy |")
    print("|---|---:|---:|---:|---:|---:|")
    for name, m in groups.items():
        auc = [roc_auc_score(y[m], s[m]) for s in (old, new)]
        acc = [np.mean((s[m] >= 0) == y[m]) for s in (old, new)]
        print(f"| {name} | {m.sum()} | {auc[0]:.4f} | {auc[1]:.4f} | {acc[0]:.3f} | {acc[1]:.3f} |")
    rng = np.random.default_rng(42)
    deltas = []
    for _ in range(2000):
        i = rng.integers(0, len(y), len(y))
        deltas.append(roc_auc_score(y[i], new[i]) - roc_auc_score(y[i], old[i]))
    low, high = np.quantile(deltas, [.025, .975])
    print(f"\nPaired bootstrap 95% interval for AUROC change (2,000 resamples, seed 42): [{low:.4f}, {high:.4f}].")
    for name, s in (("Old", old), ("New", new)):
        print(f"\n{name} false positive rate {np.mean(s[~y] >= 0):.3f}, false negative rate {np.mean(s[y] < 0):.3f}.")


if __name__ == "__main__":
    main()
