"""Fit what DEPTH needs besides the frozen model, from MAGE reference texts:

  * f, the normal depth of human words by final surprisal        (human texts only)
  * the classifier: logistic regression on 3 final-layer statistics + the 49-value layer profile
  * the mean layer profile of human and machine texts            (only drawn in the app)

    python depth/fit.py --per_class 3000      # size used in the report
    python depth/fit.py --per_class 500       # quick version

Scored texts are kept in depth/cache, so an interrupted run continues and a larger run reuses a smaller one.
"""
import argparse
import csv
import json
import os
import random
import re
import sys
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from depth.scorer import HERE, DepthReader, HumanReference, residual_score  # noqa: E402

OUT = os.path.join(HERE, "weights", "gpt2-xl.json")
csv.field_size_limit(sys.maxsize)


def clean(text):
    """One line, single spaces: layout must not give the label away."""
    return re.sub(r"\s+", " ", text).strip()


def sample_mage(name, per_class, seed=0):
    """Balanced over label and domain. Rows come in a fixed order, so a smaller sample is a prefix of a larger one."""
    groups = {}
    with open(os.path.join(HERE, "data", name), encoding="utf-8-sig", newline="") as f:
        for i, row in enumerate(csv.DictReader(f)):
            human = row["label"] == "1"
            domain = re.split(r"_(human|machine)", row["src"])[0]
            groups.setdefault((human, domain), []).append((i, clean(row["text"]), human, domain))
    rng, out = random.Random(seed), []
    for human in (True, False):
        pools = [rows for (h, _), rows in sorted(groups.items()) if h == human]
        for p in pools:
            rng.shuffle(p)
        turn = [p[j] for j in range(max(map(len, pools))) for p in pools if j < len(p)]
        out += [r for r in turn if len(r[1].split()) >= 20][:per_class]
    return out


def score_texts(reader, rows, cache):
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    done = {}
    if os.path.exists(cache):
        done = {r["row"]: r for r in map(json.loads, open(cache))}
    todo = [r for r in rows if r[0] not in done]
    print(f"{os.path.basename(cache)}: {len(rows)} texts, {len(todo)} to score", flush=True)
    t0, tokens = time.time(), 0
    with open(cache, "a") as f:
        for n, (i, text, human, domain) in enumerate(todo, 1):
            r = reader.read(text)
            tokens += r.n_tokens
            m = r.usable
            rec = {"row": i, "human": human, "domain": domain, "features": [round(float(x), 5) for x in r.features],
                   "depth": [round(float(x), 5) for x in r.depth[m]],
                   "final": [round(float(x), 4) for x in r.curves[m, -1]], "tokens": r.n_scored_tokens}
            f.write(json.dumps(rec) + "\n")
            done[i] = rec
            if n % 50 == 0:
                f.flush()
                dt = time.time() - t0
                print(f"  {n}/{len(todo)}  {tokens / dt:.0f} tok/s  {dt / n * (len(todo) - n) / 60:.1f} min left", flush=True)
    return [r for r in (done[x[0]] for x in rows) if np.isfinite(r["features"]).all()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_class", type=int, default=3000)
    ap.add_argument("--test_per_class", type=int, default=250)
    ap.add_argument("--select", action="store_true", help="Select profile basis and C by training CV")
    ap.add_argument("--output", default=OUT)
    args = ap.parse_args()

    train = sample_mage("mage_train.csv", args.per_class)
    seen = {r[1].lower() for r in train}
    test = [r for r in sample_mage("mage_test.csv", args.test_per_class) if r[1].lower() not in seen]
    reader = DepthReader()
    tr = score_texts(reader, train, os.path.join(HERE, "cache", "mage_train.jsonl"))
    te = score_texts(reader, test, os.path.join(HERE, "cache", "mage_test.jsonl"))

    human = [r for r in tr if r["human"]]
    ref = HumanReference.fit(np.concatenate([r["final"] for r in human]), np.concatenate([r["depth"] for r in human]))
    x, y = np.array([r["features"] for r in tr]), np.array([not r["human"] for r in tr], int)
    selection = None
    if args.select:
        from depth.selection import select
        classifier, selection = select(x, y, [r["domain"] for r in tr])
    else:
        sc, lr = make_pipeline(StandardScaler(), LogisticRegression(
            C=1.0, class_weight="balanced", max_iter=5000)).fit(x, y)
        classifier = dict(mean=sc.mean_.tolist(), scale=sc.scale_.tolist(),
                          coef=lr.coef_[0].tolist(), intercept=float(lr.intercept_[0]))

    xt, yt = np.array([r["features"] for r in te]), np.array([not r["human"] for r in te], int)
    z = (xt - classifier["mean"]) / classifier["scale"]
    p = 1 / (1 + np.exp(-(z @ classifier["coef"] + classifier["intercept"])))
    resid = [-np.mean(np.array(r["depth"]) - ref(np.array(r["final"]))) if len(r["depth"]) >= 10 else np.nan for r in te]
    ok = ~np.isnan(resid)
    metrics = {"auroc": roc_auc_score(yt, p), "accuracy": float(((p >= 0.5) == yt).mean()),
               "auroc_residual": roc_auc_score(yt[ok], np.array(resid)[ok]), "n_test": len(te)}
    human_resid = [-np.mean(np.array(r["depth"]) - ref(np.array(r["final"]))) for r in human if len(r["depth"]) >= 10]
    out = {
        "model": "gpt2-xl", "n_reference": len(tr), "metrics": metrics,
        "reference": {"edges": ref.edges.tolist(), "values": ref.values.tolist()},
        "classifier": classifier,
        "profiles": {"human": x[y == 0][:, 3:].mean(0).tolist(), "machine": x[y == 1][:, 3:].mean(0).tolist()},
        "human_residual_quantiles": np.quantile(human_resid, [0.05, 0.25, 0.5, 0.75, 0.95]).tolist(),
    }
    if selection:
        out["selection"] = selection
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    json.dump(out, open(args.output, "w"), indent=1)
    print(json.dumps(metrics, indent=1), "\nsaved", args.output)


if __name__ == "__main__":
    main()
