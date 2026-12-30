"""Turns the stored scores of every version into what the page needs: app/option_scores.json.

    python app/fit_options.py

depth/results/version_scores.npz holds the score of every version on
  mage_ref      1,000 human and 1,000 AI texts from MAGE's training split; mage_ref_lc: 500 + 500 of them, for the
                detectors that are slow to run. None of the networks was trained on them; texts that XGBoost and logistic
                regression were trained on have no score of theirs here.                      -> P(AI) of a score
  mage_cal      1,500 human texts from MAGE's validation split                                -> level for "AI"
  mage, fresh, raid, detectrlx, ghostbuster    500 human and 500 AI texts each (fresh: 429 AI)  -> test AUROC

P(AI) is a logistic regression on the score, the log of the text length and their product. A higher score never means
a lower P(AI): the direction of every score was fixed before any test.
A text is called AI above the level that 5 % of the human texts reach, and human below the level that 10 % of the AI
texts stay under; both levels are at most, or at least, 0.5. Between them the page says "uncertain".

Averages per layer, sentence levels and the constants of the combined verdicts come from the DEPTH experiments. They are
in option_scores.json already and stay as they are.
"""
import json
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "option_scores.json")
TESTS = ("mage", "fresh", "raid", "detectrlx", "ghostbuster")
PAPERS = ("sgg-atd:", "m-range")                                  # say P(AI) themselves and keep the levels 0.45 and 0.55
PROBABILITY = ("gpt2:xgb", "gpt2:lr6000", "gpt2:lr1000")          # say P(AI) themselves


def fit(score, tokens, y):
    """Four numbers: constant, score, log length, score x log length."""
    log_n = np.log(np.maximum(tokens, 1))
    for columns in ([score, log_n, score * log_n], [score, log_n]):
        x = np.column_stack(columns)
        mean, scale = x.mean(0), x.std(0) + 1e-12
        model = LogisticRegression(C=100, class_weight="balanced", max_iter=2000).fit((x - mean) / scale, y)
        w = np.append(model.coef_[0] / scale, 0.0)[:3]
        slopes = w[0] + w[2] * np.log([10, 512]) if len(columns) == 3 else w[:1]
        if (slopes > 0).all():
            return [float(model.intercept_[0] - (model.coef_[0] / scale) @ mean), *map(float, w)]
    return [0.0, 0.0, 0.0, 0.0]          # no use in this direction: always 0.5


def main():
    with open(os.path.join(HERE, "options.json"), encoding="utf-8") as f:
        ids = [o["id"] for family in json.load(f) for group in family["groups"] for o in group["options"]]
    with open(OUT, encoding="utf-8") as f:
        out = json.load(f)
    data = dict(np.load(os.path.join(HERE, "../depth/results/version_scores.npz")))
    # verdicts from several detectors: mean z-score of the parts
    where = {"mrd": "encoder-mrd:encoder", "mage": "encoder-mage:encoder", "binoculars": "pair:binoculars",
             "map_mrd": "llama2:w4_mrd", "map_mage": "llama2:full_all"}
    sets = ("mage_ref_lc", "mage_cal", *TESTS)
    for name, v in out["combined"]["verdicts"].items():
        for s in sets:
            parts = [(data[f"{s}/{where[p]}"] - mean) / sd for p, (mean, sd) in v["parts"].items()]
            data[f"{s}/combined:{name}"] = np.mean(parts, 0)

    out["options"] = {i: {k: v for k, v in out["options"].get(i, {}).items() if k == "own"} for i in ids}
    for i in ids:
        row, detector = out["options"][i], i.split(":")[0]
        kind = "words" if detector.startswith("encoder") else "llama2" if detector == "combined" else detector.split("-")[0]
        get = lambda s: data.get(f"{s}/{i}")
        ref = next((s for s in ("mage_ref", "mage_ref_lc") if get(s) is not None and f"{s}/tokens/{kind}" in data), None)
        known = i in PROBABILITY or i.startswith(PAPERS)
        if ref and not known:
            x, n, y = get(ref), data[f"{ref}/tokens/{kind}"], data[f"{ref}/y"]
            ok = np.isfinite(x) & np.isfinite(n)
            row["fit"] = [round(v, 6) for v in fit(x[ok].astype(float), n[ok], y[ok])]
        if ref and not i.startswith(PAPERS):
            p = {}
            for s in (ref, "mage_cal"):
                x = get(s)
                if x is None:
                    continue
                if not known:
                    a, b, c, d = row["fit"]
                    log_n = np.log(np.maximum(data[f"{s}/tokens/{kind}"], 1))
                    x = 1 / (1 + np.exp(-np.clip(a + b * x + c * log_n + d * x * log_n, -35, 35)))
                p[s] = x, data[f"{s}/y"]
            human = [x[(y == 0) & np.isfinite(x)] for x, y in p.values()][-1]            # mage_cal where it was scored
            machine = p[ref][0][(p[ref][1] == 1) & np.isfinite(p[ref][0])]
            row["levels"] = [round(min(0.5, float(np.quantile(machine, 0.10))), 3), round(max(0.5, float(np.quantile(human, 0.95))), 3)]
            if row.get("fit") and not any(row["fit"]):
                row["levels"] = [0.45, 0.55]                    # a score without use: always "uncertain"
        auroc = {}
        for s in TESTS:
            x, y = get(s), data[f"{s}/y"]
            if x is None:
                continue
            ok = np.isfinite(x)                 # texts that are too short have no score
            enough = ok.mean() > 0.85
            if i.startswith(PAPERS):            # nor have texts that a paper's method was trained on; 100 of each class must be left
                enough = min(ok[y == 0].sum(), ok[y == 1].sum()) >= 100
            if enough:
                auroc[s] = round(float(roc_auc_score(y[ok], x[ok])), 3)
        if auroc:
            row["auroc"] = auroc
    out["options"]["combined:eb2_second"]["levels"] = out["options"]["combined:eb2"]["levels"]         # eb2 with a condition added
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("{\n" + ",\n".join(f' "{k}": {json.dumps(v)}' for k, v in out.items() if k != "options"))
        f.write(',\n "options": {\n' + ",\n".join(f'  "{k}": {json.dumps(v)}' for k, v in out["options"].items()) + "\n }\n}\n")
    print(f"{sum('fit' in v for v in out['options'].values())} fits, {sum('auroc' in v for v in out['options'].values())} versions with test results")


if __name__ == "__main__":
    main()
