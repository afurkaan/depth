"""The versions the page offers and what their scores mean.

options.json         one line per version. To take one off the page, delete its line or set "on" to false.
option_scores.json   written by app/fit_options.py: how a raw score becomes a probability, the two levels of the
                     verdict and the AUROC on five test sets
"""
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER_LEVELS = [0.45, 0.55]         # versions without levels of their own: only the middle is "uncertain"


def _read(name):
    with open(os.path.join(HERE, name), encoding="utf-8") as f:
        return json.load(f)


SCORES = _read("option_scores.json")


def probability(option, score, tokens):
    """P(AI) of a raw score, if both classes are equally likely. Short texts have wider scores, so the fit knows the length."""
    fit = SCORES["options"].get(option, {}).get("fit")
    if fit is None or score is None or not math.isfinite(score):
        return None
    log_n = math.log(max(tokens, 1))
    z = fit[0] + fit[1] * score + fit[2] * log_n + fit[3] * score * log_n
    return 1 / (1 + math.exp(-max(-35, min(35, z))))


def families():
    """options.json without the versions that are switched off, with levels and test results added."""
    out = []
    for family in _read("options.json"):
        groups = []
        for group in family["groups"]:
            options = [{**{k: v for k, v in o.items() if k != "on"}, "levels": PAPER_LEVELS,
                        **{k: v for k, v in SCORES["options"].get(o["id"], {}).items() if k in ("levels", "auroc", "own")}}
                       for o in group["options"] if o.get("on", True)]
            if options:
                groups.append({**group, "options": options})
        if groups:
            out.append({**family, "groups": groups})
    return out
