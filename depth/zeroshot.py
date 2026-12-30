"""Scores that need no training data, all from one reading of the text. Higher = more like AI text.

  raw_depth    minus the mean depth of the words (this is zero-shot DEPTH)
  top1_depth   minus the mean layer from which a word stays the model's first choice, over the words that end as its first choice
The others use the last layer only and are the known baselines:
  loglik       mean log-probability of the tokens
  logrank      minus the mean log rank of the tokens
  entropy      mean entropy of the predictions
  lrr          mean surprisal / mean log rank (DetectLLM)
  fastdetect   Fast-DetectGPT with one model: log-probability against its expected value, in standard deviations
"""
import numpy as np

from depth.scorer import MIN_WORDS, raw_depth

MIN_TOKENS = 10
NAMES = ("raw_depth", "top1_depth", "loglik", "logrank", "entropy", "lrr", "fastdetect")


def top1_depth(reading):
    if not len(reading.words):
        return None
    first = reading.word_rank[reading.scored] == 1                          # (words, layers + 1)
    first = first[first[:, -1]]
    if len(first) < MIN_WORDS:
        return None
    stays = np.logical_and.accumulate(first[:, ::-1], axis=1)[:, ::-1]      # first choice from this layer to the end
    return float(-stays.argmax(1).mean() / (first.shape[1] - 1))


def scores(reading):
    """{name: score}, None where the text is too short for it."""
    out = dict.fromkeys(NAMES)
    out["raw_depth"], out["top1_depth"] = raw_depth(reading), top1_depth(reading)
    if reading.n_scored_tokens < MIN_TOKENS:
        return out
    t = reading.table
    s, ent, var = (np.asarray(v, np.float64) for v in (t["surp"][:, -1], t["ent_final"], t["var_final"]))
    log_rank = np.log(t["rank"][:, -1].astype(np.float64)).mean()
    out.update(loglik=-s.mean(), logrank=-log_rank, entropy=ent.mean(), lrr=s.mean() / max(log_rank, 1e-6),
               fastdetect=(ent.sum() - s.sum()) / np.sqrt(max(var.sum(), 1e-12)))
    return {k: None if v is None else float(v) for k, v in out.items()}
