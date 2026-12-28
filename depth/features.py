"""Features computed from DEPTH's existing readout. No new language model passes."""
import numpy as np


def enrich(features, depths, final):
    profile = np.asarray(features[3:])
    delta = np.diff(profile)
    stats = []
    for section in np.split(delta, [8, 24, 40]):
        stats.extend([section.sum(), section.std(), np.abs(section).mean(),
                      section.min(), section.max(), (section > 0).mean()])
    stats.extend([np.abs(np.diff(delta)).mean(), np.max(profile)-profile[-1],
                  np.min(profile)-profile[-1], features[2]+features[0]])
    for v in (depths, final):
        v = np.asarray(v) if len(v) else np.zeros(1)
        stats.extend([v.mean(), v.std(), *np.percentile(v, [10, 25, 50, 75, 90])])
    return np.r_[features, delta, stats]


def length_bin(tokens):
    return int(tokens >= 65) + int(tokens >= 256)


def classify(models, reading):
    # Match score_texts() precision before computing tree split features.
    mask = reading.usable
    x = enrich([round(float(v), 5) for v in reading.features],
               [round(float(v), 5) for v in reading.depth[mask]],
               [round(float(v), 4) for v in reading.curves[mask, -1]])
    if not np.isfinite(x).all():
        return None
    model = models[length_bin(reading.n_scored_tokens)]
    return float(model.predict_proba(x[None, :])[0, 1])
