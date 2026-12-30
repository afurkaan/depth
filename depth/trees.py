"""The three XGBoost classifiers as plain arrays, so that the app runs without XGBoost.
(On a Mac, XGBoost needs its own OpenMP library, which can clash with the one inside PyTorch.)

    python -m depth.trees        # weights/depth-*.ubj -> weights/trees.npz, needs xgboost
"""
import os

import numpy as np

WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights")
FIELDS = ("left_children", "right_children", "split_indices", "split_conditions")


class Trees:
    """One classifier: node arrays of all its trees, one after another."""

    def __init__(self, arrays, i):
        self.left, self.right, self.feature, self.value = (arrays[f"{i}/{f}"] for f in FIELDS)
        self.roots, self.margin = arrays[f"{i}/roots"], float(arrays[f"{i}/margin"])

    def probability(self, x):
        """P(AI) of one feature vector."""
        x, at = np.asarray(x, np.float32), self.roots.copy()
        while (inner := self.left[at] >= 0).any():
            left = x[self.feature[at]] < self.value[at]
            at = np.where(inner, np.where(left, self.left[at], self.right[at]), at)
        return float(1 / (1 + np.exp(-(self.margin + self.value[at].astype(np.float64).sum()))))      # a leaf's value is its score

    def predict_proba(self, rows):
        """The same call as an XGBClassifier's."""
        p = np.array([self.probability(x) for x in rows])
        return np.column_stack([1 - p, p])


def load(path=os.path.join(WEIGHTS, "trees.npz")):
    """The classifiers for short, medium and long texts (features.length_bin)."""
    with np.load(path) as arrays:
        return [Trees(arrays, i) for i in range(3)]


def convert():
    import json
    from xgboost import XGBClassifier
    out = {}
    for i in range(3):
        model = XGBClassifier()
        model.load_model(os.path.join(WEIGHTS, f"depth-{i}.ubj"))
        learner = json.loads(bytes(model.get_booster().save_raw("json")))["learner"]
        trees = learner["gradient_booster"]["model"]["trees"]
        sizes = [len(t["left_children"]) for t in trees]
        roots = np.cumsum([0, *sizes[:-1]])
        for f in FIELDS:
            parts = [np.array(t[f]) for t in trees]
            if f.endswith("children"):
                parts = [np.where(p >= 0, p + r, -1) for p, r in zip(parts, roots)]       # positions in the joined arrays
            out[f"{i}/{f}"] = np.concatenate(parts).astype(np.float32 if f == "split_conditions" else np.int32)
        base = float(learner["learner_model_param"]["base_score"].strip("[]"))
        out[f"{i}/roots"], out[f"{i}/margin"] = roots.astype(np.int32), np.log(base / (1 - base))
    np.savez_compressed(os.path.join(WEIGHTS, "trees.npz"), **out)


if __name__ == "__main__":
    convert()
