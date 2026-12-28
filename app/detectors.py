"""The detectors the app can run. To add one, write a class like SGGATD below and put it in DETECTORS.

A detector has:
  id, name     shown in the list; texts for the page live in web/i18n.js under methods.<id>
  paper        link or None
  missing()    list of files that must exist, empty when it can run
  load()       load weights once, at start-up
  run(text)    generator of dicts. The last one must be {"type": "result", "p_ai": float or None, ...};
               earlier ones are optional progress for the page.
"""
import importlib
import json
import os
import re
import sys
import threading

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GPU = threading.Lock()        # DEPTH and M-RangeDetector share the GPU: one of them at a time


def import_from(folder, name):
    """Import <folder>/<name>.py. Baselines all have files such as train.py, so their modules are taken
    out of sys.modules afterwards and cannot be mixed up."""
    folder = os.path.join(ROOT, folder)
    sys.path.insert(0, folder)
    try:
        return importlib.import_module(name)
    finally:
        sys.path.remove(folder)
        for key, mod in list(sys.modules.items()):
            if (getattr(mod, "__file__", None) or "").startswith(folder + os.sep):
                del sys.modules[key]


def rounded(values, digits):
    return [None if v is None or not np.isfinite(v) else round(float(v), digits) for v in values]


class Detector:
    id = name = paper = None
    files = []            # needed files, relative to the repository
    planned = False       # True: listed, but the code is not in the repository yet

    def missing(self):
        return [f for f in self.files if not os.path.exists(os.path.join(ROOT, f))]

    def load(self):
        raise NotImplementedError

    def metrics(self):
        """AUROC on texts not seen in training, {"all": x} or one value per domain."""
        return None

    def run(self, text):
        raise NotImplementedError


class Depth(Detector):
    id, name = "depth", "DEPTH"
    files = ["depth/models/gpt2-xl/model.safetensors", "depth/models/lens-gpt2-xl/params.pt", "depth/weights/gpt2-xl.json"]

    files += ["depth/weights/classifier.json"] + [f"depth/weights/depth-{i}.ubj" for i in range(3)]

    def load(self):
        sys.path.insert(0, ROOT)
        from xgboost import XGBClassifier
        from depth.features import classify
        self.classify = classify
        with open(os.path.join(ROOT, self.files[3])) as f:
            self.test_metrics = json.load(f)["mage"]
        self.classifiers = []
        for path in self.files[4:]:
            model = XGBClassifier(n_jobs=1)
            model.load_model(os.path.join(ROOT, path))
            self.classifiers.append(model)
        from depth.scorer import DepthReader, HumanReference, residual_score
        self.w = json.load(open(os.path.join(ROOT, self.files[2])))
        self.reference = HumanReference(**self.w["reference"])
        self.residual_score = residual_score
        self.reader = DepthReader()
        self.reader.lock = GPU
        self.reader.read("The first pass compiles the kernels, so it is done here and not on the first request.")

    def metrics(self):
        return {"all": self.test_metrics["auroc"]}

    def run(self, text):
        # The model sees one line with single spaces, as in the experiments, so that layout cannot decide.
        # The words are the same ones in the same order; the page gets their places in the text as typed.
        places = [[m.start(), m.end()] for m in re.finditer(r"\S+", text)]
        for event in self.reader.stream(" ".join(text.split())):
            if event[0] == "words":
                _, words, scored, truncated, n_tokens = event
                yield {"type": "words", "spans": places[:len(words)], "scored": scored.tolist(),
                       "truncated": truncated, "tokens": n_tokens, "layers": self.reader.n_layers,
                       "profiles": {k: rounded(v, 3) for k, v in self.w["profiles"].items()}}
            elif event[0] == "layer":
                _, layer, surprisal, guesses = event
                yield {"type": "layer", "layer": layer, "surprisal": rounded(surprisal, 2),
                       "guesses": [guesses.get(i) for i in range(len(surprisal))]}
            else:
                r = event[1]
                residual, score = self.residual_score(r, self.reference)
                normal = np.where(np.isnan(residual), np.nan, r.depth - residual)
                enough = score is not None and np.isfinite(r.features).all()
                yield {"type": "result", "p_ai": self.classify(self.classifiers, r) if enough else None,
                       "depth": rounded(r.depth, 3), "residual": rounded(residual, 3), "normal": rounded(normal, 3),
                       "profile": rounded(r.profile, 3), "score": score, "scored_tokens": r.n_scored_tokens}


class SGGATD(Detector):
    id, name = "sgg-atd", "SGG-ATD"
    paper = "https://aclanthology.org/2025.findings-ijcnlp.84/"
    files = ["baselines/sgg-atd/weights/sgg-atd-all.pt", "baselines/sgg-atd/models/cc.en.300.bin"]

    def load(self):
        self.model = import_from("baselines/sgg-atd/src", "predict").SGGATDPredictor()

    def metrics(self):
        m = self.model.info["metrics"]           # by domain: the average hides that only essays work
        return {d: m[d]["auroc"] for d in ("essay", "cw", "news")}

    def run(self, text):
        r = self.model.predict(text)
        if not r["masked"]:
            r["p_ai"] = None                 # no nouns or verbs: nothing to judge
        yield {"type": "result", **r}


class MRangeDetector(Detector):
    id, name = "m-range", "M-RangeDetector"
    paper = "https://aclanthology.org/2025.findings-acl.469/"
    checkpoint = "baselines/mrange/outputs/ghostbuster/indomain_all/best.pt"
    proxy = "baselines/mrange/data/models/Llama-3.2-1B"
    files = [checkpoint]
    for filename in ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"):
        files.append(os.path.join(proxy, filename))

    def load(self):
        import torch
        cli = import_from("baselines/mrange", "mrange.cli")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        half = self.device.type == "mps" or self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        proxy = os.path.join(ROOT, self.proxy)
        with GPU:
            self.model, config, self.limit = cli.load_checkpoint(
                os.path.join(ROOT, self.checkpoint), proxy, self.device, torch.bfloat16 if half else torch.float32)
        if config.num_classes != 2:
            raise ValueError("M-Range requires a binary checkpoint")
        self.tokenizer = cli.tokenizer_for(proxy)
        self.predict = cli.predict_one

    def metrics(self):
        path = os.path.join(ROOT, "app/mrange_metrics.json")      # written by evaluate_mrange.py
        if not os.path.exists(path):
            return None
        with open(path) as f:
            m = json.load(f)
        return {"ghostbuster": np.mean([m[d]["auroc"] for d in ("essay", "cw", "news")]), "mage": m["mage"]["auroc"]}

    def run(self, text):
        if not text.strip():
            yield {"type": "result", "p_ai": None}
            return
        with GPU:
            result = self.predict(self.model, self.tokenizer, text, self.limit, self.device)
        yield {"type": "result", "p_ai": result["machine_probability"], **result}


class MAGRET(Detector):
    id, name, planned = "magret", "MAGRET", True
    paper = "https://aclanthology.org/2025.coling-main.557/"


DETECTORS = [Depth(), SGGATD(), MRangeDetector(), MAGRET()]
