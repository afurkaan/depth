"""The detectors the app can run. To add one, write a class like SGGATD below and put it in DETECTORS.

A detector has:
  id, name     shown in the list; texts for the page live in web/i18n.js under methods.<id>
  paper        link or None
  missing()    list of files that must exist, empty when it can run
  load()       load weights once, at start-up
  run(text)    generator of dicts. The last one must be {"type": "result", "p_ai": float or None, ...};
               earlier ones are optional progress for the page.
"""
import hashlib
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


def mage_auroc(version):
    """AUROC on the 500 human and 500 AI texts of MAGE's test split that all methods were scored on."""
    from sklearn.metrics import roc_auc_score
    with np.load(os.path.join(ROOT, "depth/results/version_scores.npz")) as z:
        y, score = z["mage/y"], z[f"mage/{version}"]
    ok = np.isfinite(score)
    return float(roc_auc_score(y[ok], score[ok]))


class Detector:
    id = name = paper = None
    files = []            # needed files, relative to the repository

    def missing(self):
        return [f for f in self.files if not os.path.exists(os.path.join(ROOT, f))]

    def load(self):
        raise NotImplementedError

    def metrics(self):
        """Results on texts not seen in training, one value per data set: AUROC, for MAGRET macro-F1."""
        return None

    def run(self, text):
        raise NotImplementedError


class Depth(Detector):
    """The best version of DEPTH we trained: Llama-2-7B-chat read at every layer, then a small network on the
    token-by-layer map (depth/networks.py). app/depth.json turns its score into a probability."""
    id, name = "depth", "DEPTH"
    llama = "depth/models/llama2-chat"
    files = [f"{llama}/config.json", f"{llama}/tokenizer.json", "depth/models/lens-llama2-chat/params.pt"]

    def missing(self):
        import torch
        weights = [f"{self.llama}/model-0000{i}-of-00002.safetensors" for i in (1, 2)] if torch.cuda.is_available() \
            else [f"{self.llama}-nf4/model.safetensors"]
        return super().missing() + [f for f in weights if not os.path.exists(os.path.join(ROOT, f))]

    def load(self):
        sys.path.insert(0, ROOT)
        from depth import networks
        from depth.scorer import LlamaReader
        with open(os.path.join(ROOT, "app/depth.json")) as f:
            self.w = json.load(f)
        self.networks = networks.load("llama2-chat", names={self.w["network"]})
        self.score_all = networks.score_all
        self.auroc = mage_auroc(f"llama2:{self.w['network']}")
        self.reader = LlamaReader()
        self.reader.lock = GPU
        self.reader.read("The first pass compiles the kernels, so it is done here and not on the first request.", start_token=True, everything=True)

    def metrics(self):
        return {"mage": self.auroc}

    def probability(self, score, tokens):
        """Logistic regression on the score, the log of the text length and their product."""
        constant, slope, length, both = self.w["fit"]
        n = np.log(tokens)
        return float(1 / (1 + np.exp(-(constant + slope * score + length * n + both * score * n))))

    def run(self, text):
        # The model sees one line with single spaces, as in the experiments, so that layout cannot decide.
        # The words are the same ones in the same order; the page gets their places in the text as typed.
        places = [[m.start(), m.end()] for m in re.finditer(r"\S+", text)]
        for event in self.reader.stream(" ".join(text.split()), start_token=True, everything=True):
            if event[0] == "words":
                _, words, scored, truncated, n_tokens = event
                yield {"type": "words", "spans": places[:len(words)], "scored": scored.tolist(), "truncated": truncated,
                       "tokens": n_tokens, "layers": self.reader.n_layers, "profiles": self.w["profiles"], "depths": self.w["depths"]}
            elif event[0] == "layer":
                _, layer, surprisal, guesses = event
                yield {"type": "layer", "layer": layer, "surprisal": rounded(surprisal, 2),
                       "guesses": [guesses.get(i) for i in range(len(surprisal))]}
            else:
                r = event[1]
                score = self.score_all(self.networks, r.table or {"surp": []}).get(self.w["network"])      # None: too short
                yield {"type": "result", "p_ai": None if score is None else self.probability(float(score), r.n_scored_tokens),
                       "depth": rounded(r.depth, 3), "mean_depth": float(r.depth[r.usable].mean()) if r.usable.any() else None,
                       "profile": rounded(r.profile, 3)}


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
        self.mage = mage_auroc("m-range:ghostbuster/indomain_all")

    def metrics(self):
        path = os.path.join(ROOT, "app/mrange_metrics.json")      # written by evaluate_mrange.py
        if not os.path.exists(path):
            return None
        with open(path) as f:
            m = json.load(f)
        return {"ghostbuster": np.mean([m[d]["auroc"] for d in ("essay", "cw", "news")]), "mage": self.mage}

    def run(self, text):
        if not text.strip():
            yield {"type": "result", "p_ai": None}
            return
        with GPU:
            result = self.predict(self.model, self.tokenizer, text, self.limit, self.device)
        yield {"type": "result", "p_ai": result["machine_probability"], **result}


class MAGRET(Detector):
    """Four 7B models rewrite the text before the verdict: minutes per text on an NVIDIA card. The app therefore
    shows the results computed earlier for the example texts (SQuAD weights)."""
    id, name = "magret", "MAGRET"
    paper = "https://aclanthology.org/2025.coling-main.557/"
    files = ["app/magret_examples.json"]

    def load(self):
        with open(os.path.join(ROOT, self.files[0])) as f:
            self.results = json.load(f)
        with open(os.path.join(ROOT, "baselines/magret/results/predictions_squad.json")) as f:
            self.f1 = json.load(f)["metrics"]["magret"]["macro_f1"]

    def metrics(self):
        return {"squad": self.f1}

    def run(self, text):
        known = self.results.get(hashlib.sha256(text.encode()).hexdigest())
        yield {"type": "result", **(known or {"p_ai": None}), "examples_only": True}


DETECTORS = [Depth(), SGGATD(), MRangeDetector(), MAGRET()]
