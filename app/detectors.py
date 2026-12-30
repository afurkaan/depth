"""The detectors the app can run. One detector is one pass over the text; it answers for all its versions at once.

To add one, write a class like SGGATD below, put it in DETECTORS and its versions in options.json. A detector has:
  id           its versions are called <id>:<version>
  files        needed files, relative to the repository
  load()       load weights, once
  run(text)    generator of dicts. The last one must be {"type": "result", "p_ai": float or None,
               "versions": {version: {"p": float or None, ...}}, ...}; earlier ones are optional progress for the page.
"""
import contextlib
import gc
import importlib
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [p for p in (ROOT, HERE) if p not in sys.path]
import gpu  # noqa: E402
from options import SCORES, probability  # noqa: E402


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
    id = None
    files = []
    nvidia = False        # True: runs on an NVIDIA card only
    memory = 0            # GiB it needs on the GPU; 0: runs on the CPU
    card = 0              # the card it prefers where there are two
    slow = 0              # minutes per text of a detector that runs only when it is asked for
    device = None
    needs = ()            # detectors that must be ready first
    borrows = None        # the detector whose loaded model this one runs; the two take turns
    whole_card = staticmethod(contextlib.nullcontext)      # the app replaces it: clears the card for a while

    def missing(self):
        return [f for f in self.files if not os.path.exists(os.path.join(ROOT, f))]

    def load(self):
        raise NotImplementedError

    def unload(self):
        """Give the GPU memory back. load() brings the detector back."""

    def run(self, text, **request):
        raise NotImplementedError

    def take_device(self):
        self.device = gpu.place(self.memory, self.card) if self.memory else gpu.CPU
        if self.device is None and not self.nvidia:
            self.device = gpu.CPU               # no room on the cards: slower, but it runs
        if self.device is None:
            raise MemoryError(f"needs {self.memory} GiB of free GPU memory")

    def rate(self, scores, tokens):
        """{version: {"score", "p"}} for raw scores that option_scores.json knows how to read."""
        return {name: {"score": None if s is None else float(s), "p": probability(f"{self.id}:{name}", s, tokens)} for name, s in scores.items()}


# ---------------------------------------------------------------- DEPTH
class LayerReader(Detector):
    """A language model read at every layer. The page draws the readouts as they arrive."""
    everything = False            # also entropy, variance and the other quantities of every layer

    def judge(self, line, reading, places):
        """Results of all versions for one reading."""
        raise NotImplementedError

    def run(self, text):
        # The model sees one line with single spaces, as in the experiments, so that layout cannot decide.
        # The words are the same ones in the same order; the page gets their places in the text as typed.
        places = [[m.start(), m.end()] for m in re.finditer(r"\S+", text)]
        line, averages = " ".join(text.split()), SCORES["averages"][self.reader.name]
        self.device.cool()
        for event in self.reader.stream(line, start_token=True, everything=self.everything):
            if event[0] == "words":
                _, words, scored, truncated, n_tokens = event
                yield {"type": "words", "spans": places[:len(words)], "scored": scored.tolist(), "truncated": truncated,
                       "tokens": n_tokens, "layers": self.reader.n_layers, "model": self.title, **averages}
            elif event[0] == "layer":
                _, layer, surprisal, guesses = event
                yield {"type": "layer", "layer": layer, "surprisal": rounded(surprisal, 2),
                       "guesses": [guesses.get(i) for i in range(len(surprisal))]}
            else:
                r = event[1]
                yield {"type": "result", "depth": rounded(r.depth, 3), "profile": rounded(r.profile, 3),
                       "mean_depth": float(r.depth[r.usable].mean()) if r.usable.any() else None,
                       "scored_tokens": r.n_scored_tokens, **self.judge(line, r, places)}


class Depth(LayerReader):
    id, title = "gpt2", "GPT-2-XL"
    memory, card = 4.5, 1
    files = ["depth/models/gpt2-xl/model.safetensors", "depth/models/lens-gpt2-xl/params.pt"]
    files += [f"depth/weights/{f}" for f in ("trees.npz", "gpt2-xl.json", "gpt2-xl-1000.json")]

    def load(self):
        from depth import networks, scorer, trees
        from depth.features import classify
        self.take_device()
        self.classify, self.classifiers = classify, trees.load()
        self.logistic = {}
        for name, path in (("lr6000", self.files[3]), ("lr1000", self.files[4])):
            with open(os.path.join(ROOT, path)) as f:
                self.logistic[name] = {k: np.array(v) for k, v in json.load(f)["classifier"].items()}
        self.networks = networks.load("gpt2-xl")
        self.reader = scorer.DepthReader(self.device.name)
        self.reader.lock = self.device.lock
        self.reader.read("The first pass compiles the kernels, so it is done here and not on the first request.")

    def unload(self):
        self.reader = None

    def judge(self, line, reading, places):
        from depth import networks, zeroshot
        versions = self.rate({**zeroshot.scores(reading), **networks.score_all(self.networks, reading.table)}, reading.n_scored_tokens)
        # XGBoost and logistic regression were trained on texts without the start token, the networks with it
        plain = self.reader.read(line)
        if zeroshot.raw_depth(plain) is not None and np.isfinite(plain.features).all():
            versions["xgb"] = {"p": self.classify(self.classifiers, plain)}
            for name, c in self.logistic.items():
                z = (plain.features - c["mean"]) / c["scale"] @ c["coef"] + c["intercept"]
                versions[name] = {"p": float(1 / (1 + np.exp(-z)))}
            if "g2_base_all" in versions:
                p = versions["xgb"]["p"]
                mean = (np.log(p / (1 - p)) + versions["g2_base_all"]["score"]) / 2
                versions.update(self.rate({"xgb_map": float(mean)}, reading.n_scored_tokens))
        return {"p_ai": versions.get("xgb", {}).get("p"), "versions": versions}


class LlamaDepth(LayerReader):
    id, title = "llama2", "Llama-2-7B"
    nvidia, memory, card, everything = True, 7.3, 0, True
    files = ["depth/models/llama2-chat/config.json", "depth/models/lens-llama2-chat/params.pt"]

    def load(self):
        from depth import networks, scorer
        self.take_device()
        nets = networks.load("llama2-chat")
        self.networks = {k: v for k, v in nets.items() if v.info["lens"] == "tuned"}
        self.logit_networks = {k: v for k, v in nets.items() if v.info["lens"] == "logit"}
        self.reader = scorer.LlamaReader(self.device.name)
        self.reader.lock = self.device.lock
        self.reader.read("The first pass compiles the kernels, so it is done here.", start_token=True)

    def unload(self):
        self.reader = None

    def judge(self, line, reading, places):
        from depth import networks, zeroshot
        logits = networks.score_all(self.networks, reading.table)
        whole = {k: float(v) for k, v in logits.items() if np.ndim(v) == 0}
        versions = self.rate({**zeroshot.scores(reading), **whole}, reading.n_scored_tokens)
        words = [m.span() for m in re.finditer(r"\S+", line)]
        for name, v in logits.items():
            if np.ndim(v) == 1:
                versions[name] = self.sentences(name, line, reading, v, words, places)
        return {"p_ai": versions.get("w4_mrd", {}).get("p"), "versions": versions}

    @staticmethod
    def sentences(name, line, reading, token_logits, words, places):
        """Sentences of the text as typed. Marked: more AI-like than 95 % of the sentences in human texts."""
        from depth import networks
        level, rows = SCORES["sentences"][name], []
        for s in networks.sentences(line, reading.token_spans, token_logits):
            mine = [i for i, (a, _) in enumerate(words) if s["start"] <= a < s["end"]]
            if mine and s["score"] is not None:
                rows.append({"start": places[mine[0]][0], "end": places[mine[-1]][1], "score": round(s["score"], 3), "marked": s["score"] >= level})
        size = sum(r["end"] - r["start"] for r in rows)
        return {"p": sum(r["end"] - r["start"] for r in rows if r["marked"]) / size if size else None, "sentences": rows}


class LogitLens(Detector):
    """The same model read without the tuned lens: a second pass, for the one network trained that way."""
    id, nvidia = "llama2-logit", True

    def __init__(self, llama):
        self.llama = self.borrows = llama
        self.files, self.needs = llama.files, (llama,)

    def load(self):
        pass

    def run(self, text):
        from depth import networks
        self.llama.device.cool()
        r = self.llama.reader.read(" ".join(text.split()), start_token=True, everything=True, lens="logit")
        versions = self.rate({k: float(v) for k, v in networks.score_all(self.llama.logit_networks, r.table).items()}, r.n_scored_tokens)
        yield {"type": "result", "p_ai": versions.get("r_l2g_all", {}).get("p"), "versions": versions}


# ---------------------------------------------------------------- the papers' methods
class SGGATD(Detector):
    id = "sgg-atd"
    files = ["baselines/sgg-atd/weights/sgg-atd-all.pt", "baselines/sgg-atd/models/cc.en.300.bin"]

    def load(self):
        self.model = import_from("baselines/sgg-atd/src", "predict").SGGATDPredictor()

    def run(self, text):
        r = self.model.predict(text)
        if not r["masked"]:
            r["p_ai"] = None                 # no nouns or verbs: nothing to judge
        yield {"type": "result", **r, "versions": {"all": {"p": r["p_ai"]}}}


class MRangeDetector(Detector):
    """All trained heads on one frozen language model: one pass of the model, then a few milliseconds per head.
    MRangeDetector() is the paper's Llama-3.2-1B. The other language models are loaded for one text and removed again."""
    id, memory, card = "m-range", 3.0, 0
    default = "ghostbuster/indomain_all"
    proxy = "baselines/mrange/data/models/Llama-3.2-1B"
    heads = [f"ghostbuster/{d}" for d in ("indomain_all", "indomain_essay", "indomain_wp", "indomain_reuter", "ood_essay", "ood_wp", "ood_reuter")]
    heads += ["m4/monolingual_none", "m4/multilingual_none", "outfox/chatgpt", "turingbench/aa"]
    heads += [f"short/{d}" for d in ("alpha30", "alpha40", "alpha60", "warmup90")]

    def __init__(self, name=None, proxy=None, heads=None, memory=None):
        if name:
            self.id, self.proxy, self.heads, self.default, self.memory, self.slow = name, proxy, heads, heads[0], memory, 1
        self.files = [f"baselines/mrange/outputs/{h}/best.pt" for h in self.heads]
        self.files += [os.path.join(self.proxy, f) for f in ("config.json", "tokenizer.json", "tokenizer_config.json")]

    def missing(self):
        weights = [f"{self.proxy}/{f}" for f in ("model.safetensors", "model.safetensors.index.json")]
        found = any(os.path.exists(os.path.join(ROOT, f)) for f in weights)
        return super().missing() + ([] if found else weights[:1])

    def load(self):
        if self.slow:
            self.device = gpu.DEVICES[0]
        else:
            self.load_model()

    def load_model(self):
        import torch
        cli = import_from("baselines/mrange", "mrange.cli")
        self.take_device()
        self.torch, name = torch, self.device.name
        half = name == "mps" or name.startswith("cuda") and torch.cuda.is_bf16_supported()
        self.tokenizer = cli.tokenizer_for(os.path.join(ROOT, self.proxy))
        with self.device.turn():
            config = cli.ModelConfig(proxy=os.path.join(ROOT, self.proxy))
            self.model = cli.make_proxy(config, torch.bfloat16 if half else torch.float32).to(name).eval()

            class Shared(torch.nn.Module):
                """Stands in for the language model in every head and hands out the states of the one pass."""
                config, states = self.model.config, None

                def forward(self, **_):
                    return self
            self.shared = Shared()
            self.models = {}
            for h in self.heads:
                saved = torch.load(os.path.join(ROOT, f"baselines/mrange/outputs/{h}/best.pt"), map_location="cpu", weights_only=True)
                head = cli.MRangeDetector(self.shared, cli.ModelConfig(**saved["config"]))
                head.load_state_dict(saved["head"])
                self.models[h] = head.to(name).eval(), saved["max_length"]
        with open(os.path.join(ROOT, "baselines/mrange/outputs/turingbench/aa/metrics.json")) as f:
            self.authors = list(json.load(f)["classes"])

    def unload(self):
        self.model = self.shared = None
        self.models = {}

    def run(self, text):
        if not text.strip():
            yield {"type": "result", "p_ai": None, "versions": {}}
        elif not self.slow:
            yield self.judge(text)
        else:
            with self.whole_card():
                try:
                    self.load_model()
                    result = self.judge(text)
                finally:
                    self.unload()
                    free_memory()
            yield result

    def judge(self, text):
        import hashlib
        torch, versions = self.torch, {}
        # evaluation draws the random mask from the text, as in the baseline's own code
        seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big") % (2**63 - 1)
        with self.device.turn(), torch.inference_mode():
            for limit in sorted({n for _, n in self.models.values()}):
                x = self.tokenizer([text], truncation=True, max_length=limit, return_tensors="pt").to(self.device.name)
                x = {k: x[k] for k in ("input_ids", "attention_mask")}
                self.shared.last_hidden_state = self.model(**x, use_cache=False).last_hidden_state
                for name, (head, own) in self.models.items():
                    if own == limit:
                        versions[name] = head(**x, seeds=[seed])["logits"].softmax(-1)[0].tolist()
        for name, p in versions.items():
            if len(p) == 2:
                versions[name] = {"p": p[1]}
            else:
                versions[name] = {"p": 1 - p[self.authors.index("human")], "authors": dict(zip(self.authors, rounded(p, 4)))}
        return {"type": "result", "p_ai": versions[self.default]["p"], "versions": versions}


MAGRET_DIR = "baselines/magret"


class MAGRET(Detector):
    """Four language models rewrite the text, then six similarities per rewrite and a fine-tuned BERT decide who wrote it."""
    nvidia, slow = True, 3

    def __init__(self, task):
        self.task, self.id = task, f"magret-{task}"
        self.files = [f"{MAGRET_DIR}/weights/{task}.pt", f"{MAGRET_DIR}/models/encoder-{task}/model.safetensors"]
        self.predictor = None

    def missing(self):
        out = super().missing()
        if not out and gpu.NVIDIA:
            magret = import_from(MAGRET_DIR, "magret.rewrite")
            out = magret.missing(["llama", "wizard", "qwen", "glm"])
        return out

    def load(self):
        self.device = gpu.DEVICES[0]
        self.rewrite = import_from(MAGRET_DIR, "magret.rewrite")
        self.predict = import_from(MAGRET_DIR, "magret.predict")
        self.kind = self.predict.bench_config()["tasks"][self.task]["kind"]

    def run(self, text, prompt=""):
        """`prompt`: the question (ELI5) or the object with key words (Yelp). A continuation (SQuAD) needs none."""
        text = text.strip()
        try:
            prompt = self.rewrite.rebuild_prompt(self.kind, text, prompt)
        except ValueError:
            yield {"type": "result", "p_ai": None, "versions": {}, "needs_prompt": True}
            return
        self.predictor = self.predictor or self.predict.Predictor(self.task)
        texts, names = {}, self.predictor.models
        yield {"type": "progress", "done": 0, "of": len(names), "prompt": prompt}
        with self.whole_card():
            self.device.cool()
            for name, answer in self.rewrite.rewrites(self.kind, prompt, names, self.device.ask("index")):
                texts[name] = answer
                yield {"type": "progress", "done": len(texts), "of": len(names), "prompt": prompt}
        if not all(t.strip() for t in texts.values()):
            raise RuntimeError("a model wrote nothing")
        r = self.predictor.predict(text, prompt, texts)
        versions = {name: {"p": 1 - p[r["classes"].index("human")], "authors": dict(zip(r["classes"], rounded(p, 4)))}
                    for name, p in r.pop("probabilities").items()}
        r["similarity"] = [rounded(row, 3) for row in r["similarity"]]
        yield {"type": "result", "p_ai": versions["magret"]["p"], "versions": versions, "prompt": prompt, "rewrites": texts, **r}


class SeqXGPT(Detector):
    """MAGRET's strongest baseline: the word surprisals of the four writer models, read by a small network."""
    id, nvidia, slow = "seqxgpt", True, 5
    tasks = ("squad", "eli5", "yelp")
    files = [f"{MAGRET_DIR}/weights/seqxgpt-{t}.pt" for t in tasks]

    def missing(self):
        out = super().missing()
        if not out and gpu.NVIDIA:
            out = import_from(MAGRET_DIR, "magret.predict_seqxgpt").missing(["llama", "wizard", "qwen", "glm"])
        return out

    def load(self):
        self.device = gpu.DEVICES[0]
        self.module = import_from(MAGRET_DIR, "magret.predict_seqxgpt")
        self.predictors = {t: self.module.Predictor(t) for t in self.tasks}

    def run(self, text):
        names, words = self.predictors["squad"].models, {}
        if len(text.split()) < 10:
            yield {"type": "result", "p_ai": None, "versions": {}}
            return
        yield {"type": "progress", "done": 0, "of": len(names)}
        with self.whole_card():
            self.device.cool()
            for name, surprisals in self.module.word_surprisals(text.strip(), names, self.device.name):
                words[name] = surprisals
                yield {"type": "progress", "done": len(words), "of": len(names)}
        versions = {}
        for task, predictor in self.predictors.items():
            r = predictor.predict(words)
            for key, name in (("seqxgpt", task), ("seqxgpt_binary", f"{task}-binary")):
                shares = dict(zip(r[key]["labels"], rounded(r[key]["shares"], 4)))
                versions[name] = {"p": 1 - shares["human"], **({"authors": shares} if key == "seqxgpt" else {})}
        yield {"type": "result", "p_ai": versions["squad"]["p"], "versions": versions}


# ---------------------------------------------------------------- other detectors we compared DEPTH with
class Pair(Detector):
    """Binoculars and two-model Fast-DetectGPT. The second model is the one DEPTH reads, so it is loaded once."""
    id, nvidia, memory, card = "pair", True, 4.8, 1
    files = ["depth/models/llama2/config.json", "depth/models/llama2-chat/config.json"]

    def __init__(self, llama):
        self.llama = self.borrows = llama
        self.needs = (llama,)

    def load(self):
        from depth import scorer
        self.take_device()
        self.scores = import_from("baselines/binoculars", "pair").scores
        self.observer = scorer.load_4bit(os.path.join(ROOT, "depth/models/llama2"), self.device.name)

    def unload(self):
        self.observer = None

    def run(self, text):
        one, two = self.llama.device, self.device
        with one.turn(), two.turn() if two is not one else contextlib.nullcontext():
            s, tokens = self.scores(self.observer, self.llama.reader.model, self.llama.reader.tok, " ".join(text.split()))
        versions = self.rate(s, tokens)
        yield {"type": "result", "p_ai": versions.get("binoculars", {}).get("p"), "versions": versions}


class Encoder(Detector):
    """DeBERTa-v3-base fine-tuned on one set of texts. 700 MB per version, so they load when used and two stay in memory."""
    loaded = {}

    def __init__(self, name):
        self.name, self.id = name, f"encoder-{name}"
        self.folder = f"baselines/encoder/models/{name}"
        self.files = [f"{self.folder}/{f}" for f in ("config.json", "model.safetensors", "tokenizer.json")]

    def load(self):
        self.device = gpu.CPU

    def run(self, text):
        line, words = " ".join(text.split()), len(text.split())
        if words < 10:
            yield {"type": "result", "p_ai": None, "versions": {}}
            return
        with self.device.turn():
            model = Encoder.loaded.pop(self.name, None)
            if model is None:
                while len(Encoder.loaded) > 1:
                    Encoder.loaded.pop(next(iter(Encoder.loaded)))
                model = import_from("baselines/encoder", "predict").Encoder(os.path.join(ROOT, self.folder))
            Encoder.loaded[self.name] = model              # last in the dict: used most recently
            versions = self.rate({"encoder": model.score(line)}, words)
        yield {"type": "result", "p_ai": versions["encoder"]["p"], "versions": versions}


class Combined(Detector):
    """Verdicts of several detectors: the mean of their z-scores, measured on human texts."""
    id = "combined"
    parts = {"mrd": ("encoder-mrd", "encoder"), "mage": ("encoder-mage", "encoder"), "binoculars": ("pair", "binoculars"),
             "map_mrd": ("llama2", "w4_mrd"), "map_mage": ("llama2", "full_all")}
    nvidia = True
    ask = None                   # set by the server: ask(detector id, text) -> result of that detector

    def __init__(self, detectors):
        self.needs = [d for d in detectors if d.id in {i for i, _ in self.parts.values()}]

    def missing(self):
        return sorted({f for d in self.needs for f in d.missing()})

    def load(self):
        self.device = gpu.CPU

    def run(self, text):
        cal, results = SCORES["combined"], {}
        for name, (detector, version) in self.parts.items():
            r = self.ask(detector, text)
            s = r["versions"].get(version, {}).get("score")
            if s is not None:
                results[name] = s
            if detector == "llama2":
                tokens = r["scored_tokens"]
        versions = {}
        for name, v in cal["verdicts"].items():
            if all(p in results for p in v["parts"]):
                z = [(results[p] - mean) / sd for p, (mean, sd) in v["parts"].items()]
                versions.update(self.rate({name: float(np.mean(z))}, tokens))
        if "eb2" in versions:           # the middle range of the verdict counts as AI only if DEPTH agrees
            c, v = cal["second"], dict(versions["eb2"])
            level = np.interp(np.log(max(tokens, 1)), np.log(c["lengths"]), c["levels"])
            if c["possibly"] < v["score"] <= c["likely"] and results.get("map_mrd", np.inf) <= level:
                v["p"] = min(v["p"], SCORES["options"]["combined:eb2"]["levels"][1] - 0.01)
            versions["eb2_second"] = v
        yield {"type": "result", "p_ai": versions.get("eb2", {}).get("p"), "versions": versions}


llama = LlamaDepth()
OOD = ("ood_essay", "ood_wp", "ood_reuter")
DETECTORS = [Depth(), SGGATD(), MRangeDetector(), llama, Pair(llama), LogitLens(llama)]
DETECTORS += [Encoder(n) for n in ("mrd", "mage", "mr", "md", "rd", "60k0", "60k1", "n10000", "n3000", "n1000", "n300")]
DETECTORS += [Combined(DETECTORS)]
DETECTORS += [MRangeDetector(i, f"baselines/mrange/data/models/{m}", [f"proxy/{m}/{d}" for d in OOD], gib)
              for i, m, gib in (("m-range-qwen", "Qwen2.5-1.5B", 3.5), ("m-range-3b", "Llama-3.2-3B", 7.0))]
DETECTORS += [MAGRET(t) for t in ("squad", "eli5", "yelp")] + [SeqXGPT()]


def free_memory():
    import torch
    gc.collect()
    if gpu.NVIDIA:
        torch.cuda.empty_cache()
    elif gpu.DEVICES[0].name == "mps":
        torch.mps.empty_cache()
