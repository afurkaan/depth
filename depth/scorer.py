"""DEPTH: read a frozen GPT-2-XL at every layer and follow each word's surprisal.

One forward pass gives everything:
  readouts    p_l = softmax(W_U norm(h_l + A_l h_l + b_l)) for l < L   (tuned lens)
              p_L = the model's own output
  surprisal   s_l(x_{t+1}) = -log p_l(x_{t+1}), summed over the tokens of a word
  depth       D(w) = sum_i v_i |s_i - s_{i-1}| / sum_i |s_i - s_{i-1}|,  v_i = (i - 1/2) / L
  residual    R(w) = D(w) - f(s_L(w)),  f = mean depth of human words in the same surprisal bin
  score       -mean R(w); higher = settled earlier than in human text
  profile     mean token surprisal at each of the 49 readouts (features of the classifier)

`DepthReader.stream` yields the readouts one by one while the model is still running, which is
what the app draws. `DepthReader.read` returns the finished result for batch work.
"""
import os
import re
import threading
from queue import Queue

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "models", "gpt2-xl")
LENS_PATH = os.path.join(HERE, "models", "lens-gpt2-xl", "params.pt")

MAX_TOKENS = 512      # inputs are cut here, as in the experiments
SKIP = 5              # the first predicted tokens have almost no context and are not scored
MIN_WORDS = 10        # fewer scored words than this: no depth score
MIN_CHANGE = 1e-3     # words whose surprisal hardly moves have no defined depth (nats)


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def words_of(text):
    """Whitespace-delimited words with their character spans; punctuation stays attached."""
    return [(m.group(), m.start(), m.end()) for m in re.finditer(r"\S+", text)]


def depth_of(curves):
    """curves: (words, L+1) surprisals -> depth in (0, 1), NaN where the surprisal hardly changes."""
    step = np.abs(np.diff(curves, axis=1))
    n_layers = step.shape[1]
    v = (np.arange(1, n_layers + 1) - 0.5) / n_layers
    total = step.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(total >= MIN_CHANGE, (step * v).sum(1) / total, np.nan)


class Reading:
    """Everything measured on one text."""

    def __init__(self, words, word_tokens, curves, scored, token_surprisal, logrank, entropy, n_tokens, truncated):
        self.words = words                      # [(word, start, end)] that the model saw in full
        self.word_tokens = word_tokens          # token positions of each word
        self.curves = curves                    # (words, 49) word surprisal
        self.scored = scored                    # word counts towards the scores
        self.profile = token_surprisal.mean(1) if token_surprisal.size else np.full(curves.shape[1], np.nan)
        self.final = np.array([-self.profile[-1], logrank, entropy])
        self.depth = depth_of(curves) if len(curves) else np.zeros(0)
        self.n_tokens = n_tokens
        self.n_scored_tokens = token_surprisal.shape[1]
        self.truncated = truncated

    @property
    def usable(self):
        """Mask of the words that enter the depth score."""
        return self.scored & ~np.isnan(self.depth) if len(self.words) else np.zeros(0, bool)

    @property
    def features(self):
        """Classifier input: 3 final-layer statistics followed by the 49-value layer profile."""
        return np.concatenate([self.final, self.profile])


class DepthReader:
    def __init__(self, device=None):
        self.device = device or pick_device()
        # half precision keeps the model at about 3 GB; log-probabilities are still computed in fp32
        self.dtype = torch.float32 if self.device == "cpu" else torch.float16
        self.tok = AutoTokenizer.from_pretrained(MODEL_DIR)
        self.model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=self.dtype).to(self.device).eval()
        self.n_layers = self.model.config.n_layer
        lens = torch.load(LENS_PATH, map_location="cpu", weights_only=True)
        self.lens = []
        for i in range(self.n_layers):
            w, b = (next(v for k, v in lens.items() if re.search(rf"(^|\.){i}\.{part}$", k)) for part in ("weight", "bias"))
            self.lens.append((w.to(self.device, self.dtype), b.to(self.device, self.dtype)))
        del lens
        self.lock = threading.Lock()            # one text at a time on the device

    # ------------------------------------------------------------------ text -> tokens -> words
    def _prepare(self, text):
        enc = self.tok(text, return_offsets_mapping=True, truncation=False, verbose=False)
        ids, offsets = enc["input_ids"], enc["offset_mapping"]
        truncated = len(ids) > MAX_TOKENS
        ids, offsets = ids[:MAX_TOKENS], offsets[:MAX_TOKENS]
        seen_to = offsets[-1][1] if offsets else 0
        words = [w for w in words_of(text) if w[2] <= seen_to]
        groups, t = [], 0
        for _, start, end in words:
            # GPT-2 tokens carry their leading space, so compare the end of the token with the word
            while t < len(ids) and offsets[t][1] <= start:
                t += 1
            first = t
            while t < len(ids) and offsets[t][1] <= end and offsets[t][1] > start:
                t += 1
            groups.append(list(range(first, t)))
        return ids, words, groups, truncated

    # ------------------------------------------------------------------ one readout
    def _readout(self, h, layer, targets, guess_at):
        """h: (n, d) states before the final norm (after it for the last layer)."""
        if layer < self.n_layers:
            w, b = self.lens[layer]
            h = self.model.transformer.ln_f(h + h @ w.T + b)
        logits = self.model.lm_head(h[:-1]).float()
        logp = logits.log_softmax(-1)
        surprisal = -logp.gather(1, targets[:, None]).squeeze(1)
        extra = {}
        if guess_at is not None:
            extra["guess"] = logits[guess_at].argmax(-1).tolist()
        if layer == self.n_layers:
            own = logits.gather(1, targets[:, None])
            extra["logrank"] = torch.log((logits > own).sum(1) + 1.0).cpu().numpy()
            extra["entropy"] = -(logp.exp() * logp).sum(-1).cpu().numpy()
        return surprisal.cpu().numpy(), extra

    # ------------------------------------------------------------------ streaming pass
    def stream(self, text, guesses=True):
        """Yields ("words", ...), then ("layer", l, word_surprisal, guesses) for l = 0..48 as soon as
        each layer has run, then ("done", Reading)."""
        ids, words, groups, truncated = self._prepare(text)
        words_ok = [i for i, g in enumerate(groups) if g and g[0] >= 1]   # the first token is never predicted
        scored = np.array([bool(g) and g[0] >= 1 + SKIP for g in groups], dtype=bool)
        yield "words", words, scored, truncated, len(ids)
        if len(ids) < 2:
            yield "done", Reading(words, groups, np.zeros((0, self.n_layers + 1)), scored,
                                  np.zeros((self.n_layers + 1, 0)), np.nan, np.nan, len(ids), truncated)
            return

        targets = torch.tensor(ids[1:], device=self.device)
        # the guess for a word is the model's top prediction where the word's first token should come
        guess_at = torch.tensor([groups[i][0] - 1 for i in words_ok], device=self.device) if guesses and words_ok else None
        token_s = np.zeros((self.n_layers + 1, len(ids) - 1), np.float32)
        curves = np.full((len(words), self.n_layers + 1), np.nan, np.float32)
        queue, stats = Queue(), {}

        def run():
            # The worker holds the lock, not this generator: when a reader leaves half-way (page closed, new
            # text), the generator is never resumed, but the worker still finishes and frees the model.
            hooks = []
            with self.lock:
                try:
                    def on_input(layer):
                        def hook(_module, args, kwargs):
                            h = args[0] if args else kwargs["hidden_states"]
                            queue.put((layer, *self._readout(h[0], layer, targets, guess_at)))
                        return hook

                    for i, block in enumerate(self.model.transformer.h):
                        hooks.append(block.register_forward_pre_hook(on_input(i), with_kwargs=True))
                    with torch.inference_mode():
                        out = self.model.transformer(torch.tensor([ids], device=self.device), use_cache=False)
                        queue.put((self.n_layers, *self._readout(out.last_hidden_state[0], self.n_layers, targets, guess_at)))
                    queue.put(None)
                except Exception as e:                   # hand the error to the consumer
                    queue.put(e)
                finally:
                    for h in hooks:
                        h.remove()

        threading.Thread(target=run, daemon=True).start()
        while (item := queue.get()) is not None:
            if isinstance(item, Exception):
                raise item
            layer, s, extra = item
            token_s[layer] = s
            for i in words_ok:
                curves[i, layer] = s[[t - 1 for t in groups[i]]].sum()
            if layer == self.n_layers:
                stats = extra
            words_guess = {}
            if "guess" in extra:
                words_guess = dict(zip(words_ok, (self.tok.decode([g]) for g in extra["guess"])))
            yield "layer", layer, curves[:, layer], words_guess

        keep = slice(SKIP, None)
        s = token_s[:, keep]
        enough = s.shape[1] > 0
        yield "done", Reading(words, groups, curves, scored, s,
                              float(stats["logrank"][keep].mean()) if enough else np.nan,
                              float(stats["entropy"][keep].mean()) if enough else np.nan,
                              len(ids), truncated)

    def read(self, text):
        for event in self.stream(text, guesses=False):
            pass
        return event[1]


class HumanReference:
    """f(s): mean depth of human words by final surprisal, in quantile bins."""

    def __init__(self, edges, values):
        self.edges, self.values = np.asarray(edges, float), np.asarray(values, float)

    @classmethod
    def fit(cls, final_surprisal, depth, bins=20):
        edges = np.quantile(final_surprisal, np.linspace(0, 1, bins + 1)[1:-1])
        which = np.digitize(final_surprisal, edges)
        return cls(edges, [depth[which == b].mean() for b in range(bins)])

    def __call__(self, final_surprisal):
        return self.values[np.digitize(final_surprisal, self.edges)]


def residual_score(reading, reference):
    """Returns (per-word residual with NaN for unused words, document score or None)."""
    r = np.full(len(reading.words), np.nan)
    m = reading.usable
    if m.any():
        r[m] = reading.depth[m] - reference(reading.curves[m, -1])
    return r, (float(-r[m].mean()) if m.sum() >= MIN_WORDS else None)
