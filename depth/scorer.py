"""DEPTH: read a frozen language model at every layer and follow each word's surprisal.

One forward pass gives everything:
  readouts    p_l = softmax(W_U norm(h_l + A_l h_l + b_l)) for l < L   (tuned lens; logit lens: A = b = 0)
              p_L = the model's own output
  surprisal   s_l(x_{t+1}) = -log p_l(x_{t+1}), summed over the tokens of a word
  depth       D(w) = sum_i v_i |s_i - s_{i-1}| / sum_i |s_i - s_{i-1}|,  v_i = (i - 1/2) / L
  raw depth   -mean D(w) over the words of the text; higher = words are resolved earlier = more like AI text.
              This is the zero-shot score: no training data, no reference texts.
  profile     mean token surprisal at each of the readouts (features of the classifiers)
  table       the numbers per token and layer (input of the networks in networks.py)

Two models can be read: GPT-2-XL (48 layers, any GPU or Apple chip) and Llama-2-7B-chat (32 layers, 4-bit;
on computers without an NVIDIA card through nf4.py).

`DepthReader.stream` yields the readouts one by one while the model is still running, which is
what the app draws. `DepthReader.read` returns the finished result for batch work.
"""
import copy
import glob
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
LLAMA_DIR = os.path.join(HERE, "models", "llama2-chat")
LLAMA_LENS_PATH = os.path.join(HERE, "models", "lens-llama2-chat", "params.pt")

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

    def __init__(self, words, word_tokens, curves, scored, token_surprisal, logrank, entropy, n_tokens, truncated,
                 table=None, token_spans=None, word_rank=None):
        self.words = words                      # [(word, start, end)] that the model saw in full
        self.word_tokens = word_tokens          # token positions of each word
        self.curves = curves                    # (words, L + 1) word surprisal
        self.scored = scored                    # word counts towards the scores
        self.profile = token_surprisal.mean(1) if token_surprisal.size else np.full(curves.shape[1], np.nan)
        self.final = np.array([-self.profile[-1], logrank, entropy])
        self.depth = depth_of(curves) if len(curves) else np.zeros(0)
        self.n_tokens = n_tokens
        self.n_scored_tokens = token_surprisal.shape[1]
        self.truncated = truncated
        self.table = table                      # {name: (scored tokens, L + 1)}: surp, rank; ent, var, ... if asked for
        self.token_spans = token_spans          # (scored tokens, 2) characters
        self.word_rank = word_rank              # (words, L + 1) rank of the word's worst token

    @property
    def usable(self):
        """Mask of the words that enter the depth score."""
        return self.scored & ~np.isnan(self.depth) if len(self.words) else np.zeros(0, bool)

    @property
    def features(self):
        """Classifier input: 3 final-layer statistics followed by the layer profile."""
        return np.concatenate([self.final, self.profile])


def raw_depth(reading):
    """Zero-shot DEPTH: minus the mean depth of the text's words, or None for a text with too few words."""
    m = reading.usable
    return float(-reading.depth[m].mean()) if m.sum() >= MIN_WORDS else None


class DepthReader:
    """Reads GPT-2-XL. `start_token` puts <|endoftext|> in front of the text, so that its first word has a context
    too: the networks were trained that way, the XGBoost and logistic classifiers without it."""
    name = "gpt2-xl"
    start_counts = False        # the start token comes on top of MAX_TOKENS, as in the training of the networks

    def __init__(self, device=None):
        self.device = device or pick_device()
        # half precision keeps the model at about 3 GB; the readouts are still computed in fp32
        self.dtype = torch.float32 if self.device == "cpu" else torch.float16
        self.tok = AutoTokenizer.from_pretrained(MODEL_DIR)
        self.model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=self.dtype).to(self.device).eval()
        self._take_apart()
        self._load_lens(LENS_PATH)

    def _take_apart(self):
        base = self.model.base_model
        self.base = base
        self.blocks = getattr(base, "h", None) or base.layers
        self.norm = getattr(base, "ln_f", None) or base.norm
        self.head = self.model.get_output_embeddings()
        if self.dtype == torch.float16:         # logits in steps of 1/32 would give many tokens the same rank
            self.norm, self.head = copy.deepcopy(self.norm).float(), copy.deepcopy(self.head).float()
        self.n_layers = self.model.config.num_hidden_layers
        self.start_id = self.tok.bos_token_id
        self.lock = threading.Lock()            # one text at a time on the device

    def _load_lens(self, path, dtype=None):
        dtype, lens = dtype or self.dtype, torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        self.lens = []
        for i in range(self.n_layers):
            w, b = (next(v for k, v in lens.items() if re.search(rf"(^|\.){i}\.{part}$", k)) for part in ("weight", "bias"))
            self.lens.append((w.to(self.device, dtype), b.to(self.device, dtype)))

    # ------------------------------------------------------------------ text -> tokens -> words
    def _prepare(self, text, start_token):
        enc = self.tok(text, return_offsets_mapping=True, truncation=False, verbose=False, add_special_tokens=False)
        ids, offsets = enc["input_ids"], enc["offset_mapping"]
        limit = MAX_TOKENS - (start_token and self.start_counts)
        truncated = len(ids) > limit
        ids, offsets = ids[:limit], offsets[:limit]
        if start_token:
            ids, offsets = [self.start_id, *ids], [(0, 0), *offsets]
        seen_to = offsets[-1][1] if offsets else 0
        words = [w for w in words_of(text) if w[2] <= seen_to]
        groups, t = [], 0
        for _, start, end in words:
            # tokens carry their leading space, so compare the end of the token with the word
            while t < len(ids) and offsets[t][1] <= start:
                t += 1
            first = t
            while t < len(ids) and offsets[t][1] <= end and offsets[t][1] > start:
                t += 1
            groups.append(list(range(first, t)))
        return ids, offsets, words, groups, truncated

    # ------------------------------------------------------------------ one readout
    def _readout(self, h, layer, ids, guess_at, everything, lens):
        """h: (n, d) states before the final norm (after it for the last layer). Returns the numbers per
        predicted token and the model's top prediction at `guess_at`."""
        h = h.to(self.dtype)
        if layer < self.n_layers:
            if lens == "tuned":
                w, b = self.lens[layer]
                h = h + h @ w.T.to(h.dtype) + b.to(h.dtype)
            h = self.norm(h.float())
        logits = self.head(h[:-1].float())
        targets = ids[1:, None]
        own = logits.gather(1, targets)
        lse = logits.logsumexp(-1, keepdim=True)
        out = {"surp": (lse - own).squeeze(1), "rank": 1 + (logits > own).sum(1)}
        guess = logits[guess_at].argmax(-1).tolist() if guess_at is not None else None
        if everything or layer == self.n_layers:
            logp = logits.sub_(lse)
            plogp = logp.exp().mul_(logp)
            mean = plogp.sum(1)
            out["ent"] = -mean
            out["var"] = (plogp.mul_(logp).sum(1) - mean * mean).clamp_(min=0)
            if everything:                      # LensCT's other two channels: the input token and the token two ahead
                out["surp_in"] = -logp.gather(1, ids[:-1, None]).squeeze(1)
                ahead = -logp[:-1].gather(1, ids[2:, None]).squeeze(1)
                out["surp_n2"] = torch.cat([ahead, ahead.new_full((1,), float("nan"))])
        return {k: v.cpu().numpy() for k, v in out.items()}, guess

    # ------------------------------------------------------------------ streaming pass
    def stream(self, text, guesses=True, start_token=False, everything=False, lens="tuned"):
        """Yields ("words", ...), then ("layer", l, word_surprisal, guesses) for l = 0..L as soon as
        each layer has run, then ("done", Reading). With `everything` the reading's table also has the
        entropy, variance and LensCT quantities of every layer."""
        ids, offsets, words, groups, truncated = self._prepare(text, start_token)
        words_ok = [i for i, g in enumerate(groups) if g and g[0] >= 1]   # a first token without start token is never predicted
        scored = np.array([bool(g) and g[0] >= 1 + SKIP for g in groups], dtype=bool)
        yield "words", words, scored, truncated, len(ids)
        if len(ids) < 2:
            yield "done", Reading(words, groups, np.zeros((0, self.n_layers + 1)), scored,
                                  np.zeros((self.n_layers + 1, 0)), np.nan, np.nan, len(ids), truncated)
            return

        ids_t = torch.tensor(ids, device=self.device)
        # the guess for a word is the model's top prediction where the word's first token should come
        guess_at = torch.tensor([groups[i][0] - 1 for i in words_ok], device=self.device) if guesses and words_ok else None
        names = ("surp", "rank", "ent", "var", "surp_in", "surp_n2") if everything else ("surp", "rank")
        table = {k: np.zeros((len(ids) - 1, self.n_layers + 1), np.float32) for k in names}
        curves = np.full((len(words), self.n_layers + 1), np.nan, np.float32)
        word_rank = np.full((len(words), self.n_layers + 1), np.nan, np.float32)
        queue, last = Queue(), {}

        def run():
            # The worker holds the lock, not this generator: when a reader leaves half-way (page closed, new
            # text), the generator is never resumed, but the worker still finishes and frees the model.
            hooks = []
            with self.lock:
                try:
                    def on_input(layer):
                        def hook(_module, args, kwargs):
                            h = args[0] if args else kwargs["hidden_states"]
                            queue.put((layer, *self._readout(h[0], layer, ids_t, guess_at, everything, lens)))
                        return hook

                    for i, block in enumerate(self.blocks):
                        hooks.append(block.register_forward_pre_hook(on_input(i), with_kwargs=True))
                    with torch.inference_mode():
                        out = self.base(ids_t[None], use_cache=False)
                        queue.put((self.n_layers, *self._readout(out.last_hidden_state[0], self.n_layers, ids_t, guess_at, everything, lens)))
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
            layer, numbers, guess = item
            for k in names:
                table[k][:, layer] = numbers[k]
            s, r = numbers["surp"], numbers["rank"]
            for i in words_ok:
                at = [t - 1 for t in groups[i]]
                curves[i, layer], word_rank[i, layer] = s[at].sum(), r[at].max()
            if layer == self.n_layers:
                last = numbers
            yield "layer", layer, curves[:, layer], dict(zip(words_ok, (self.tok.decode([g]) for g in guess))) if guess else {}

        spans = np.array(offsets[1:]).reshape(-1, 2)
        kept = np.flatnonzero(spans[:, 1] > spans[:, 0])           # tokens that stand for characters of the text
        kept = kept[kept >= SKIP]
        table = {k: v[kept] for k, v in table.items()}
        table.setdefault("ent_final", last["ent"][kept])
        table.setdefault("var_final", last["var"][kept])
        enough = len(kept) > 0
        yield "done", Reading(words, groups, curves, scored, table["surp"].T,
                              float(np.log(last["rank"][kept]).mean()) if enough else np.nan,
                              float(last["ent"][kept].mean()) if enough else np.nan,
                              len(ids), truncated, table, spans[kept], word_rank)

    def read(self, text, **options):
        for event in self.stream(text, guesses=False, **options):
            pass
        return event[1]


class LlamaReader(DepthReader):
    """Reads Llama-2-7B-chat with 4-bit weights and fp32 arithmetic. On an NVIDIA GPU it needs about 7 GB and
    bitsandbytes, elsewhere about 6 GB and the packed weights of nf4.py. Always used with the start token."""
    name = "llama2-chat"
    start_counts = True

    def __init__(self, device=None, model=None, tokenizer=None):
        self.device, self.dtype = device or pick_device(), torch.float32
        nvidia = torch.device(self.device).type == "cuda"
        if model is None and not nvidia:
            from depth import nf4
            model = nf4.load(self.device)
        self.tok = tokenizer or AutoTokenizer.from_pretrained(LLAMA_DIR)
        self.model = model or load_4bit(LLAMA_DIR, self.device)
        self._take_apart()
        self._load_lens(LLAMA_LENS_PATH, None if nvidia else torch.float16)      # half the memory, converted when used


def load_4bit(folder, device):
    """A frozen causal LM with 4-bit nf4 weights; everything that is not quantised computes in fp32."""
    from transformers import BitsAndBytesConfig
    for path in sorted(glob.glob(os.path.join(folder, "*.safetensors"))):      # once from start to end, into the file cache:
        with open(path, "rb", buffering=0) as f:                               # the loader's small reads take minutes on a cold disk
            while f.read(1 << 24):
                pass
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float32)
    model = AutoModelForCausalLM.from_pretrained(folder, quantization_config=quant, dtype=torch.float16,
                                                 device_map={"": torch.device(device)}, low_cpu_mem_usage=True).eval()
    table = model.get_input_embeddings()        # stays fp16 to save memory, its output is handed on as fp32
    table.register_forward_hook(lambda module, args, output: output.float())
    for p in model.parameters():
        if p.dtype == torch.float16 and p is not table.weight:
            p.data = p.data.float()
    return model
