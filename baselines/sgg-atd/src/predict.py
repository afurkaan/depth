"""Run the trained SGG-ATD detector on one text.

    from predict import SGGATDPredictor
    SGGATDPredictor().predict("Some text ...")

Same steps as preprocess.py + train.py. The only difference is how FastText is read: training looks
words up in a prepared table, here any word can appear, so the vectors are read straight from
cc.en.300.bin on disk (memory-mapped, a few MB of RAM instead of 7 GB, identical values).
"""
import hashlib
import os
import random
import struct

import numpy as np
import torch
import torch.nn.functional as F

from preprocess import ROOT, Predictor, build_masked, ensure_nltk, extract
from train import SGGATD

WEIGHTS = os.path.join(ROOT, "weights", "sgg-atd-all.pt")
FASTTEXT = os.path.join(ROOT, "models", "cc.en.300.bin")


def _key(word):
    return int.from_bytes(hashlib.blake2b(word, digest_size=8).digest(), "little")


class FastTextFile:
    """Reads vectors from a fastText .bin file without loading it."""

    def __init__(self, path):
        self.path = path
        index = path + ".index.npz"
        if not os.path.exists(index):
            self._build_index(index)
        d = np.load(index)
        self.keys, self.rows = d["keys"], d["rows"]
        self.minn, self.maxn, self.bucket, self.nwords, offset, m, n = (int(x) for x in d["meta"])
        self.matrix = np.memmap(path, np.float32, "r", offset, (m, n))

    def _build_index(self, out):
        with open(self.path, "rb") as f:
            magic, _version = struct.unpack("<ii", f.read(8))
            assert magic == 793712314, "not a fastText .bin file"
            dim, _ws, _ep, _mc, _neg, _wn, _loss, _model, bucket, minn, maxn, _lr = struct.unpack("<12i", f.read(48))
            f.read(8)                                                     # sampling threshold
            size, nwords, _nlabels, _ntokens, prune = struct.unpack("<iiiqq", f.read(28))
            keys = np.empty(nwords, np.uint64)
            pos, buf = 0, f.read(1 << 26)
            base = f.tell() - len(buf)
            for i in range(size):
                end = buf.find(b"\0", pos)
                if end < 0 or end + 10 > len(buf):
                    f.seek(base + pos)
                    base, buf, pos = base + pos, f.read(1 << 26), 0
                    end = buf.index(b"\0")
                if i < nwords:
                    keys[i] = _key(buf[pos:end])
                pos = end + 10                                            # \0, count (int64), type (int8)
            f.seek(base + pos + max(prune, 0) * 8)
            assert f.read(1) == b"\0", "quantized fastText files are not supported"
            m, n = struct.unpack("<qq", f.read(16))
            assert n == dim and m == nwords + bucket
            offset = f.tell()
        order = np.argsort(keys)
        np.savez(out, keys=keys[order], rows=order.astype(np.int32),
                 meta=np.array([minn, maxn, bucket, nwords, offset, m, n], np.int64))

    def __getitem__(self, word):
        k = np.uint64(_key(word.encode()))
        i = np.searchsorted(self.keys, k)
        rows = [int(self.rows[i])] if i < len(self.keys) and self.keys[i] == k else []
        chars = f"<{word}>"
        for n in range(self.minn, self.maxn + 1):
            for s in range(len(chars) - n + 1):
                h = 2166136261
                for b in chars[s:s + n].encode():
                    h = ((h ^ (b if b < 128 else b | 0xFFFFFF00)) * 16777619) & 0xFFFFFFFF
                rows.append(self.nwords + h % self.bucket)
        return self.matrix[rows].mean(0) if rows else np.zeros(self.matrix.shape[1], np.float32)


class SGGATDPredictor:
    def __init__(self, weights=WEIGHTS, device="cpu", seed=42):
        ensure_nltk()
        ck = torch.load(weights, map_location="cpu", weights_only=True)
        self.info = {k: ck[k] for k in ("domains", "metrics", "mask_ratio")}
        self.seed, self.mask_ratio = seed, ck["mask_ratio"]
        self.mlm = Predictor(ck["lm"], device)
        self.vectors = FastTextFile(FASTTEXT)
        self.args = (ck["hidden"], 0.0, ck["model"], ck["edges"], ck["layers"])
        self.model = SGGATD(np.zeros((1, 300), np.float32), *self.args).eval()
        self.model.load_state_dict(ck["state"], strict=False)            # "emb" is filled per text

    @torch.no_grad()
    def predict(self, text):
        spans, kw = extract(text)
        k = int(self.mask_ratio * len(kw)) or (1 if kw else 0)
        chosen = sorted(random.Random(self.seed * 1_000_003).sample(kw, k)) if k else []
        guesses = self.mlm.predict([build_masked(text, spans, chosen, self.mlm.tok.mask_token)], [k])[0] if k else []
        nodes = [spans[j][2].lower() for j in kw] + [g for g in guesses if g is not None]
        x = np.stack([self.vectors[w] for w in nodes]) if nodes else np.zeros((1, 300), np.float32)
        self.model.emb = torch.nn.Embedding.from_pretrained(torch.from_numpy(x.astype(np.float32)))
        p = F.softmax(self.model(torch.arange(len(x))[None], torch.ones(1, len(x))), -1)[0, 1].item()
        return {
            "p_ai": p,
            "keywords": [[spans[j][0], spans[j][1]] for j in kw],
            "masked": [{"start": spans[j][0], "end": spans[j][1], "word": spans[j][2], "guess": g}
                       for j, g in zip(chosen, guesses) if g is not None],
            "nodes": len(nodes),
        }
