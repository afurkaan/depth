"""Statistical similarities between a text and a rewritten text (paper Sec. 3 and 4.2).

Six metrics: 1-gram and 2-gram Jaccard, BLEU, ROUGE-L, cosine, Levenshtein. All are in [0, 1],
higher = more similar.

Prompt handling follows the paper: "we removed prompt-similar content" before measuring.
* Jaccard uses J'(A, B) = J(A - P, B - P): n-grams of the prompt are removed from both sets.
* For every metric, a leading verbatim copy of the prompt is cut from both texts first (in the
  writing task every text starts with the same 30-word prompt).
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

from rapidfuzz.distance import LCSseq, Levenshtein

METRICS = ("jaccard1", "jaccard2", "bleu", "rougeL", "cosine", "levenshtein")
_WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def ngrams(tokens: list[str], n: int) -> list[tuple[str, ...]]:
    return list(zip(*(tokens[i:] for i in range(n))))


def strip_prompt(text: str, prompt: str) -> str:
    """Drop a leading verbatim copy of the prompt; also normalises whitespace."""
    tw, pw = text.split(), prompt.split()
    if pw and tw[:len(pw)] == pw:
        tw = tw[len(pw):]
    return " ".join(tw)


@dataclass
class Doc:
    """A text prepared once for repeated comparisons."""
    text: str
    prompt: str = ""
    norm: str = field(init=False)
    tokens: list[str] = field(init=False)
    grams: dict[int, set] = field(init=False)
    counts: Counter = field(init=False)

    def __post_init__(self):
        body = strip_prompt(self.text, self.prompt)
        self.norm = body.lower()
        self.tokens = words(body)
        prompt_tokens = words(self.prompt)
        self.grams = {n: set(ngrams(self.tokens, n)) - set(ngrams(prompt_tokens, n))
                      for n in (1, 2)}
        self.counts = Counter(self.tokens)


def jaccard(a: Doc, b: Doc, n: int) -> float:
    union = a.grams[n] | b.grams[n]
    return len(a.grams[n] & b.grams[n]) / len(union) if union else 0.0


def bleu(hyp: list[str], ref: list[str], max_n: int = 4) -> float:
    """Sentence BLEU-4 with add-one smoothing on the 2- to 4-gram precisions (Lin & Och 2004)."""
    if not hyp or not ref:
        return 0.0
    log_p = 0.0
    for n in range(1, max_n + 1):
        h, r = Counter(ngrams(hyp, n)), Counter(ngrams(ref, n))
        overlap = sum(min(c, r[g]) for g, c in h.items())
        total = max(len(hyp) - n + 1, 0)
        if n == 1:
            if overlap == 0:
                return 0.0
            p = overlap / total
        else:
            p = (overlap + 1) / (total + 1)
        log_p += math.log(p) / max_n
    brevity = 1.0 if len(hyp) > len(ref) else math.exp(1 - len(ref) / len(hyp))
    return brevity * math.exp(log_p)


def rouge_l(hyp: list[str], ref: list[str]) -> float:
    """ROUGE-L F1 from the longest common subsequence of words."""
    if not hyp or not ref:
        return 0.0
    lcs = LCSseq.similarity(hyp, ref)
    if lcs == 0:
        return 0.0
    p, r = lcs / len(hyp), lcs / len(ref)
    return 2 * p * r / (p + r)


def cosine(a: Counter, b: Counter) -> float:
    """Cosine of the word-count vectors."""
    if not a or not b:
        return 0.0
    small, large = (a, b) if len(a) < len(b) else (b, a)
    dot = sum(c * large[w] for w, c in small.items())
    return dot / math.sqrt(sum(c * c for c in a.values()) * sum(c * c for c in b.values()))


def levenshtein(a: str, b: str) -> float:
    """1 - normalised character edit distance."""
    if not a and not b:
        return 0.0
    return Levenshtein.normalized_similarity(a, b)


def similarity_vector(text: Doc, rewrite: Doc) -> list[float]:
    """The six similarities, in METRICS order. `text` is the hypothesis, `rewrite` the reference."""
    return [
        jaccard(text, rewrite, 1),
        jaccard(text, rewrite, 2),
        bleu(text.tokens, rewrite.tokens),
        rouge_l(text.tokens, rewrite.tokens),
        cosine(text.counts, rewrite.counts),
        levenshtein(text.norm, rewrite.norm),
    ]
