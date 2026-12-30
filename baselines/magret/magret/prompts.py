"""Task prompts sent to the generators, and clean-up of what comes back.

The paper reuses the prompt design of SICO (Lu et al. 2023) but does not print its instructions.
QA sends the bare question (as in the paper's Fig. 1); the other two wrap the SICO prompt in a
one-line instruction modelled on SICO's task descriptions.
"""
from __future__ import annotations

import re

WRITING = (
    "Continue the following academic paragraph. Begin your answer with the given text, then "
    "complete the paragraph. Output only the paragraph.\n\n{prompt}"
)
REVIEW = (
    "Write a review about the given object and key words, with the specified sentiment. "
    "Output only the review.\n\n{prompt}"
)


def build_user_message(kind: str, prompt: str) -> str:
    if kind == "qa":
        return prompt
    if kind == "writing":
        return WRITING.format(prompt=prompt)
    if kind == "review":
        return REVIEW.format(prompt=prompt)
    raise ValueError(f"unknown task kind {kind!r}")


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _align_prefix(prompt: str, text: str) -> str:
    """Make a continuation start with the prompt exactly once.

    Human texts in the writing task contain the 30-word prompt as their opening, so machine texts
    must too. Models either repeat the prompt (possibly after a preamble) or continue directly.
    """
    words = prompt.split()
    # tolerate arbitrary whitespace between the prompt's words
    pattern = r"\s+".join(re.escape(w) for w in words)
    m = re.search(pattern, text[: len(prompt) + 400])
    if m:
        return _norm(prompt) + text[m.end():]
    # direct continuation, sometimes written as "...<last words of the prompt> and so on"
    text = re.sub(r"^(\.{2,}|…)\s*", "", text)
    cont = text.split()
    for k in range(min(8, len(words), len(cont)), 0, -1):
        if [w.lower() for w in words[-k:]] == [w.lower() for w in cont[:k]]:
            text = text.split(None, k)[k] if len(cont) > k else ""
            break
    joiner = "" if text[:1] in ".,;:!?)" else " "
    return _norm(prompt) + joiner + text


def postprocess(kind: str, prompt: str, raw: str) -> str:
    text = raw.strip()
    if kind == "writing" and text:
        text = _align_prefix(prompt, text)
    return text.strip()
