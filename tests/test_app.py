"""The app without any language model: examples, texts of the page and the files behind the verdicts."""
import io
import json
import os
import re
import sys
import zipfile

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "app")]
import detectors  # noqa: E402
import documents  # noqa: E402
import server  # noqa: E402

SAMPLES = server.samples()


def test_one_depth_model_and_three_baselines():
    assert [d.id for d in detectors.DETECTORS] == ["depth", "sgg-atd", "m-range", "magret"]


def test_magret_has_a_result_for_every_example_and_for_nothing_else():
    magret = detectors.MAGRET()
    magret.load()
    for s in SAMPLES:
        p = list(magret.run(s["text"]))[-1]["p_ai"]
        assert 0 <= p <= 1, s["id"]
    assert list(magret.run("Some other text."))[-1]["p_ai"] is None
    assert 0.8 < magret.metrics()["squad"] < 1


def test_depth_probability_rises_with_the_score():
    depth = detectors.Depth()
    with open(os.path.join(ROOT, "app/depth.json")) as f:
        depth.w = json.load(f)
    for tokens in (15, 60, 200, 512):
        p = [depth.probability(s, tokens) for s in (-8, -2, -.5, 0, .5, 2, 8)]
        assert p == sorted(p) and p[0] < .1 and p[-1] > .9
    assert all(len(v) == 33 for v in depth.w["profiles"].values())


def test_quoted_scores_come_from_the_common_test():
    assert np.isclose(detectors.mage_auroc("llama2:w4_mrd"), .961, atol=1e-3)
    assert np.isclose(detectors.mage_auroc("m-range:ghostbuster/indomain_all"), .674, atol=1e-3)


def test_page_texts_exist_in_both_languages():
    with open(os.path.join(ROOT, "app/web/i18n.js"), encoding="utf-8") as f:
        tr, en = re.search(r"tr: \{(.*?)\n  \},\n  en: \{(.*?)\n  \},\n\};", f.read(), re.S).groups()
    names = lambda s: re.findall(r"(\w+):", re.sub(r'"[^"]*"', "", s))
    assert names(tr) == names(en)
    for s in SAMPLES:
        assert f"{s['id']}:" in tr


class Words:
    """Stands in for the tokenizer: every word is one token."""
    def __call__(self, line, **_):
        return {"offset_mapping": [m.span() for m in re.finditer(r"\S+", line)]}


def test_long_texts_are_cut_into_passages_that_fit():
    assert detectors.split("one two three", Words()) == [(0, 3)]
    sentence = "a b c d e f g h i. "
    for n in (52, 100, 300):
        parts = detectors.split((sentence * n).strip(), Words())
        assert parts[0][0] == 0 and parts[-1][1] == 9 * n
        assert all(a[1] == b[0] for a, b in zip(parts, parts[1:]))
        assert all(0 < b - a <= 511 and b % 9 == 0 for a, b in parts)          # whole sentences
    parts = detectors.split("word " * 9000, Words())
    assert len(parts) == 10 and max(b - a for a, b in parts) <= 511            # no sentence ends, and the limit


def word_file(*paragraphs):
    w = documents.WORD
    body = "".join(f"<p>{''.join(f'<r><t>{run}</t></r>' for run in p)}</p>" for p in paragraphs)
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        z.writestr("word/document.xml", f'<document xmlns="{w[1:-1]}"><body>{body}</body></document>')
    return out.getvalue()


def test_files_become_text():
    assert documents.read("a.TXT", "\ufeffCafé  one\r\ntwo".encode()) == "Café one\ntwo"
    assert documents.read("a.txt", "naïve".encode("cp1252")) == "naïve"
    assert documents.read("a.docx", word_file(["First ", "line."], ["Second."])) == "First line.\nSecond."
    assert documents.join_lines(["A long sen-\ntence goes\non.\n12", "Next page."]) == "A long sentence goes on.\n\nNext page."


@pytest.mark.parametrize("name, data, why", [("a.png", b"x", "type"), ("a.pdf", b"%PDF-1.4 x", "broken"),
                                             ("a.docx", b"PK", "broken"), ("a.txt", b" \n", "empty")])
def test_unreadable_files_say_why(name, data, why):
    with pytest.raises(documents.Unreadable, match=why):
        documents.read(name, data)
    with open(os.path.join(ROOT, "app/web/i18n.js"), encoding="utf-8") as f:
        assert f.read().count(f"{why}: ") >= 2
