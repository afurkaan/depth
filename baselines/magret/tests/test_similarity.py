"""Similarity metrics against reference implementations, and the feature / analysis pipeline."""
import numpy as np
import pytest
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from rouge_score import rouge_scorer

from magret import analysis, features, generate
from magret.bench import load_task
from magret.config import models_config
from magret.similarity import (METRICS, Doc, bleu, cosine, jaccard, levenshtein, rouge_l,
                               similarity_vector, strip_prompt, words)

A = "the sky appears blue because air molecules scatter short wavelengths of sunlight more strongly"
B = "the sky is blue because molecules in the air scatter blue light from the sun more than red light"


def test_words_and_strip_prompt():
    assert words("Don't  PANIC, it's 42!") == ["don't", "panic", "it's", "42"]
    assert strip_prompt("The  code was\npatterned so", "The code was") == "patterned so"
    assert strip_prompt("Other text", "The code was") == "Other text"


def test_jaccard_removes_prompt_vocabulary():
    a, b = Doc("alpha beta gamma delta"), Doc("alpha beta epsilon")
    assert jaccard(a, b, 1) == pytest.approx(2 / 5)
    # with the prompt's words removed only {gamma, delta} vs {epsilon} remain
    a, b = Doc("alpha beta gamma delta", "why alpha beta"), Doc("alpha beta epsilon", "why alpha beta")
    assert jaccard(a, b, 1) == 0.0
    assert jaccard(Doc(""), Doc(""), 1) == 0.0


def test_bleu_matches_nltk():
    for hyp, ref in ((A, B), (B, A), (A, A), (A + " " + B, B)):
        h, r = words(hyp), words(ref)
        expected = sentence_bleu([r], h, smoothing_function=SmoothingFunction().method2)
        assert bleu(h, r) == pytest.approx(expected, abs=1e-9)
    assert bleu([], words(A)) == 0.0 and bleu(words("zzz"), words(A)) == 0.0


def test_rouge_l_matches_rouge_score():
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    for hyp, ref in ((A, B), (B, A), (A, A)):
        expected = scorer.score(ref, hyp)["rougeL"].fmeasure
        assert rouge_l(words(hyp), words(ref)) == pytest.approx(expected, abs=1e-9)


def test_cosine_and_levenshtein_bounds():
    a, b = Doc(A), Doc(B)
    assert cosine(a.counts, a.counts) == pytest.approx(1.0)
    assert 0 < cosine(a.counts, b.counts) < 1
    assert levenshtein("kitten", "sitting") == pytest.approx(1 - 3 / 7)
    assert levenshtein("", "") == 0.0
    vec = similarity_vector(a, a)
    assert len(vec) == len(METRICS) and all(v == pytest.approx(1.0) for v in vec)
    assert all(0 <= v <= 1 for v in similarity_vector(a, b))
    assert similarity_vector(Doc(""), a) == [0.0] * len(METRICS)


@pytest.fixture(scope="module")
def fake_bench(tmp_path_factory):
    """A tiny benchmark from three dummy generators with different word preferences."""
    gen_dir = tmp_path_factory.mktemp("gen")
    cfg = models_config()
    names = ["fake_a", "fake_b", "fake_c"]
    for n in names:
        cfg["models"][n] = {"backend": "dummy", "sampling": "both"}
    try:
        for n in names:
            generate.run_model(n, ["eli5"], ["train", "val"], ["greedy", "diagonal", "offdiagonal"],
                               limit=6, gen_dir=gen_dir)
        yield gen_dir, names
    finally:
        for n in names:
            cfg["models"].pop(n, None)


def test_features_and_analysis(fake_bench, tmp_path):
    gen_dir, names = fake_bench
    # only 6 of each split's samples were generated, so allow incomplete models
    data = load_task("eli5", names, ["train", "val"], gen_dir, require_complete=False)
    assert data.models == names and data.dropped["sample without all rewrites"] == 52 - 12
    # 12 samples: 1 human + 3 models x 16 sampled settings each; greedy texts are not instances
    assert len(data.instances) == 12 * (1 + 3 * 16)
    assert all(i.setting != "greedy" for i in data.instances)
    assert set(data.rewrites) == {i.sample_id for i in data.instances}

    feats = features.compute(data, workers=1)
    assert feats.sim.shape == (len(data.instances), 3, len(METRICS))
    assert np.isfinite(feats.sim).all() and feats.sim.min() >= 0 and feats.sim.max() <= 1
    path = features.save(feats, tmp_path)
    again = features.load("eli5", tmp_path)
    assert path.exists() and np.array_equal(again.sim, feats.sim) and again.instances == feats.instances

    # a model's sampled text is closer to its own greedy text than to the other models' ...
    t1 = analysis.table1(feats, "fake_a")
    assert len(t1) == 16 and all(v > 1 for v in t1.values())
    # ... and the less random the sampling, the closer it is
    assert t1[(0.3, 0.3)] > t1[(0.9, 0.9)]
    t2 = analysis.table2(feats, "fake_a")
    assert set(t2) == set(t1) and all(np.isfinite(v) for v in t2.values())
    d = analysis.figure2(feats)
    assert set(d) == set(names) and all(d[m]["jaccard1"] > 0.5 for m in names)
    assert "| 0.3 |" in analysis.grid_markdown(t1, [0.3, 0.5, 0.7, 0.9], "t")


def test_incomplete_model_is_excluded(fake_bench):
    gen_dir, names = fake_bench
    # asking for 20 train samples when only 6 were generated: no model is complete
    strict = load_task("eli5", names, ["train"], gen_dir)
    assert strict.models == [] and any("greedy incomplete" in r for r in strict.dropped)
    loose = load_task("eli5", names, ["train"], gen_dir, require_complete=False)
    assert loose.models == names and len({i.sample_id for i in loose.instances}) == 6
