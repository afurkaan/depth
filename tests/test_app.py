"""The app without any language model: examples, texts of the page and the files behind the verdicts."""
import json
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "app")]
import detectors  # noqa: E402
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
