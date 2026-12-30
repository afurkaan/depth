"""DEPTH without the large models: a tiny random GPT-2 stands in for GPT-2-XL. No GPU, no network."""
import os
import re
import sys
import threading

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from depth import networks, scorer, trees, zeroshot  # noqa: E402
from depth.scorer import DepthReader, depth_of  # noqa: E402

TEXT = "The storm reached the coast at noon, and by evening most of the town had lost its power. " \
       "Nobody was hurt, but the old pier did not survive the night. Fishermen said they had never seen waves like these before."


class Letters:
    """A tokenizer in the style of GPT-2: a token is up to four characters, spaces belong to the next word."""
    bos_token_id = 0

    def __call__(self, text, **_):
        spans = [m.span() for m in re.finditer(r"\s?\S{1,4}", text)]
        return {"input_ids": [1 + sum(map(ord, text[a:b])) % 199 for a, b in spans], "offset_mapping": spans}

    def decode(self, ids):
        return f"<{ids[0]}>"


@pytest.fixture(scope="module")
def reader():
    from transformers import GPT2Config, GPT2LMHeadModel
    torch.manual_seed(0)
    r = DepthReader.__new__(DepthReader)
    r.device, r.dtype, r.tok = "cpu", torch.float32, Letters()
    r.model = GPT2LMHeadModel(GPT2Config(vocab_size=200, n_embd=32, n_layer=6, n_head=4, n_positions=600)).eval()
    r._take_apart()
    r.lock = threading.Lock()
    r.lens = [(torch.zeros(32, 32), torch.zeros(32)) for _ in range(6)]          # no correction: tuned lens = logit lens
    return r


def test_depth_of_known_curves():
    early, late, even = [9, 1, 1, 1, 1], [9, 9, 9, 9, 1], [8, 6, 4, 2, 0]
    d = depth_of(np.array([early, late, even, [3, 3, 3, 3, 3]], float))
    np.testing.assert_allclose(d[:3], [0.125, 0.875, 0.5])           # change in the first, the last, in all four layers
    assert np.isnan(d[3])                                            # no change: no depth


def test_reading_matches_the_model(reader):
    ids = [0] + reader.tok(TEXT)["input_ids"]
    with torch.no_grad():
        logp = reader.model(torch.tensor([ids])).logits[0].log_softmax(-1)
        states = reader.model.transformer(torch.tensor([ids]), output_hidden_states=True).hidden_states
        early = reader.model.lm_head(reader.model.transformer.ln_f(states[2][0])).log_softmax(-1)
    own = -logp[torch.arange(len(ids) - 1), ids[1:]].numpy()
    third = -early[torch.arange(len(ids) - 1), ids[1:]].numpy()
    r = reader.read(TEXT, start_token=True, everything=True)
    np.testing.assert_allclose(r.table["surp"][:, -1], own[5:], atol=1e-4)       # the first five are not scored
    np.testing.assert_allclose(r.table["surp"][:, 2], third[5:], atol=1e-4)
    np.testing.assert_allclose(r.table["ent"][:, -1], r.table["ent_final"], atol=1e-5)
    assert (r.table["rank"] >= 1).all() and r.table["surp"].shape[1] == 7
    # a word is the sum of its tokens
    words = TEXT.split()
    assert [w for w, _, _ in r.words] == words
    assert r.curves[3, -1] == pytest.approx(sum(own[t - 1] for t in r.word_tokens[3]), abs=1e-4)


def test_stream_sends_every_layer_once(reader):
    events = list(reader.stream(TEXT, start_token=True))
    assert [e[0] for e in events] == ["words"] + ["layer"] * 7 + ["done"]
    assert [e[1] for e in events[1:-1]] == list(range(7))
    np.testing.assert_allclose(events[-1][1].curves[:, 4], events[5][2])


def test_long_and_short_texts(reader):
    assert reader.read("word " * 900, start_token=True).truncated and reader.read("word " * 900).n_tokens == scorer.MAX_TOKENS
    for text in ("", "One", "Only four words here"):
        r = reader.read(text, start_token=True)
        assert scorer.raw_depth(r) is None and zeroshot.scores(r)["raw_depth"] is None
        assert networks.score_all({"x": None}, {"surp": np.zeros((3, 7))}) == {}


def test_raw_depth_is_minus_the_mean_depth(reader):
    r = reader.read(TEXT, start_token=True)
    use = r.scored & ~np.isnan(r.depth)
    assert zeroshot.scores(r)["raw_depth"] == pytest.approx(-r.depth[use].mean())
    assert 0 < r.depth[use].min() and r.depth[use].max() < 1


def test_zero_shot_formulas(reader):
    r = reader.read(TEXT, start_token=True, everything=True)
    s, t = zeroshot.scores(r), r.table
    nll, ent, var = t["surp"][:, -1], t["ent"][:, -1], t["var"][:, -1]
    assert s["loglik"] == pytest.approx(-nll.mean(), rel=1e-5) and s["entropy"] == pytest.approx(ent.mean(), rel=1e-5)
    assert s["fastdetect"] == pytest.approx((ent - nll).sum() / np.sqrt(var.sum()), rel=1e-4)
    assert s["logrank"] == pytest.approx(-np.log(t["rank"][:, -1]).mean(), rel=1e-5)
    assert s["lrr"] == pytest.approx(nll.mean() / np.log(t["rank"][:, -1]).mean(), rel=1e-5)


# ------------------------------------------------------------------ the trained parts, with their real weights
@pytest.fixture(scope="module")
def expected():
    return dict(np.load(os.path.join(ROOT, "tests", "expected.npz")))


@pytest.mark.parametrize("proxy", ["gpt2-xl", "llama2-chat"])
def test_networks_give_the_recorded_logits(expected, proxy):
    table = {k.split("/")[2]: expected[k].astype(np.float32) for k in expected if k.startswith(f"{proxy}/table/")}
    out = networks.score_all(networks.load(proxy), table)
    names = [k.split("/")[2] for k in expected if k.startswith(f"{proxy}/logit/")]
    assert sorted(out) == sorted(names) and len(names) > 1
    for n in names:
        np.testing.assert_allclose(out[n], expected[f"{proxy}/logit/{n}"], atol=0.01, err_msg=n)


def test_trees_give_the_recorded_probabilities(expected):
    models = trees.load()
    for i, model in enumerate(models):
        p = [model.probability(x) for x in expected["trees/x"]]
        np.testing.assert_allclose(p, expected["trees/p"][i], atol=1e-6)


def test_layer_choices():
    assert networks.layer_slice("all", 32) == slice(0, 33) and networks.layer_slice("final", 32) == slice(32, 33)
    assert networks.layer_slice("upto:8", 32) == slice(0, 9) and networks.layer_slice("band:9-16", 32) == slice(9, 17)


def test_sentences_cover_the_text():
    spans = [m.span() for m in re.finditer(r"\S+", TEXT)]
    rows = networks.sentences(TEXT, spans, np.arange(len(spans), dtype=float))
    assert len(rows) == 3 and rows[0]["start"] == 0 and rows[-1]["end"] == len(TEXT)
    assert all(a["end"] == b["start"] for a, b in zip(rows, rows[1:]))
    assert rows[0]["score"] < rows[1]["score"] < rows[2]["score"]


def test_packed_llama_computes_like_its_unpacked_weights(tmp_path):
    """nf4.py on a tiny random Llama: every weight is a level times its block's scale, and the packed model gives the same states."""
    import json

    from transformers import LlamaConfig, LlamaForCausalLM

    from depth import nf4
    torch.manual_seed(0)
    config = LlamaConfig(vocab_size=100, hidden_size=128, intermediate_size=256, num_hidden_layers=2, num_attention_heads=4)
    model = LlamaForCausalLM(config).eval()
    model.save_pretrained(tmp_path)
    with open(tmp_path / "model.safetensors.index.json", "w") as f:
        json.dump({"weight_map": {k: "model.safetensors" for k in model.state_dict()}}, f)
    nf4.convert(str(tmp_path), str(tmp_path / "packed" / "model.safetensors"))

    unpack = nf4.Unpacker("cpu")
    for name, module in model.named_modules():
        if name.endswith("_proj"):
            w = module.weight.data
            back = unpack(*nf4.pack(w), tuple(w.shape))
            scale = w.reshape(-1, 64).abs().amax(1, keepdim=True)
            assert ((back - w).reshape(-1, 64).abs() <= scale * .153).all()          # half the widest gap between two levels
            assert torch.equal(unpack(*nf4.pack(back), tuple(w.shape)), back)
            module.weight.data = back
    model.model.embed_tokens.half().float(), model.lm_head.half().float(), model.model.norm.half().float()
    ids = torch.randint(0, 100, (1, 40))
    for device in ["cpu"] + ["mps"] * torch.backends.mps.is_available():
        packed = nf4.load(device, str(tmp_path), str(tmp_path / "packed" / "model.safetensors"))
        with torch.inference_mode():
            assert torch.allclose(packed(ids.to(device)).logits.cpu(), model(ids).logits, atol=2e-3), device
