"""SeqXGPT baseline: word alignment, white-box scoring on a tiny random LM, training (CPU)."""
import numpy as np
import pytest
import torch
from transformers import AutoTokenizer, GPT2Config, GPT2LMHeadModel

from magret import features, seqxgpt, whitebox
from magret.bench import Instance


def test_word_values_follow_offsets():
    text = "ab cde  f gh"
    #        tokens: "ab" | " c" | "de" | "f" | (special) ; "gh" lies past the scored tokens
    offsets = [(0, 0), (0, 2), (2, 4), (4, 6), (8, 9), (0, 0)]
    values = [np.nan, 1.0, 2.0, 4.0, 6.0, 9.0]
    out = whitebox.word_values(text, offsets, values)
    # "cde": c from the 2.0 token, d and e from the 4.0 token -> character-weighted mean
    assert out == pytest.approx([1.0, (2 + 4 + 4) / 3, 6.0])
    # a character covered by two tokens takes their mean; an unscored word inside the text gets 0
    out = whitebox.word_values("ab cd ef", [(0, 2), (0, 2), (6, 8)], [1.0, 3.0, 5.0])
    assert out == pytest.approx([2.0, 0.0, 5.0])


@pytest.fixture(scope="module")
def tiny_lm():
    tok = AutoTokenizer.from_pretrained("google-bert/bert-base-uncased")
    torch.manual_seed(0)
    model = GPT2LMHeadModel(GPT2Config(vocab_size=tok.vocab_size, n_embd=32, n_layer=2, n_head=2,
                                       n_positions=128)).eval()
    return tok, model


def test_token_nll_matches_model_loss_and_ignores_padding(tiny_lm):
    tok, model = tiny_lm
    ids, _ = whitebox.encode(tok, ["the quick brown fox jumps over the lazy dog", "hello world"], 64)
    long, short = (torch.tensor([row]) for row in ids)
    alone = whitebox.token_nll(model, long, torch.ones_like(long), chunk=3)
    assert torch.isnan(alone[0, 0]) and not torch.isnan(alone[0, 1:]).any()
    with torch.no_grad():
        reference = model(input_ids=long, labels=long).loss
    assert alone[0, 1:].mean().item() == pytest.approx(reference.item(), rel=1e-4)
    # the short text scores the same alone and right-padded next to the long one
    batch = torch.zeros((2, long.shape[1]), dtype=torch.long)
    mask = torch.zeros_like(batch)
    batch[0], mask[0] = long[0], 1
    batch[1, :short.shape[1]], mask[1, :short.shape[1]] = short[0], 1
    both = whitebox.token_nll(model, batch, mask)
    solo = whitebox.token_nll(model, short, torch.ones_like(short))
    assert torch.allclose(both[1, 1:short.shape[1]], solo[0, 1:], atol=1e-4)
    assert torch.isnan(both[1, short.shape[1]:]).all()


def test_score_texts_gives_one_value_per_word_and_cuts_long_texts(tiny_lm):
    tok, model = tiny_lm
    texts = ["Short one.", "A somewhat longer text, with naïve punctuation — and more words here.",
             "word " * 60]
    out = whitebox.score_texts(model, tok, texts, "cpu", max_tokens=24, batch_tokens=40)
    assert [len(a) for a in out[:2]] == [2, 12]        # the dash counts as a word
    assert 15 <= len(out[2]) <= 22 and all(np.isfinite(a).all() and (a > 0).all() for a in out)
    # batching does not change the result
    again = whitebox.score_texts(model, tok, texts, "cpu", max_tokens=24, batch_tokens=1000)
    assert all(np.allclose(a, b, atol=1e-4) for a, b in zip(out, again))


def test_start_token_added_only_when_tokenizer_adds_none(tiny_lm):
    tok, _ = tiny_lm
    ids, offsets = whitebox.encode(tok, ["hello"], 16)
    assert ids[0][0] == tok.cls_token_id and offsets[0][0] == (0, 0) and ids[0].count(tok.cls_token_id) == 1

    class Bare:                      # a tokenizer without special tokens, like Qwen's
        bos_token_id, eos_token_id, pad_token_id = None, 7, 9

        def get_vocab(self):
            return {"<|endoftext|>": 5}

        def convert_tokens_to_ids(self, token):
            return self.get_vocab()[token]

        def __call__(self, texts, **kwargs):
            return {"input_ids": [[11, 12] for _ in texts], "offset_mapping": [[(0, 2), (2, 5)] for _ in texts]}

    ids, offsets = whitebox.encode(Bare(), ["hello"], 16)
    assert ids == [[5, 11, 12]] and offsets == [[(0, 0), (0, 2), (2, 5)]]


def _fake_task(tmp_path, rng):
    """Three sources; a text's own model finds it less surprising than the other model does."""
    models, instances, arrays = ["a", "b"], [], {"a": [], "b": []}
    for split, n in (("train", 12), ("val", 6), ("test", 10)):
        for idx in range(n):
            for label in ("human", "a", "b"):
                setting = "human" if label == "human" else "t0.3_p0.3" if idx % 2 else "t0.9_p0.9"
                value = None if label == "human" else float(setting[1:4])
                n_words = int(rng.integers(20, 60))
                instances.append(Instance(f"fake/{split}/{idx:04d}", "fake", split, label, setting,
                                          value, value, "w " * n_words, "p"))
                for m in models:
                    level = 6.0 if label == "human" else 1.5 if label == m else 3.5
                    arrays[m].append((level + rng.normal(0, 0.5, n_words + (3 if m == "a" else 0)))
                                     .astype(np.float32))
    keys = [whitebox.instance_key(i) for i in instances]
    for m in models:
        whitebox.save(whitebox.path_for("fake", m, tmp_path), keys, arrays[m], {"max_tokens": 512})
    feats = features.TaskFeatures("fake", models, instances, np.zeros((len(instances), 2, 6), np.float32), {})
    return feats, models, keys


def test_whitebox_storage_and_seqxgpt_training(tmp_path):
    feats, models, keys = _fake_task(tmp_path, np.random.default_rng(0))
    path = whitebox.path_for("fake", "a", tmp_path)
    assert whitebox.is_done(path, keys, 512) and not whitebox.is_done(path, keys[:-1], 512)
    assert not whitebox.is_done(path, keys, 256)
    x = whitebox.word_features("fake", feats.instances, models, max_words=40, out_dir=tmp_path)
    # model "a" scored 3 more words than "b": only the words both scored are kept, capped at 40
    assert all(a.shape == (min(40, len(i.text.split())), 2) for a, i in zip(x, feats.instances))
    with pytest.raises(ValueError):
        whitebox.word_features("fake", feats.instances[1:], models, 40, tmp_path)

    values, mask = seqxgpt.pad(x)
    net = seqxgpt.SeqXGPT(2, 3, values.shape[1])
    assert net(values[:4], mask[:4]).shape == (4, values.shape[1], 3)

    cfg = dict(max_words=40, epochs=12, batch_size=12, lr=[1e-5, 2e-3], weight_decay=0.1, warmup=0.1,
               dropout=0.1, balanced=False)
    logs = []
    result = seqxgpt.run_task(feats, x, cfg, seeds=[0, 1], device="cpu", log=logs.append)
    assert result["lr"] == 2e-3 and "validation macro-F1 by learning rate" in logs[0]
    mean = result["mean"]["seqxgpt"]
    assert set(mean["f1"]) == {"human", "a", "b"} and mean["macro_f1"]["mean"] > 0.9
    assert mean["binary_run"]["machine"]["mean"] > 0.9 and set(mean["by_parameter"]) == {"0.3", "0.9"}
    assert len(result["runs"]) == 2 and result["classes"] == ["human", "a", "b"]


def test_whitebox_cli_resumes_and_survives_a_failing_model(tiny_lm, tmp_path, monkeypatch, capsys):
    import sys

    feats, _, keys = _fake_task(tmp_path / "unused", np.random.default_rng(1))
    monkeypatch.setattr(whitebox.feat, "load", lambda task, feature_dir: feats)
    (tmp_path / "feat").mkdir()
    (tmp_path / "feat" / "squad.npz").touch()
    loads = []

    def fake_loader(name, device):
        loads.append(name)
        if name == "wizard":
            raise RuntimeError("no such checkpoint")
        return tiny_lm

    monkeypatch.setattr(whitebox, "load_scorer", fake_loader)
    argv = ["whitebox", "--tasks", "squad", "eli5", "--models", "llama", "wizard", "qwen", "--device", "cpu",
            "--feature-dir", str(tmp_path / "feat"), "--out-dir", str(tmp_path / "wb")]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit, match="wizard"):
        whitebox.main()
    out = capsys.readouterr().out
    assert "eli5: no features yet" in out and "no such checkpoint" in out
    assert loads == ["llama", "wizard", "qwen"]            # qwen still ran after wizard failed
    stored, arrays, meta = whitebox.load(whitebox.path_for("squad", "qwen", tmp_path / "wb"))
    assert stored == keys and meta["max_tokens"] == 512
    assert [len(a) for a in arrays] == [len(i.text.split()) for i in feats.instances]
    assert whitebox.available_models("squad", tmp_path / "wb") == ["llama", "qwen"]
    # a second run only retries the model that failed
    loads.clear()
    with pytest.raises(SystemExit):
        whitebox.main()
    assert loads == ["wizard"] and "== llama: all tasks done" in capsys.readouterr().out
