"""Metrics, losses and one end-to-end training run on a tiny random encoder (CPU)."""
import copy

import numpy as np
import pytest
import torch
from transformers import AutoTokenizer, BertConfig, BertModel

from magret import evaluate, features, generate, train
from magret.bench import load_task
from magret.config import load_yaml, models_config
from magret.model import class_weights, contrastive_loss, rewrite_cosines, train_head

CLASSES = ["human", "a", "b"]


def test_multiclass_and_binary_conventions():
    y = np.array([0, 0, 1, 1, 1, 2, 2, 2])
    pred = np.array([0, 1, 1, 1, 2, 2, 2, 0])
    r = evaluate.multiclass(y, pred, CLASSES)
    assert r["f1"]["human"] == pytest.approx(0.5)            # P 1/2, R 1/2
    assert r["f1"]["a"] == pytest.approx(2 / 3) and r["f1"]["b"] == pytest.approx(2 / 3)
    assert r["macro_f1"] == pytest.approx((0.5 + 2 / 3 + 2 / 3) / 3)
    b = evaluate.binary(y, pred, CLASSES)
    # paper convention: machine = mean of the per-model F1s, macro = mean of the two columns
    assert b["paper"]["machine"] == pytest.approx(2 / 3)
    assert b["paper"]["macro_f1"] == pytest.approx((0.5 + 2 / 3) / 2)
    # collapsed: 5 of 6 machine texts called machine, 1 human called machine
    assert b["collapsed"]["machine"] == pytest.approx(2 * 5 / (2 * 5 + 1 + 1))
    assert b["collapsed"]["human"] == pytest.approx(0.5)


def test_by_parameter_uses_diagonal_and_single_axis_only():
    nan = float("nan")
    y = np.array([0, 1, 1, 1, 2, 2])
    pred = np.array([0, 1, 2, 2, 2, 2])
    temp = np.array([nan, 0.3, 0.9, 0.3, 0.3, nan])
    top_p = np.array([nan, 0.3, 0.9, 0.9, nan, 0.9])
    out = evaluate.by_parameter(y, pred, CLASSES, temp, top_p, [0.3, 0.9])
    # v=0.3: human + the (0.3, 0.3) text of a + the t=0.3 text of b, all correct;
    # the off-diagonal (0.3, 0.9) text belongs to neither value
    assert out["0.3"] == pytest.approx(1.0)
    # v=0.9: human correct, a's (0.9, 0.9) text predicted b, b's p=0.9 text correct
    assert out["0.9"] == pytest.approx((1.0 + 0.0 + 2 / 3) / 3)


def test_contrastive_loss_prefers_own_rewrite():
    rewrites = torch.eye(3)
    aligned = torch.eye(3)
    positive = torch.tensor([0, 1, 2])
    good = contrastive_loss(aligned, rewrites, positive, tau=0.1, margin=0.3)
    bad = contrastive_loss(aligned[[1, 2, 0]], rewrites, positive, tau=0.1, margin=0.3)
    assert good < bad
    # an anchor without a positive is penalised only for being close to some rewrite
    none = torch.tensor([-1])
    far = contrastive_loss(torch.tensor([[-1.0, -1.0, -1.0]]), rewrites, none, 0.1, 0.3)
    near = contrastive_loss(torch.tensor([[1.0, 0.0, 0.0]]), rewrites, none, 0.1, 0.3)
    assert far == 0 and near > 0


def test_head_learns_and_weights_balance():
    rng = np.random.default_rng(0)
    y = np.array([0] * 10 + [1] * 90)
    x = (rng.normal(size=(100, 4)) + 3 * y[:, None]).astype(np.float32)
    w = class_weights(y, 2)
    assert w[0] / w[1] == pytest.approx(9.0)
    net = train_head(x, y, 2, epochs=60, hidden=8, dropout=0.0, lr=0.05, weight_decay=0.0,
                     seed=0, x_val=x, y_val=y)
    with torch.no_grad():
        assert (net(torch.from_numpy(x)).argmax(1).numpy() == y).mean() > 0.95


def test_rewrite_cosines():
    emb = np.array([[1.0, 0.0], [0.0, 2.0]], dtype=np.float32)
    rewrite_emb = {"s": np.array([[3.0, 0.0], [0.0, 1.0]], dtype=np.float32)}
    cos = rewrite_cosines(emb, ["s", "s"], rewrite_emb)
    assert np.allclose(cos, [[1, 0], [0, 1]])


@pytest.fixture(scope="module")
def tiny_encoder(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny_bert")
    tok = AutoTokenizer.from_pretrained("google-bert/bert-base-uncased")
    tok.save_pretrained(path)
    torch.manual_seed(0)
    BertModel(BertConfig(vocab_size=tok.vocab_size, hidden_size=32, num_hidden_layers=2,
                         num_attention_heads=2, intermediate_size=64)).save_pretrained(path)
    return str(path)


def test_training_pipeline_end_to_end(tiny_encoder, tmp_path):
    cfg_models = models_config()
    names = ["fake_a", "fake_b", "fake_c"]
    for n in names:
        cfg_models["models"][n] = {"backend": "dummy", "sampling": "both", "open_source": n != "fake_a"}
    try:
        for n in names:
            generate.run_model(n, ["eli5"], ["train", "val", "test"], ["greedy", "diagonal"],
                               limit=5, gen_dir=tmp_path)
        data = load_task("eli5", names, gen_dir=tmp_path, require_complete=False)
        feats = features.compute(data, workers=1)
    finally:
        for n in names:
            cfg_models["models"].pop(n, None)
    assert len(feats.instances) == 15 * (1 + 3 * 4)

    cfg = copy.deepcopy(load_yaml("train.yaml"))
    cfg["semantic"].update(encoder=tiny_encoder, epochs=2, max_len=48, batch_size=6)
    out = train.run_seed(feats, names, cfg, seed=0, device="cpu", log=lambda s: None)
    assert set(out) == set(train.VARIANTS)
    for v in train.VARIANTS:
        assert set(out[v]["f1"]) == {"human", *names}
        assert 0 <= out[v]["macro_f1"] <= 1 and set(out[v]["by_parameter"]) == {"0.3", "0.5", "0.7", "0.9"}
    # the dummy generators differ in vocabulary, so rewrite similarities identify the source
    assert out["wo_sem"]["macro_f1"] > 0.9

    # OOD: only open-source rewrites are used, every class is still predicted
    ood = train.run_seed(feats, ["fake_b", "fake_c"], cfg, seed=0, device="cpu", log=lambda s: None)
    assert set(ood["magret"]["f1"]) == {"human", *names}

    agg = train.aggregate([out, out])
    assert agg["wo_sem"]["macro_f1"]["mean"] == pytest.approx(out["wo_sem"]["macro_f1"])
    assert agg["wo_sem"]["macro_f1"]["std"] == pytest.approx(0.0)
    md = train.markdown({"classes": ["human", *names], "mean": agg})
    assert md.count("\n") == 4 and "wo_ret" in md


def test_report_renders_tables_and_figures(tmp_path, monkeypatch):
    import json
    import sys
    from magret import report
    from magret.similarity import METRICS

    classes = ["human", "llama", "wizard", "qwen", "glm"]
    grid = [0.3, 0.5, 0.7, 0.9]
    y = np.array([0] * 20 + [c for c in range(1, 5) for _ in range(40)])
    temp = np.array([np.nan] * 20 + [grid[i % 4] for _ in range(4) for i in range(40)])
    pred = y.copy()
    pred[::7] = (pred[::7] + 1) % 5
    run = {v: evaluate.report(y, pred, classes, temp, temp, grid) for v in train.VARIANTS}
    (tmp_path / "magret_yelp_full.json").write_text(json.dumps({
        "task": "yelp", "ood": False, "classes": classes, "rewrite_models": classes[1:],
        "seeds": [0, 1], "mean": train.aggregate([run, run]), "runs": [run, run]}))
    cells = {m: {f"{v}|{v}": 2.0 for v in grid} for m in classes[1:]}
    (tmp_path / "analysis_yelp.json").write_text(json.dumps({
        "task": "yelp", "models": classes[1:], "table1": cells, "table2": cells,
        "figure2": {m: {k: 1.5 for k in METRICS} for m in classes[1:]}}))
    base = dict(run["magret"], binary_run={"human": 0.5, "machine": 0.75, "macro_f1": 0.625})
    (tmp_path / "seqxgpt_yelp.json").write_text(json.dumps({
        "task": "yelp", "classes": classes, "whitebox_models": ["llama", "qwen"], "seeds": [0, 1],
        "mean": train.aggregate([{"seqxgpt": base}] * 2), "runs": [{"seqxgpt": base}] * 2}))
    (tmp_path / "qa_yelp.json").write_text(json.dumps({
        "human": {"texts": 152, "words_mean": 139.2},
        "llama": {"texts": 760, "words_mean": 103.4, "empty": 0, "short": 3, "cut_off": 0, "refusals": 1,
                  "same_as_greedy": {"t0.3_p0.3": 0.5, "t0.9_p0.9": 0.0}}}))
    monkeypatch.setattr(sys, "argv", ["report", "--result-dir", str(tmp_path)])
    report.main()
    text = (tmp_path / "REPORT.md").read_text()
    # the baseline comes first, as in the paper; its Table 4 row uses the separately trained detector
    assert text.index("| SeqXGPT (ours) |") < text.index("| MAGRET (ours) |")
    assert "| SeqXGPT (paper) | 0.678 | 0.997 | 0.994 | 0.974 | 0.981 |" in text
    assert "| yelp | SeqXGPT (ours) | 0.500 | 0.750 | 0.625 |" in text
    assert "log-probabilities from: LLaMA, Qwen" in text
    assert "| yelp | LLaMA | 760 | 103 | 0 | 0 | 1 | 50 % | – | – | 0 % |" in text
    # our rows and the paper's rows, with the paper's macro recomputed over the shared classes
    assert "| MAGRET (ours) |" in text and "| MAGRET (paper) | 0.952 | 0.978 | 0.969 | 0.954 | 0.948 |" in text
    assert "0.960 over these classes (0.967 over all 7)" in text
    assert "| paper | ChatGPT | 1: own / cross | 5.15 | 4.88 | 4.32 | 3.31 |" in text
    assert (tmp_path / "fig2_cohens_d.png").stat().st_size > 10_000
    assert (tmp_path / "fig3_f1_by_parameter.png").stat().st_size > 10_000
