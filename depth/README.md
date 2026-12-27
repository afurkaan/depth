# DEPTH

A frozen GPT-2-XL reads the text once. After every layer a pretrained tuned lens turns the hidden state into a
next-word prediction, which gives 49 surprisal values per word. DEPTH uses them in two ways, as in the progress report:

* **Depth residual.** `D(w)` says how deep in the network the surprisal of a word changes. Subtracting the normal depth
  of human words that are equally surprising at the last layer leaves the residual. It needs no AI text, and is weak alone.
* **Layer profile classifier.** Logistic regression on the mean surprisal at each of the 49 readouts and three
  last-layer statistics (likelihood, rank, entropy). **The app takes its verdict from this one.** The residual is shown per word.

| File | Content |
|---|---|
| `scorer.py` | readouts, word depth, residual, layer profile; `DepthReader.stream` hands out each layer while the model runs |
| `fit.py` | fits the human reference and the classifier on MAGE, writes `weights/gpt2-xl.json` |
| `weights/gpt2-xl.json` | the fitted numbers used by the app |

This is a compact implementation written for the app from the definitions in the report. It is separate from the
experiment code behind the report's tables.

## Fit again

`fit.py` needs `train.csv` and `test.csv` of [yaful/MAGE](https://huggingface.co/datasets/yaful/MAGE) as
`depth/data/mage_train.csv` and `depth/data/mage_test.csv`.

```bash
.venv/bin/python depth/fit.py --per_class 3000
```

3000 texts per class is the size used in the report. Scored texts are cached, so a stopped run continues where it was
and a larger run reuses a smaller one.

The weights in the repository come from a smaller run, `--per_class 500`. On 500 MAGE test texts (250 human, 250 AI, balanced
over domains):

| | AUROC |
|---|---|
| 3 last-layer statistics | 0.660 |
| **+ layer profile (used in the app)** | **0.706** (95% interval 0.66 to 0.75), accuracy 0.69 |
| depth residual alone | 0.547 |

| Reference texts per class | 60 | 125 | 250 | 500 |
|---|---|---|---|---|
| AUROC | 0.638 | 0.662 | 0.681 | 0.706 |

| Scored tokens in the text | under 65 | 65 to 255 | 256 and more |
|---|---|---|---|
| AUROC | 0.539 | 0.755 | 0.830 |

More reference data still helps; the report has 0.770 on its own MAGE pool with 3000 per class. Short texts cannot be
judged, which is why the app warns about them.

## Choices

| Item | Here |
|---|---|
| Input | line breaks and repeated spaces become one space; at most 512 tokens |
| Not scored | first token, the next 5 predicted tokens, a word cut off at the end, words whose surprisal changes by less than 0.001 nats |
| Minimum | 10 scored words |
| Precision | fp16 on GPU; against fp32 on CPU the features differ by at most 0.0013 on a test sentence |
| Reference sample | balanced over class and the ten MAGE domains, texts under 20 words left out |
