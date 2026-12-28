# DEPTH

[Feature ablations, five-seed results, paired inference, TreeSHAP and calibration](PAPER_RESULTS.md)

A frozen GPT-2-XL reads the text once. After every layer a pretrained tuned lens turns the hidden state into a
next-word prediction, which gives 49 surprisal values per word. DEPTH uses them in two ways, as in the progress report:

* **Depth residual.** `D(w)` says how deep in the network the surprisal of a word changes. Subtracting the normal depth
  of human words that are equally surprising at the last layer leaves the residual. It needs no AI text, and is weak alone.
* **Classifier.** The app uses three length-specific XGBoost classifiers with the original
  layer profile, adjacent layer changes, and word-level depth and surprisal statistics.
  Only one classifier runs per text. The displayed per-word residual is unchanged.

[12-model experiment and external evaluation](EXPERIMENTS.md)

| File | Content |
|---|---|
| `scorer.py` | readouts, word depth, residual, layer profile; `DepthReader.stream` hands out each layer while the model runs |
| `fit.py` | fits the human reference and the classifier on MAGE, writes `weights/gpt2-xl.json` |
| `weights/gpt2-xl.json` | the fitted numbers used by the app |

This is a compact implementation written for the app from the definitions in the report. It is separate from the
experiment code behind the report's tables.

## Current app classifier

Install the repository requirements again if upgrading from the logistic version.
The app loads `weights/depth-{0,1,2}.ubj` and `weights/classifier.json`.
The original `gpt2-xl.json` still supplies reference curves and residuals.
The classifier was selected by MAGE training CV. Its MAGE test AUROC is 0.8921,
with accuracy 0.804. Short texts remain difficult (accuracy 0.620).
On Ghostbuster, accuracy rose from 0.830 to 0.905. Of 1,199 texts, 1,141
had at least 256 scored tokens. No text had fewer than 65. In the 58 remaining
texts accuracy fell from 0.707 to 0.621. The MLP with extra features and no length
split had slightly higher Ghostbuster AUROC (0.9723 vs 0.9683). The app keeps the
MAGE training CV winner to avoid tuning on external test data.

Rebuild from the repository root after running the MAGE fit below with the same data
and sampling seed. Use a clean cache if the source CSVs change.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
.venv/bin/python -m depth.experiment select
.venv/bin/python -m depth.experiment mage_test
.venv/bin/python -m depth.export
.venv/bin/python -m depth.ghostbuster
.venv/bin/python -m depth.experiment ghostbuster_test
.venv/bin/python -m depth.report > depth/EXPERIMENTS.md
```

## Previous logistic classifier

The logistic baseline uses 6,000 MAGE training texts (3,000 per class). Five folds stratified by
class and domain selected the original 52 features and C=1.0 (mean validation AUROC 0.7594).
Adding adjacent-layer changes did not win. Both fits below use the same cached test features
on 500 texts, with no exact normalized matches in training. The historical results below
the comparison may differ slightly from this GPU run (fp16, rounded cache).
Accuracy uses a 0.5 threshold. Short texts remain difficult. Long-text accuracy fell despite
higher AUROC. The interval covers sampling variation on these test rows only.

| MAGE | n | Old AUROC | New AUROC | Old accuracy | New accuracy |
|---|---:|---:|---:|---:|---:|
| All | 500 | 0.7044 | 0.7229 | 0.686 | 0.696 |
| <65 tokens | 142 | 0.5376 | 0.5652 | 0.521 | 0.570 |
| 65–255 tokens | 205 | 0.7557 | 0.7751 | 0.722 | 0.732 |
| 256+ tokens | 153 | 0.8295 | 0.8431 | 0.791 | 0.765 |
| cmv | 52 | 0.7189 | 0.7263 | 0.673 | 0.635 |
| eli5 | 51 | 0.7277 | 0.7646 | 0.667 | 0.686 |
| hswag | 45 | 0.5632 | 0.5573 | 0.600 | 0.578 |
| roct | 52 | 0.5636 | 0.5962 | 0.596 | 0.615 |
| sci_gen | 51 | 0.7338 | 0.7446 | 0.686 | 0.725 |
| squad | 51 | 0.7415 | 0.7923 | 0.686 | 0.725 |
| tldr | 50 | 0.6816 | 0.6736 | 0.680 | 0.700 |
| wp | 50 | 0.8256 | 0.8320 | 0.820 | 0.840 |
| xsum | 50 | 0.6704 | 0.7344 | 0.660 | 0.660 |
| yelp | 48 | 0.7569 | 0.7500 | 0.792 | 0.792 |

Paired bootstrap 95% interval for AUROC change (2,000 resamples, seed 42): [0.0020, 0.0345].

Old false positive rate 0.336, false negative rate 0.292.

New false positive rate 0.324, false negative rate 0.284.

## Fit again

`fit.py` needs `train.csv` and `test.csv` of [yaful/MAGE](https://huggingface.co/datasets/yaful/MAGE) as
`depth/data/mage_train.csv` and `depth/data/mage_test.csv`.

```bash
.venv/bin/python depth/fit.py --per_class 3000 --select
.venv/bin/python -m depth.compare depth/weights/gpt2-xl-1000.json depth/weights/gpt2-xl.json
```

3000 texts per class is the size used in the report. Scored texts are cached, so a stopped run continues where it was
and a larger run reuses a smaller one.

The original weights in `weights/gpt2-xl-1000.json` came from a smaller run, `--per_class 500`. On 500 MAGE test texts (250 human, 250 AI, balanced
over domains):

| | AUROC |
|---|---|
| 3 last-layer statistics | 0.660 |
| **+ layer profile (original fit)** | **0.706** (95% interval 0.66 to 0.75), accuracy 0.69 |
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
