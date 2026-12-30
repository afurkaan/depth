# DEPTH

Some words are settled early in a language model: after a few layers they are already the likely next word. Others are
settled only near the end. DEPTH measures this. A frozen model reads the text once, a pretrained
[tuned lens](https://arxiv.org/abs/2303.08112) turns the state after every layer into a next-word prediction, and so every
word gets one surprisal per layer.

Two models can be read: GPT-2-XL (48 layers, runs on a laptop) and Llama-2-7B-chat (32 layers, runs on
an NVIDIA card with 11 GB or, through `nf4.py`, on an M1 with 16 GB).

## From layers to a score

| | What it uses | Labelled training texts |
|---|---|---|
| **Raw depth**, the zero-shot score | `D(w)`: how deep in the network the surprisal of a word changes, from 0 (first layers) to 1 (last layers). The score of a text is minus the mean of `D(w)` | none |
| **XGBoost** | 142 statistics of layer profile, layer changes, word depth and word surprisal; one classifier each for short, medium and long texts | 6,000, MAGE |
| **Map network**, in the app on Llama-2-7B | the whole table of tokens and layers, with the tokens resized to 96 columns, read by a small 1-D CNN. Values per token and layer: surprisal, log rank, entropy, curvature | 300 to 60,000, MAGE, RAID, DetectRL-X |
| **Token network** | the same table without resizing, read by dilated convolutions | the same |
| **Sentence network** | one value per token, averaged over each sentence: which sentences look like AI text? | texts with a human and an AI part |
| **Logistic regression** | three last-layer statistics and the 49-value layer profile | 1,000 or 6,000, MAGE |

A network that sees only the last layer is the control: the difference to it is what the layers below the output add. The
closest published method is [LensCT](https://neurips.cc/virtual/2026/poster/151027) (Guo et al., NeurIPS 2026), which reads
other values at every layer; the version "LensCT values" gives them to our network.

## Results

500 human and 500 AI texts of each dataset (FRESH: 429 AI texts), all without line breaks. Bold: the dataset was in training.
FRESH was written by eight open models in December 2026; no detector was trained on it.

| AUROC | MAGE | FRESH | RAID | DetectRL-X | Ghostbuster |
|---|---|---|---|---|---|
| Raw depth, GPT-2-XL | 0.583 | 0.691 | 0.700 | 0.586 | 0.610 |
| Raw depth, Llama-2-7B | 0.654 | 0.848 | 0.792 | 0.709 | 0.859 |
| XGBoost, GPT-2-XL | **0.909** | 0.885 | 0.945 | 0.705 | 0.867 |
| Map network, GPT-2-XL | **0.930** | 0.840 | 0.912 | 0.649 | 0.889 |
| – last layer only | **0.884** | 0.788 | 0.900 | 0.473 | 0.782 |
| Mean of XGBoost and map network, GPT-2-XL | **0.943** | 0.876 | 0.942 | 0.690 | 0.903 |
| Map network, Llama-2-7B, 30,000 MAGE texts | **0.955** | 0.943 | 0.954 | 0.724 | 0.962 |
| – last layer only | **0.886** | 0.858 | 0.896 | 0.605 | 0.883 |
| Map network, Llama-2-7B, MAGE + RAID + DetectRL-X | **0.961** | 0.989 | **0.972** | **0.973** | 0.988 |
| Token network, the same texts | **0.949** | 0.989 | **0.978** | **0.974** | 0.981 |
| – last layer only | **0.907** | 0.957 | **0.950** | **0.913** | 0.938 |
| Binoculars | 0.669 | 0.996 | 0.886 | 0.869 | 0.990 |
| DeBERTa, MAGE + RAID + DetectRL-X | **0.969** | 0.992 | **0.986** | **0.999** | 0.966 |

- Raw depth alone is weak. On Llama-2-7B it carries over better than on GPT-2-XL.
- The layers below the output help: the networks that read all layers beat their last-layer controls on every dataset.
- Trained on three datasets, DEPTH on Llama-2-7B comes close to a fine-tuned DeBERTa and to Binoculars, also on the two
  datasets it never saw (FRESH, Ghostbuster).
- Known limits of that network: it breaks when AI text is paraphrased (MAGE paraphrases: AUROC 0.59, Binoculars 0.73); 23 to
  41% of the essays by learners of English score higher than 95% of the other human texts; below about 64 tokens it detects
  little.

The scores of all versions are in [results/version_scores.npz](results/version_scores.npz). The app runs the network `w4_mrd`. More experiments with the XGBoost classifier:
[twelve classifiers compared](EXPERIMENTS.md), [features, seeds, paired tests and calibration](PAPER_RESULTS.md). How the
method was developed, with every test and what failed: [method report](REPORT.md).

## Files

| File | Content |
|---|---|
| `scorer.py` | reads a text at every layer: surprisal, word depth, raw depth, layer profile. `DepthReader.stream` hands out each layer while the model runs |
| `zeroshot.py` | all scores that need no training, also log-likelihood, Fast-DetectGPT, ... from the last layer |
| `networks.py`, `weights/networks/` | the small networks, 74 trained runs of five seeds each (55 MB). Two of them, `r_l3g_*`, were trained on Llama-3.1-8B, which the app cannot read |
| `nf4.py` | Llama-2 with 4-bit weights on computers without an NVIDIA card |
| `features.py`, `trees.py`, `weights/trees.npz` | the XGBoost classifiers. `trees.npz` holds the same trees as `weights/depth-*.ubj` as plain arrays, so they run without XGBoost |
| `weights/gpt2-xl.json`, `gpt2-xl-1000.json` | the logistic classifiers |
| `fit.py`, `experiment.py`, `export.py`, `ghostbuster.py`, `paper.py` | training and tests of the XGBoost and logistic classifiers |
| `import_networks.py` | packs trained networks for the app. They were trained with the code of our experiments, which is not in this repository |
| `results/version_scores.npz` | the score of every version on every test text |

## The XGBoost classifiers

They were chosen among twelve candidates by cross-validation on the MAGE training texts. MAGE test: AUROC 0.892, accuracy
0.804; short texts remain difficult (accuracy 0.620). On Ghostbuster, accuracy rose from 0.830 to 0.905 compared with
logistic regression. Of its 1,199 texts, 1,141 had at least 256 scored tokens. In the 58 shorter ones accuracy fell from
0.707 to 0.621. A neural network with the same features had a slightly higher Ghostbuster AUROC (0.972 against 0.968); the
app keeps the winner of the cross-validation, so that no choice was made on test data.

Rebuild them from the repository root after the MAGE fit below, with the same data and seed. This needs
`pip install xgboost` (`xgboost-cpu` on Linux). Use a clean cache if the source files change.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
.venv/bin/python -m depth.experiment select
.venv/bin/python -m depth.experiment mage_test
.venv/bin/python -m depth.export
.venv/bin/python -m depth.ghostbuster
.venv/bin/python -m depth.experiment ghostbuster_test
.venv/bin/python -m depth.report > depth/EXPERIMENTS.md
```

## The logistic classifiers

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
| Minimum | 10 scored words for raw depth and XGBoost, 20 scored tokens for the networks |
| First word | the networks and all zero-shot scores read the text after a start token, so its first word has a context too; XGBoost and logistic regression read it without one, as in their training |
| Precision | GPT-2-XL: fp16 on GPU; against fp32 on CPU the features differ by at most 0.0013 on a test sentence. Llama-2-7B: 4-bit weights, fp32 arithmetic |
| Reference sample | balanced over class and the ten MAGE domains, texts under 20 words left out |
