# DEPTH

Did a person or a language model write this text?

METU NLP course project by Beyzanur Zeybek, Sarp Kantar and Ahmet Furkan Öztürk. The repository holds our
re-implementations of three published detectors, our own method DEPTH, and a local web app that runs them side by side.

| Folder | Content |
|---|---|
| [`depth/`](depth) | DEPTH, our method: in which layer of a frozen language model is each word settled? |
| [`baselines/sgg-atd/`](baselines/sgg-atd) | SGG-ATD (Gupta & Li, Findings of IJCNLP-AACL 2025) |
| [`baselines/mrange/`](baselines/mrange) | M-RangeDetector (Jiao et al., Findings of ACL 2025) |
| [`baselines/magret/`](baselines/magret) | MAGRET (Huang et al., COLING 2025) and SeqXGPT, its strongest baseline |
| [`baselines/binoculars/`](baselines/binoculars), [`baselines/encoder/`](baselines/encoder) | detectors we compare DEPTH with: Binoculars, Fast-DetectGPT and a fine-tuned DeBERTa |
| [`app/`](app) | the web app, Turkish and English |

## Run the app on a laptop

An Apple M1 with 16 GB of memory is enough. Python 3.11 and [uv](https://docs.astral.sh/uv/) are needed. Everything is
installed into `.venv` inside the repository.

```bash
uv venv .venv --python 3.11 && uv pip install --python .venv/bin/python -r requirements.txt
bash app/download_models.sh          # 17 GB; the files stay out of git
.venv/bin/python app/server.py
```

Then open http://localhost:8000. The first start takes a minute or so while the models load.

DEPTH on GPT-2-XL, SGG-ATD and M-RangeDetector analyse any text you paste. The other detectors need an NVIDIA card or
weights that are not on the web. For the 17 example texts the app has stored results, so every version can be shown on a
laptop too. MAGRET's ELI5 and Yelp versions need the prompt behind a text and have results only for the examples from those
two sets.

A detector whose files are missing is listed with a note and skipped. Single parts:
`bash app/download_models.sh depth`, `... sgg-atd` or `... m-range`.

## Run it on a workstation and look at it from another computer

On the workstation, in this folder:

```bash
app/workstation.sh start             # keeps running after you log out
app/workstation.sh status            # which detectors are ready?
app/workstation.sh stop
```

On the other computer, keep this running and open http://localhost:8000 there:

```bash
ssh -N -L 8000:localhost:8000 <user>@<workstation>
```

The page is served to the workstation itself only, so nobody else on the network can open it. Which cards and port to use is
explained at the top of [app/workstation.sh](app/workstation.sh).

| Detector | Part of `download_models.sh` | Needs | Time per text |
|---|---|---|---|
| DEPTH and zero-shot baselines on GPT-2-XL | `depth`, 7 GB | any computer | seconds |
| SGG-ATD | `sgg-atd`, 7 GB | any computer | seconds |
| M-RangeDetector | `m-range`, 2.5 GB | any computer | seconds |
| M-RangeDetector on Qwen2.5-1.5B or Llama-3.2-3B | `m-range-qwen`, 3 GB; `m-range-3b`, 6.5 GB | any computer | about a minute |
| DEPTH and zero-shot baselines on Llama-2-7B, sentences | `llama2`, 27 GB | NVIDIA card with 11 GB | seconds |
| Binoculars, Fast-DetectGPT with two models | `llama2` | 12 GB on one card or on two | seconds |
| MAGRET | `magret`, 25 GB | NVIDIA card with 11 GB, llama.cpp | 3 minutes |
| SeqXGPT | `seqxgpt`, 60 GB | NVIDIA card with 11 GB | 5 minutes |
| Fine-tuned DeBERTa, combined verdicts | the DeBERTa weights are only on our workstation | any computer; combined verdicts need Binoculars | seconds |

While MAGRET, SeqXGPT or a larger M-Range model works, it has the first card for itself. The other models are loaded again
when it is done.

Cards of the GTX 10 series need an older PyTorch: `torch==2.6.0` from https://download.pytorch.org/whl/cu124 with
`transformers==4.57.6`. The NVIDIA part of the app was tested with these versions only.

Llama models come from copies that need no account. Downloading them means accepting the licences:
[Llama 3.2](baselines/mrange/licenses/Llama-3.2-1B/LICENSE.txt), Llama 2 (`LICENSE.txt` in `depth/models/llama2`).

## Versions

The app offers every version we trained or tested, 145 in nine groups. [app/options.json](app/options.json) has one line per
version. To take one off the page, delete its line or add `"on": false`. `"default": true` marks the version a method starts
with.

A text is called AI above the score that only 5% of human texts exceed, human below the score that only 10% of AI texts
stay under, and "uncertain" in between. Both levels were set on MAGE training and validation texts, separately for every
version ([app/fit_options.py](app/fit_options.py)). For the papers' methods the limit is 0.5.

## Test results

AUROC on 500 human and 500 AI texts of each dataset (FRESH: 429 AI texts), all without line breaks. Bold: the detector was
trained on other texts of that dataset. Texts that were in its training data are left out: 603 of the Ghostbuster and 114 of
the FRESH texts for M-RangeDetector, 16 and 11 for SGG-ATD.

| AUROC | MAGE | FRESH | RAID | DetectRL-X | Ghostbuster |
|---|---|---|---|---|---|
| SGG-ATD | 0.537 | 0.793 | 0.678 | 0.821 | **0.725** |
| M-RangeDetector | 0.674 | 0.962 | 0.798 | 0.994 | **0.994** |
| DEPTH without training, GPT-2-XL | 0.583 | 0.691 | 0.700 | 0.586 | 0.610 |
| DEPTH without training, Llama-2-7B | 0.654 | 0.848 | 0.792 | 0.709 | 0.859 |
| DEPTH, XGBoost on GPT-2-XL (where the app starts) | **0.909** | 0.885 | 0.945 | 0.705 | 0.867 |
| DEPTH, network on Llama-2-7B | **0.961** | 0.989 | **0.972** | **0.973** | 0.988 |
| Binoculars, no training | 0.669 | 0.996 | 0.886 | 0.869 | 0.990 |
| Fine-tuned DeBERTa | **0.969** | 0.992 | **0.986** | **0.999** | 0.966 |
| Binoculars and DeBERTa combined | **0.904** | 0.999 | **0.968** | **0.988** | 0.992 |

The app lists these values for every version. MAGRET and SeqXGPT answer another question, which of four models or a human
wrote a text, and were tested on their own data: [baselines/magret](baselines/magret).

More tables: [DEPTH](depth/README.md) and its [method report](depth/REPORT.md), [error rates](BASELINE_COMPARISON.md) and
[attacks](OUTFOX_COMPARISON.md). They use other texts or samples, so some values differ from those above.

## Add a detector

1. Put the code in `baselines/<name>/` with its own README. Folders called `data/`, `cache/`, `models/` and `logs/` are
   ignored by git; small trained weights can go into `weights/`.
2. In [app/detectors.py](app/detectors.py), write a class with the needed `files`, `load()` and `run(text)`, and add it to
   `DETECTORS`. `SGGATD` in the same file is a short example.
3. Add its versions to [app/options.json](app/options.json), a one-line description to `methods` in
   [app/web/i18n.js](app/web/i18n.js), and extra packages to `requirements.txt`.
4. `.venv/bin/python app/store_results.py --only <detector>` stores its results for the example texts.

## Example texts

Ten texts come from the MAGE test file and from the part of the RAIDAR data that SGG-ATD was not trained on. They were chosen
by topic and length before any detector had seen them. Seven come from the test set of our MAGRET data, with the prompts they
were written from: the first text of 80 to 250 words in a random order of the prompts, without swear words and religious
topics. No text was chosen by its results, so the detectors get some of them wrong.

## Tests

```bash
uv pip install --python .venv/bin/python pytest
.venv/bin/python -m pytest -q tests          # no model files and no graphics card needed, half a minute
```
