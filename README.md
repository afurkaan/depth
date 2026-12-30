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

## Run the app

An Apple M1 with 16 GB of memory is enough. Python 3.11 and [uv](https://docs.astral.sh/uv/) are needed. Everything is
installed into `.venv` inside the repository.

```bash
uv venv .venv --python 3.11 && uv pip install --python .venv/bin/python -r requirements.txt
bash app/download_models.sh          # 23 GB to download; the files stay out of git
.venv/bin/python app/server.py
```

Then open http://localhost:8000. The first start takes a minute or so while the models load. A detector whose files are
missing is listed with a note and skipped. Single parts: `bash app/download_models.sh depth`, `... sgg-atd` or `... m-range`.

| Detector | In the app | Files |
|---|---|---|
| DEPTH | the network `w4_mrd` on Llama-2-7B-chat, our best version (table below) | 15.6 GB |
| SGG-ATD | trained on the three RAIDAR domains together | 7 GB (4.5 GB to download) |
| M-RangeDetector | trained on the three Ghostbuster domains | 2.5 GB |
| MAGRET | stored results for the example texts. It lets four 7B models rewrite a text first, which takes minutes and an NVIDIA card | in the repository |

Llama-2 runs with 4-bit weights. On an NVIDIA card bitsandbytes does that. Everywhere else [depth/nf4.py](depth/nf4.py) packs
the weights once into a file of 4 GB; the download script calls it. A text takes 5 to 10 seconds on an M1. The downloaded
weights (`depth/models/llama2-chat/model-0000*.safetensors`, 13.5 GB) are not needed after that.

A text can be typed, pasted or read from a PDF, Word (.docx) or TXT file ([app/documents.py](app/documents.py)); scanned PDFs
have no text and are refused. Files are not stored. Llama-2 reads 511 tokens at a time, so DEPTH cuts a longer text at sentence
ends into parts of about 460 tokens, at most ten, and gives the mean of their probabilities, weighted by length. This mean was not
tested as a detector of its own. SGG-ATD and M-RangeDetector read the first 512 tokens.

Sentences that resemble AI text are marked by a second network, `loc2_all`, from the same reading. On texts that are partly
AI-written it reaches an AUROC of 0.91 per sentence. It marks about one in ten sentences of human texts too, so one or two marked
sentences in a long text mean little ([method report](depth/REPORT.md), tests 9 and 10).

A probability between 0.45 and 0.55 is shown as "uncertain". [app/depth.json](app/depth.json) holds what turns the score of
DEPTH into a probability, fitted on 2,000 MAGE training texts that the network was not trained on, and the averages of human
and AI texts that the page draws.

Llama models come from copies that need no account. Downloading them means accepting the licences:
[Llama 3.2](baselines/mrange/licenses/Llama-3.2-1B/LICENSE.txt), Llama 2 (`LICENSE.txt` in `depth/models/llama2-chat`).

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
| DEPTH, XGBoost on GPT-2-XL | **0.909** | 0.885 | 0.945 | 0.705 | 0.867 |
| DEPTH, network on Llama-2-7B (in the app) | **0.961** | 0.989 | **0.972** | **0.973** | 0.988 |
| Binoculars, no training | 0.669 | 0.996 | 0.886 | 0.869 | 0.990 |
| Fine-tuned DeBERTa | **0.969** | 0.992 | **0.986** | **0.999** | 0.966 |
| Binoculars and DeBERTa combined | **0.904** | 0.999 | **0.968** | **0.988** | 0.992 |

The values of all versions can be computed from
[depth/results/version_scores.npz](depth/results/version_scores.npz). MAGRET and SeqXGPT answer another question, which of four models or a human
wrote a text, and were tested on their own data: [baselines/magret](baselines/magret).

More tables: [DEPTH](depth/README.md) and its [method report](depth/REPORT.md), [error rates](BASELINE_COMPARISON.md) and
[attacks](OUTFOX_COMPARISON.md). They use other texts or samples, so some values differ from those above.

## Add a detector

1. Put the code in `baselines/<name>/` with its own README. Folders called `data/`, `cache/`, `models/` and `logs/` are
   ignored by git; small trained weights can go into `weights/`.
2. In [app/detectors.py](app/detectors.py), write a class with the needed `files`, `load()` and `run(text)`, and add it to
   `DETECTORS`. `SGGATD` in the same file is a short example.
3. Add a one-line description to `methods` in [app/web/i18n.js](app/web/i18n.js) and extra packages to `requirements.txt`.

## Example texts

The ten texts come from the MAGE test file and from the part of the RAIDAR data that SGG-ATD was not trained on. They were
chosen by topic and length before any detector had seen them, so the detectors get some of them wrong.

## Tests

```bash
uv pip install --python .venv/bin/python pytest
.venv/bin/python -m pytest -q tests          # no model files and no graphics card needed, half a minute
```
