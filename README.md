# DEPTH

Did a person or a language model write this text?

METU NLP course project by Beyzanur Zeybek, Sarp Kantar and Ahmet Furkan Öztürk. The repository holds our
re-implementations of three published detectors, our own method DEPTH, and a local web app that runs them side by side.

| Folder | Content | Status |
|---|---|---|
| [`depth/`](depth) | DEPTH, our method: follows the prediction of every word through the 48 layers of GPT-2-XL | runs in the app |
| [`baselines/sgg-atd/`](baselines/sgg-atd) | SGG-ATD (Gupta & Li, Findings of IJCNLP-AACL 2025) | runs in the app |
| [`baselines/mrange/`](baselines/mrange) | M-RangeDetector (Jiao et al., Findings of ACL 2025) | runs in the app |
| `baselines/magret/` | MAGRET (Huang et al., COLING 2025) | to be added |
| [`app/`](app) | web app, Turkish and English | |

## Run the app

Python 3.11 and [uv](https://docs.astral.sh/uv/) are needed. Everything is installed into `.venv` inside the repository.

```bash
uv venv .venv --python 3.11 && uv pip install --python .venv/bin/python -r requirements.txt
```

For M-Range, request access to [Llama 3.2 1B](https://huggingface.co/meta-llama/Llama-3.2-1B)
and sign in with `.venv/bin/hf auth login`. The app uses the English Ghostbuster
`indomain_all` checkpoint and the first 512 tokens. No dataset extraction or training is required.
Use the app environment above, without installing the baseline's separate training requirements.
To reuse an existing snapshot, link its directory to
`baselines/mrange/data/models/Llama-3.2-1B` before downloading.

Get the model files (about 7 GB for DEPTH, 7 GB for SGG-ATD, 2.5 GB for M-Range; they stay out of git):

```bash
bash app/download_models.sh
```

```bash
.venv/bin/python app/server.py
```

Then open http://localhost:8000. The first start takes a minute or so while the models load. A detector whose files are
missing is listed with a note and skipped, so the app also runs with only one of the downloads
(`bash app/download_models.sh depth` or `... sgg-atd` or `bash app/download_models.sh m-range`).

On an Apple M1 with 16 GB of memory, DEPTH reads a text of about 200 tokens in a few seconds. CUDA is used when available.

## Add a detector to the app

1. Put the code in `baselines/<name>/` with its own README. Folders called `data/`, `cache/`, `models/` and `logs/` are
   ignored by git; small trained weights can go into `weights/`.
2. In [`app/detectors.py`](app/detectors.py), fill in the class that is already there (`MAGRET`):
   remove `planned`, list the needed `files`, and write `load()` and `run(text)`. `SGGATD` in the same file is a short example.
   `run` must end with `{"type": "result", "p_ai": <probability between 0 and 1>}`.
3. Add extra packages to `requirements.txt`.

The page picks it up without further changes. Its one-line description is in [`app/web/i18n.js`](app/web/i18n.js) under `methods`.

## Examples in the app

The ten example texts come from the MAGE test file and from the part of the RAIDAR data that SGG-ATD was not trained on.
They were chosen by topic and length before any detector had seen them, so the detectors get some of them wrong.
