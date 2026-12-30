# MAGRET

Our re-implementation of [MAGRET: Machine-generated Text Detection with Rewritten Texts](https://aclanthology.org/2025.coling-main.557/)
(Huang et al., COLING 2025). The authors have released neither code nor data, so both are rebuilt from the paper.

A language model that gets the same prompt twice writes two similar texts. MAGRET uses this: it takes the prompt behind a
text, lets every candidate model answer it greedily (the *rewritten texts*), and measures how similar the text is to each
answer. The similarities and a fine-tuned BERT decide who wrote the text: a human or one of the models.

## Results

Macro-F1 over five classes (human, Llama-2-7B, WizardLM-2-7B, Qwen2-7B, GLM-4-9B), 1,700 test texts per task, mean of three
seeds. In brackets: the paper's numbers averaged over the same five classes.

| | SQuAD (essay) | ELI5 (answer) | Yelp (review) |
|---|---|---|---|
| **MAGRET** | 0.886 (0.901) | 0.941 (0.940) | **0.951** (0.960) |
| without the semantic module | 0.877 (0.882) | 0.920 (0.923) | 0.890 (0.918) |
| without rewritten texts | 0.699 (0.737) | 0.642 (0.705) | 0.896 (0.920) |
| SeqXGPT, the paper's strongest baseline | **0.899** (0.784) | **0.990** (0.915) | 0.897 (0.925) |

- MAGRET is within 0.015 of the paper on all three tasks, and leaving out either half costs accuracy, as in the paper.
- The paper's ranking is not reproduced: our SeqXGPT beats MAGRET on SQuAD and ELI5. Ours reads the four generator models
  themselves; the paper does not say which models its SeqXGPT read.
- Part of the task is easy by construction. At temperature 0.3, 27 to 57% of the Llama, Qwen and GLM texts of SQuAD and
  Yelp are word for word the greedy text they are compared with. From 0.3 to 0.9 our MAGRET falls from 0.97 to 0.82 on SQuAD.

All tables and both figures: [results/REPORT.md](results/REPORT.md).

## In the app

`weights/` and `models/` hold seed 0 of the three runs (macro-F1 0.888, 0.943 and 0.956).

- **Example texts** have stored results, so they work on every computer.
- **Pasted texts** need all four models: an NVIDIA card with 11 GB, llama.cpp, and `bash app/download_models.sh magret`
  (`seqxgpt` for the SeqXGPT networks). One text takes two to three minutes. The path of `llama-server` is in
  [configs/models.yaml](configs/models.yaml).
- The fine-tuned encoders (`models/encoder-<task>`, 220 MB each) are not in git. `python -m magret.export` makes them.
- MAGRET knows four models and learned from 20 prompts per task. A text of another model, or one written from an unknown
  prompt, is outside what it was built for.

## Run it again

From this folder, with the packages of the repository and those of [requirements.txt](requirements.txt). Generation needs an
NVIDIA card and llama.cpp; every step continues where it stopped.

```bash
python -m magret.download_data      # prompts and human texts (SICO)
python -m magret.run_local          # texts of the four models, about 6 hours on a GTX 1080 Ti
python -m magret.features           # similarity to the rewritten texts
python -m magret.analysis           # tables 1 and 2, figure 2
python -m magret.train              # MAGRET and both ablations, half an hour per task
python -m magret.whitebox           # word surprisals for SeqXGPT, a few hours
python -m magret.seqxgpt
python -m magret.qa && python -m magret.report      # outputs/results/REPORT.md
python -m magret.export             # seed 0 with weights, for the app; add --seqxgpt for SeqXGPT
python -m pytest -q tests           # no GPU; some tests need download_data first
```

| Folder | Content |
|---|---|
| `magret/` | data, prompts and generation; similarity and features; `model`, `train`, `evaluate`; `whitebox`, `seqxgpt`; `rewrite`, `predict`, `predict_seqxgpt` for single texts |
| `configs/` | tasks and splits, generator models, training settings, temperature limits of the cards, the paper's numbers |
| `results/` | report, figures, metrics of every seed, `predictions_*.json`: class probabilities of every test text (seed 0) |
| `weights/` | small heads and SeqXGPT networks |
| `docs/PAPER_NOTES.md` | what the paper says, what it leaves open, and what its numbers imply |

## Choices

| Topic | Paper | Here |
|---|---|---|
| Classes | human and six models | human and four open models. ChatGPT-3.5 and Claude are left out, and with them the paper's table 5 |
| Models | "LLaMA, ChatGLM, Wizard, Qwen" | Llama-2-7b-chat, glm-4-9b-chat, WizardLM-2-7B, Qwen2-7B-Instruct, as Q6_K files in llama.cpp |
| Data | SICO prompts, 20 / 30 / 200 | the same files, 20 / 32 / 100 prompts for training, validation and test |
| Sampling | temperature and top-p from 0.3 to 0.9 | temperature = top-p = 0.3, 0.5, 0.7, 0.9; other samplers off |
| Rewritten texts | greedy answer to the rebuilt prompt | greedy answer to the prompt of the data set, shared by all texts of that prompt |
| Prompts | wording not given | [magret/prompts.py](magret/prompts.py); a continuation is made to start with its 30 given words, like the human text |
| Encoder | "BERT" | `bert-base-uncased`, contrastive loss and classifier, mean pooling |
| Binary scores | mean of the per-model F1 | that, and a true human-or-machine F1 |
| SeqXGPT | original code | same network; every word carries the label of its text and the majority decides |
| Not specified | pooling, loss, learning rates, fusion | [configs/train.yaml](configs/train.yaml), chosen on the validation texts |
