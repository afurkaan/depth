# MAGRET — working notes on the paper

Huang, Cao, Luo, Guan, Liu. *MAGRET: Machine-generated Text Detection with Rewritten Texts.*
COLING 2025, pp. 8336–8346, [ACL Anthology](https://aclanthology.org/2025.coling-main.557/).

No official code or dataset ("MAGRET-Bench") has been released (searched 2026-11-25). Everything
below marked **[A]** is an assumption we had to make because the paper does not specify it.

## 1. What the paper claims

- Texts sampled from the same LLM under different temperature / top-p stay *semantically and
  statistically* closer to that LLM's own **greedy** output for the same prompt than to other
  LLMs' greedy outputs. Human text is less similar to every model's greedy output.
- So a detector can (a) rebuild the prompt behind a text, (b) ask every candidate LLM for a greedy
  "rewritten text", and (c) classify the text's source from its similarity to each rewrite.
- Works for black-box (API-only) models because only generated text is needed, no logits.
- Tasks: binary (human vs machine), multiclass source tracing (human + 6 LLMs), and OOD
  (closed-source models traced using rewrites from open-source models only).

## 2. Problem setup (Sec. 3)

- Candidate list `M = {m_1..m_n}`; a text `T` is human or from some `m_i`.
- `T_{m,Parm}`: text from model `m` with `Parm = (temperature, top_p)`; `T_{m,greedy}`: greedy.
- Top-k is not studied (ChatGPT API has no top-k).
- Sampling grid: temperature × top-p ∈ {0.3, 0.5, 0.7, 0.9}² → 16 combinations.
- Prompt-debiased Jaccard: `J'(A,B) = J(A − P, B − P)` — remove prompt vocabulary `P` from both
  word sets before computing `|A∩B| / |A∪B|`.

Motivating analysis (ChatGPT, 1-gram Jaccard):

Table 1 — relative similarity of sampled text to *own* greedy vs. mean over *other* models' greedy
(rows top-p, cols temperature). All > 1, decreasing with randomness.

| top-p \ temp | 0.3 | 0.5 | 0.7 | 0.9 |
|---|---|---|---|---|
| 0.3 | 5.15 | 5.31 | 5.01 | 5.28 |
| 0.5 | 5.35 | 4.88 | 4.53 | 4.29 |
| 0.7 | 4.45 | 3.89 | 4.32 | 3.97 |
| 0.9 | 4.89 | 3.72 | 3.24 | 3.31 |

Table 2 — "normalized" human-vs-model similarity relative to mean cross-model similarity. All ≈ 0.6
(< 1), flat across parameters. (Caption says normalized Jaccard, body text says "Cohen's d";
the values only make sense as a ratio. **[A]** We treat it as a ratio.)

| top-p \ temp | 0.3 | 0.5 | 0.7 | 0.9 |
|---|---|---|---|---|
| 0.3 | 0.60 | 0.60 | 0.59 | 0.60 |
| 0.5 | 0.59 | 0.61 | 0.61 | 0.61 |
| 0.7 | 0.62 | 0.63 | 0.63 | 0.63 |
| 0.9 | 0.61 | 0.59 | 0.59 | 0.63 |

Figure 2 — Cohen's d per similarity metric (1-gram, 2-gram Jaccard, BLEU, ROUGE-L, cosine,
Levenshtein) and per model, measuring how well "similarity to own greedy" separates from
"similarity to other models' greedy". 1-gram, ROUGE-L and Levenshtein are the strongest.
Read off the plot: values mostly 1–4, ChatGPT highest (Levenshtein ≈ 7).

## 3. Method (Sec. 4)

Pipeline (Fig. 1): text → rebuild prompt → greedy rewrite from every model in `M` → semantic BERT
encoder + statistical similarities → linear classification layer → {Human, ChatGPT, Claude, Llama,
ChatGLM, ...}.

### 3.1 Semantic analysis (4.1)

- Fine-tune a BERT encoder with contrastive learning.
  - Positive pair: (`T_{m,Para}`, `T_{m,greedy}`) — same model.
  - Negative pair: (`T_{m,Para}`, `T_{M,greedy}`), `M ≠ m`.
  - Negative pair: (human text, every greedy text).
- This encoder alone "already has the ability to predict the source of the text" with no extra data
  at inference → this is the **w/o ReT** ablation and the cheapest baseline.
- The encoder is also used to compute cosine similarity between the text and each rewrite.
- Not specified: BERT checkpoint, loss form, temperature/margin, pooling, lr, batch size. **[A]**

### 3.2 Rewritten texts (4.2)

- Request greedy rewrites `T' = {T'_{m_1,greedy}, …, T'_{m_n,greedy}}` using the rebuilt prompt `P`.
- Prompt reconstruction per scenario:
  1. Q&A: use the question as the prompt.
  2. Academic writing: cut off part of the text and ask for a continuation.
  3. Clear topic / short text: have an LLM summarise the text, then generate from the summary.
  4. General fallback: ask the model to "embellish and rewrite" the text.
- "Rewritten text" always means *greedy* output.
- Similarities between text and each rewrite: 1-gram, 2-gram Jaccard, BLEU, ROUGE-L, cosine,
  Levenshtein (+ cosine between BERT encodings). Fed to a fully connected layer.

### 3.3 Classifier / training (Sec. 5 "Implementation Details")

- Two modules, "semantic prediction" and "statistical prediction", each trained 100 epochs, best
  weights picked on the validation set; then 50 more epochs "to integrate the prediction results"
  (late fusion). **[A]** on the exact fusion architecture.
- Binary results come from collapsing the multiclass output.
- Metric: per-class F1 and Macro-F1.

## 4. Data — "MAGRET-Bench" (Sec. 5)

- Source: datasets published with SICO (Lu et al. 2023, `ColinLu50/Evade-GPT-Detector`), same
  prompts. Three tasks:

  | Task | Dataset | Prompt | How AI text is produced |
  |---|---|---|---|
  | Writing (academic essay) | SQuAD | first 30 words of the human paragraph | model continues it |
  | QA | ELI5 | the question | model answers |
  | Review | Yelp | LLM-made summary of the human review (object, key words, sentiment) | model writes a review from the summary |

  (Paper says "first 30 characters"; the SICO data is 30 *words* — verified.)
- Splits: "20 training, 30 validation, 200 test" → SICO's `incontext.tsv` (20), `eval.tsv`
  (**32**, not 30), `test.tsv` (200). Deliberately tiny training set.
- Generators: ChatGPT-3.5 and Claude via API; LLaMA (7B), ChatGLM (9B), Wizard (7B), Qwen (7B)
  locally, one per GPU behind a Flask service. Exact checkpoints/API versions not given. **[A]**
  Fig. 1 labels the Llama model "llama2-chat".
- Greedy: `do_sample=False, temperature=1e-10, top_p=1`. Sampled: temperature and top-p in
  0.3–0.9. Max generated tokens: 1000.
- Baseline: SeqXGPT (Wang et al. 2023), trained 100 epochs. White-box features come from the four
  open-source models; ChatGPT/Claude are OOD for it.
- Ablations: **w/o ReT** (no rewritten texts → semantic encoder only), **w/o Sem** (no semantic
  encoder → statistical similarities only).

## 5. Target numbers

### Table 3 — multiclass F1

| Dataset | Model | Human | ChatGPT | Claude | LLaMA | Wizard | Qwen | GLM | Macro |
|---|---|---|---|---|---|---|---|---|---|
| SQuAD | SeqXGPT | 0.346 | 0.829 | 0.786 | 0.990 | 0.998 | 0.857 | 0.730 | 0.791 |
| SQuAD | MAGRET | 0.822 | 0.956 | 0.980 | 0.941 | 0.970 | 0.885 | 0.888 | 0.920 |
| SQuAD | w/o Sem | 0.796 | 0.944 | 0.976 | 0.921 | 0.954 | 0.864 | 0.876 | 0.905 |
| SQuAD | w/o ReT | 0.787 | 0.886 | 0.710 | 0.829 | 0.941 | 0.578 | 0.550 | 0.754 |
| ELI5 | SeqXGPT | 0.597 | 0.865 | 0.933 | 0.999 | 0.998 | 0.993 | 0.988 | 0.911 |
| ELI5 | MAGRET | 0.949 | 0.987 | 0.993 | 0.971 | 0.945 | 0.915 | 0.921 | 0.954 |
| ELI5 | w/o Sem | 0.933 | 0.982 | 0.993 | 0.952 | 0.937 | 0.892 | 0.900 | 0.941 |
| ELI5 | w/o ReT | 0.872 | 0.902 | 0.904 | 0.905 | 0.568 | 0.611 | 0.567 | 0.761 |
| Yelp | SeqXGPT | 0.678 | 0.949 | 0.935 | 0.997 | 0.994 | 0.974 | 0.981 | 0.930 |
| Yelp | MAGRET | 0.952 | 0.992 | 0.978 | 0.978 | 0.969 | 0.954 | 0.948 | 0.967 |
| Yelp | w/o Sem | 0.940 | 0.989 | 0.971 | 0.964 | 0.920 | 0.896 | 0.872 | 0.936 |
| Yelp | w/o ReT | 0.933 | 0.974 | 0.916 | 0.954 | 0.914 | 0.871 | 0.928 | 0.927 |

### Table 4 — binary F1

| Dataset | Model | Human | Machine | Macro |
|---|---|---|---|---|
| SQuAD | SeqXGPT | 0.489 | 0.976 | 0.732 |
| SQuAD | MAGRET | 0.822 | 0.937 | 0.880 |
| SQuAD | w/o Sem | 0.796 | 0.922 | 0.859 |
| SQuAD | w/o ReT | 0.787 | 0.749 | 0.768 |
| ELI5 | SeqXGPT | 0.694 | 0.996 | 0.845 |
| ELI5 | MAGRET | 0.949 | 0.955 | 0.952 |
| ELI5 | w/o Sem | 0.933 | 0.943 | 0.938 |
| ELI5 | w/o ReT | 0.872 | 0.743 | 0.808 |
| Yelp | SeqXGPT | 0.678 | 0.989 | 0.833 |
| Yelp | MAGRET | 0.952 | 0.970 | 0.961 |
| Yelp | w/o Sem | 0.940 | 0.935 | 0.938 |
| Yelp | w/o ReT | 0.933 | 0.926 | 0.930 |

### Table 5 — OOD (rewrites from open-source models only)

| Dataset | Model | Human | ChatGPT | Claude | Macro |
|---|---|---|---|---|---|
| SQuAD | SeqXGPT | 0.346 | 0.829 | 0.786 | 0.654 |
| SQuAD | MAGRET | 0.862 | 0.893 | 0.803 | 0.853 |
| ELI5 | SeqXGPT | 0.597 | 0.865 | 0.933 | 0.798 |
| ELI5 | MAGRET | 0.887 | 0.895 | 0.945 | 0.909 |
| Yelp | SeqXGPT | 0.678 | 0.949 | 0.935 | 0.854 |
| Yelp | MAGRET | 0.895 | 0.966 | 0.957 | 0.939 |

### Figure 3 — multiclass F1 vs sampling parameter (0.3, 0.5, 0.7, 0.9)

Read off the plots (approximate):
- SQuAD: MAGRET 0.93 → 0.90; w/o Sem 0.92 → 0.88; SeqXGPT and w/o ReT flat ≈ 0.75.
- ELI5: MAGRET 0.96 → 0.94; w/o Sem 0.95 → 0.93; SeqXGPT ≈ 0.82–0.83; w/o ReT ≈ 0.76.
- Yelp: MAGRET 0.97 → 0.95; w/o Sem 0.94 → 0.92; w/o ReT ≈ 0.92–0.93; SeqXGPT ≈ 0.83–0.84.
- Trend: methods using rewrites degrade slowly as randomness grows; w/o ReT is flat.

## 6. Worked out from the numbers (not stated in the paper)

1. **Table 4's MAGRET rows are not a re-scored binary task.** "Human" is copied from Table 3 and
   "Machine" is exactly the *mean of the six per-model F1s* in Table 3:
   SQuAD (0.956+0.980+0.941+0.970+0.885+0.888)/6 = 0.937; ELI5 → 0.955; Yelp → 0.970; the two
   ablations check out too (0.922, 0.749). "Macro" is the mean of those two numbers.
   A true collapsed-binary F1 will differ, so we report both.
2. **Table 5's SeqXGPT rows are copied from Table 3** (Human/ChatGPT/Claude columns); only the
   macro average is recomputed over three columns. MAGRET's OOD row is a separately trained model
   (Human F1 differs from Table 3).
3. **SeqXGPT's Table 4 rows are a real binary run**, and the human/machine F1 pairs imply a
   machine:human ratio of roughly ≤ 45:1 on SQuAD and ≥ 52:1 on ELI5 — i.e. the class balance of
   the benchmark is not one clean number across tasks (neither 6×4 = 24 nor 6×16 = 96 machine
   texts per human text fits all three). The exact sampled-parameter set per text is therefore
   unknown. **[A]**
4. For all three tasks the rebuilt prompt is the *dataset prompt*, shared by the human text and
   every machine text of a sample. So the "rewritten texts" of a sample are simply the six greedy
   generations for its prompt, computed once and reused for every text of that sample. **[A]**
   (Strictly re-deriving the prompt from each individual text — e.g. re-summarising every Yelp
   review — is not what a 20/32/200-sample budget suggests, and would cost ~100× more.)
5. Consequence of 4: a greedy text is never a test input (it would match its own rewrite exactly).
   Test inputs are human texts and *sampled* machine texts.

## 7. Upstream material inspected

- SICO data (`ColinLu50/Evade-GPT-Detector` @ `dea5635`): `datasets/{squad,eli5,yelp}/{incontext,eval,test}.tsv`,
  columns `prompt, human, ai` (+ `sentiment label` for Yelp). 20 / 32 / 200 rows each.
  Human texts: median ≈ 85–135 words, max ≈ 540. SICO's own `ai` column is `gpt-3.5-turbo-0301`.
  SQuAD prompts are exactly 30 words and the SICO AI text starts with the prompt (200/200).
  The repo has no licence file.
- SeqXGPT (`Jihuai-wpy/SeqXGPT` @ `da2f264`, Apache-2.0): word-aligned per-token log-probs from
  several white-box LMs → CNN → self-attention → linear; document label by majority vote.
