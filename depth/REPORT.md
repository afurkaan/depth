# DEPTH: how early is the next word resolved?

Method report and implementation plan. METU course project, Fall 2026. Written 2026-12-01; extended the same day with the large datasets, the comparison baselines and the run queue (sections 6.6, 7.7 and 10). Results were added to section 10 as they arrived, last on 2026-12-29; the first paragraph of section 1 gives the state on that day. On 2026-12-30 the zero-shot score was changed from the depth residual to raw depth (last dated block of section 10).

> **About this copy.** This is the working report behind DEPTH, including what failed. It was written next to the code of our
> experiments, which is not in this repository: paths such as `detect/`, `scripts/`, `reports/` and `outputs/`, and the commands in
> section 10, refer to that code. "The demo", "the page" and "the product" mean an earlier demo of ours, not the app in
> [`app/`](../app). For the method and the numbers of the app, read [README.md](README.md) first; its test
> sets are samples of the larger ones used here, so the values differ slightly.

The team chose DEPTH from the three methods in the team's method and dataset proposal. This report fixes the method in detail, records what is already built and tested, and lays out the steps and decision points that follow.

**Labels.** **[estimate]** marks a number I derived. **[inference]** marks a conclusion of mine that no source states. **[checked]** marks something I verified on this machine on 2026-12-01, on CPU; in the dated blocks of section 10 it marks results of runs on this machine and a compute cluster. Sections 1 to 9 are the plan of 1 December. They are kept as written, apart from the first paragraph of section 1, the note in section 4 and the change of 30 December: the zero-shot score is raw depth. The passages it touches (sections 1, 2, 3.3, 3.4, 5, 7.3, 7.5, 7.6 and 9) say what the plan had instead.

## 1. Summary

**State on 29 December 2026, with the zero-shot score as changed on 30 December.** Everything below this paragraph in sections 1 to 9 is the plan of 1 December, with raw depth as the score. All runs are done; the numbers are in section 10 (the block "Run of 28 to 29 December 2026" has a table of the twenty-three tests, each fixed with its pass condition before its numbers existed: 10 passed, 12 failed, 1 found no difference).

- **The zero-shot score is raw depth, and it is weak.** It is minus the mean depth of a text's words, with no training and no reference texts. AUROC on the four large datasets: 0.60 to 0.69 with GPT-2-XL, 0.66 to 0.87 with Llama-2-7B-chat. Much of that is likelihood: over twelve test sets it averages 0.696, plain log-likelihood of the same model 0.751.
- **Taking likelihood out leaves no zero-shot detector.** The depth residual, the score of the original plan, averages 0.501 on the same twelve sets, and the centred version that is free of likelihood is at chance (AUROC 0.44 to 0.54 on the four datasets, 0.41 on FRESH; test 3). "Machine text is settled earlier", as one number per text without training, does not hold.
- **A small trained network on the token-by-layer map does detect, and the layers below the output are why.** Trained on MAGE, RAID and DetectRL-X it reaches 0.96 to 0.99 AUROC on five test sets, two of them from data it never saw (Ghostbuster, and FRESH, written on 28 December by eight current open models). Against the strongest final-layer control of the project the lower layers add 0.03 to 0.06 AUROC on five of five sets (test 17). The effect holds with three proxy models and two lenses (tests 7, 8 and 22; on FRESH with each of the three), for 51 of 53 writer models, and without the proxy's own model family (test 19); it is largest for writers the final layer finds hard.
- **It needs fewer labelled texts than a fine-tuned encoder to carry over.** Both trained on the same 300 to 30,000 MAGE texts, mean AUROC on the four other sets: 0.82 to 0.90 for the map network, 0.74 to 0.82 for the encoder.
- **It is not the product's verdict.** The demo's verdict is the mean of an encoder trained on three datasets and Binoculars (`eb2_mean`), chosen on FRESH by a rule fixed in advance: 0.999 there, 6 to 8 % of native human texts flagged at the "possibly" level on five sets. Trained DEPTH is shown next to it, ranked among human texts of the same length, with a per-sentence view from a network that marks which tokens are machine-written (token AUROC 0.90 with all layers, 0.78 with the final layer; test 9).
- **Limits that are measured.** Trained DEPTH breaks under paraphrase and heavy edits (Binoculars is the robust member), its score depends on the length of the text, and it flags learner English. The verdict rates 41 % of 91 TOEFL essays "possibly" or above (12 % "likely"), which is a property of its two members and not of the calibration; it finds 57 % of texts that are half machine-written and 17 % of those with under a third. In the first 32 tokens of a text the page's network detects nothing and in the first 64 little (AUROC about 0.5, and 0.54 to 0.73). The verdict is for whole texts: it rates the first 35 to 110 words of a long human text "possibly" or above 12 to 27 % of the time (whole: 6 %), and the page says so for short input. Which verdict the product should use, given the learner-essay rate, is an open decision; the measured choices include trained DEPTH as a second opinion for the "possibly" level (13 % of the TOEFL essays, 2 to 4 % of native human texts, 56 to 99 % of machine texts found; test 21 failed on one set).

DEPTH reads a text with a frozen language model and asks, for every word, in which layer the model settles on that word as the next one. The hypothesis is that machine-written words are settled in shallower layers than human-written words that are equally predictable in the end. The zero-shot score is the mean depth of a text's words, with the sign turned so that higher means machine (raw depth). The plan of 1 December also subtracted the depth that a word's final probability already explains; that residual is now a variant (section 3.4).

- **Status.** Everything needed to run the experiments exists and passes its tests on CPU (74 tests in the repository, 37 of them from the MAGRET reproduction). All five datasets are on disk and converted to one format, every model and lens is in the local cache, and one script runs all stages in order (section 10). A rehearsal of the command chain with the real model on CPU ran through. No GPU job has been started; nothing that needs a GPU (4-bit loading, speed, memory) has been tried yet.
- **Next.** `scripts/run_detect_all.sh`, once GPU 1 is free. It starts with a 200-text check, then the pilot and its go or no-go verdict (section 7.3), then the large datasets and the baselines: about 2.8 days of GPU time in total [estimate], of which the pilot is 4.6 hours.
- **Main risk.** Depth may add nothing beyond the final-layer probability. The pilot is built to find that out before the large datasets are touched.

## 2. Idea and hypothesis

A causal language model with L layers builds its next-word prediction step by step. A *lens* turns the intermediate state after each layer into a prediction, so we can ask what the model would have said had it stopped there.

Two words can end with the same final probability and still be reached very differently. The numbers below are invented to show the idea.

| Context → actual next word | Layer 4 | Layer 16 | Layer 30 | Final layer |
|---|---|---|---|---|
| "Thank you very" → "much" | P = 0.40 | 0.90 | 0.94 | 0.95 |
| "The capital of Australia is" → "Canberra" | 0.001 | 0.05 | 0.60 | 0.90 |

The first word is settled early, the second late. A detector that looks only at the final layer sees two easy words. DEPTH sees the difference.

**Hypothesis.** A machine-written word is, by construction, a continuation that a language model reached. Such words should be settled earlier than human-written words of the same final probability.

**What raw depth measures, and what it does not.** Easy words are settled early anyway. Raw depth therefore mixes two things: how predictable the words are at the end, which existing detectors already use, and how early the model gets there. It does not test the hypothesis on its own, because the hypothesis is about words of the same final probability. The plan of 1 December subtracted the depth that is normal for a word of that final probability, measured on human text only, to keep the second part alone. That residual did not detect (section 10), so it is no longer the score. Whether the layers below the output add anything is answered by comparing a trained network with its final-layer control, not by the zero-shot score.

## 3. Formal definition

### 3.1 Readouts

Let the proxy have L layers. For a text with tokens x_1 … x_n, one forward pass gives hidden states h_0 (embedding output) to h_L at every position. Readout l at position t is a distribution over the next token:

```
logit lens    p_l = softmax( W_U · norm(h_l) )
tuned lens    p_l = softmax( W_U · norm(h_l + A_l h_l + b_l) )      l < L
final         p_L = the model's own output
```

`norm` is the model's final layer norm, `W_U` its output embedding, and (A_l, b_l) the published tuned-lens map of layer l ([Belrose et al., arXiv 2303.08112](https://arxiv.org/abs/2303.08112)). The tuned lens is the default and the logit lens is an ablation.

From each readout we keep two numbers per position: the surprisal `s_l = −log p_l(x_{t+1})` in nats, and the rank of the actual next token.

### 3.2 Depth of a word

The unit is the whitespace-delimited word. A word's surprisal at readout l is the sum over its tokens, and its rank is the worst rank among its tokens.

```
resolution depth    D(w) = Σ_i v_i · |s_i(w) − s_{i−1}(w)|  /  Σ_i |s_i(w) − s_{i−1}(w)|,    v_i = (i − ½) / L,   i = 1..L
stable top-k depth  d_k(w) = (first layer from which w stays within the top k) / L,    k = 1 and 10
```

- D is the centre, in relative depth, of where the surprisal changes. It lies between 0 and 1 and equals 0.5 when the change is spread evenly. The definition is that of [Riccio and Maturo (arXiv 2611.25970)](https://arxiv.org/abs/2611.25970), who use it to predict human reading times.
- d_k is defined only for words that the final layer has within the top k.
- A word whose surprisal moves by less than 0.001 nats in total gets no depth.

### 3.3 Text score: raw depth

```
score  = − mean_w D(w)            higher = machine          (`depth_raw` in the code and the tables)
```

- It needs one pass of the proxy with its lens, and no training, no labels and no reference texts.
- **The orientation is fixed in advance:** every score in the code is "higher = machine". If the pilot gives an AUROC below 0.5, that is a finding and the sign is not flipped.
- A text with fewer than 10 scored words gets no score and is counted as unscored.

### 3.4 Variants reported next to raw depth

**The depth residual** was the score of the plan of 1 December and stayed the headline until 30 December. The pilot gate (section 7.3) and most tables of section 10 were built around it.

```
f(s)            = mean depth of human reference words whose final surprisal s_L falls in the same bin as s   (20 quantile bins)
R(w)            = D(w) − f(s_L(w))
residual score  = − mean_w R(w)            higher = machine          (`depth_resid`)
```

f is fitted on human text only, and never on a text it is applied to (section 7.2).

| Score | What changes | Why it is there |
|---|---|---|
| `depth_resid` | the depth that a word's final surprisal explains is subtracted | asks what depth says beyond the final-layer probability |
| `depth_resid_t` | mean residual divided by its standard error | controls the length dependence of a mean |
| `depth_ros` | ratio of sums over the text | words with tiny total change no longer get full weight |
| `depth_drop0_*` | readout 0 left out | the embedding readout can move by tens of nats (section 5) |
| `depth_dec_*` | only layers that lower the surprisal | ignores layers that make the word less likely |
| `depth_tok_*` | tokens as units | checks the choice of the word as unit |
| `depth_top1`, `depth_top10` | stable top-k depth | a rank-based view, independent of surprisal magnitudes |
| `profile_lr` | logistic regression on the mean surprisal of each layer (49 numbers) | the trained-feature fallback |

## 4. Related work and novelty

**The measure exists; its use for detection does not, as far as I could find.**

- **Depth measures outside detection.**
  - ["How Do LLMs Use Their Depth?" (Gupta et al., arXiv 2510.18871)](https://arxiv.org/abs/2510.18871) finds with the tuned lens that function words reach rank 1 around layer 5 and content words around layer 20 in its case study.
  - Riccio and Maturo define D and show it adds predictive value for reading times beyond final-layer surprisal: 0.26 millinats per word, 95 % CI 0.10 to 0.40. The effect is real but small.
  - Neither paper mentions machine-generated text.
- **Detectors that use layers differently.**
  - [Text Fluoroscopy (EMNLP 2024)](https://aclanthology.org/2024.emnlp-main.885) picks one layer per text and trains an MLP on its hidden state.
  - [SV-Detect (arXiv 2606.07313)](https://arxiv.org/abs/2606.07313) trains a classifier on per-layer steering-vector projections.
  - [Linear Probing (arXiv 2608.24780)](https://arxiv.org/abs/2608.24780) and [RepreGuard (TACL 2025)](https://arxiv.org/abs/2508.13152) probe hidden-state geometry.
  - [M-RangeDetector (Findings of ACL 2025)](https://aclanthology.org/2025.findings-acl.469/) trains an attention head on the last layer only.
  - None uses a per-token or per-word depth of prediction.
- **Limits of the check.** The novelty statement rests on targeted searches and on abstracts for SV-Detect and Text Fluoroscopy. Treat "unpublished" as probable, not proven.
- **Added 2026-12-26: a published neighbour.** [LensCT (Guo et al., NeurIPS 2026)](https://neurips.cc/virtual/2026/poster/151027) reads every layer of a frozen LLM with the logit lens and trains a ResNet-18 on the resulting map (current token, next token, token two steps ahead × layers × positions) to tell four levels of AI involvement. So training a network on a per-token, per-layer lens map is published. What remains ours: the zero-shot depth statistics and their negative result, the tuned lens with rank, entropy and centred-probability channels (ahead of LensCT's three channels in our setting, section 10), the final-layer control as a direct test of "do the layers matter", binary detection across four public benchmarks, and the layer-contrast scores of 2026-12-29. Only LensCT's slides and conference page were read.

**Two facts from these sources shape the design.**

- Riccio and Maturo call the released tuned lenses "severely undertrained", and note that with the logit lens the effect in GPT-2 comes mostly from the first step, because tied embeddings make the first readout assign tens of nats to the next word. Hence the logit-lens ablation and the `drop0` variant.
- Function words are settled much earlier than content words. A different mix of word classes in machine text could therefore imitate the effect. The per-class breakdown in section 7.5 controls for this.

## 5. Design decisions and pitfalls

Each row is a way the result could be wrong or misleading, and what the implementation does about it.

| Pitfall | Decision |
|---|---|
| The `tuned-lens` package needs `datasets`, `torchdata` and `wandb` | The checkpoint is read directly: `params.pt` holds L `Linear(d, d)` layers with keys `<l>.weight` and `<l>.bias` |
| In transformers the last hidden state has already passed the final norm | Readout L uses `W_U · h_L` with no lens and no second norm; a test compares it with the model's own logits |
| Raw depth repeats the final-layer probability | Accepted for the zero-shot score and stated with it: log-likelihood is shown next to it in the block of 30 December. The residual R (the headline of the plan) is a variant; the gate asks whether R adds to a classifier that already has the final-layer statistics |
| Coarse bins leave final-layer signal in R, because machine words pile into the lowest surprisal bins | Sensitivity runs with 50 to 100 bins and with linear interpolation (`baseline_mode: linear`) |
| The first readout of GPT-2 moves by tens of nats and can dominate D | `depth_drop0` and `depth_dec` variants; tuned lens by default |
| Words with almost no total change get a noisy D at full weight | 0.001-nat floor; `depth_ros` as a ratio of sums |
| Counting never-predicted words as depth 1 would re-encode the top-k rate | d_k only for words the final layer has within the top k |
| A mean over fewer words is noisier, so short texts spread more | `depth_resid_t`; length-binned results; texts under 10 words unscored |
| Pilot pairs share their first words, which carry no authorship signal | Per pair, the shared start is found and left out (section 7.1) |
| The same human text appears in several pilot cells | Cross-fitting folds and bootstrap resamples keep all copies of a human text together |
| A trained head could learn from the pair it scores | Every trained head is cross-fitted over the same folds |
| Thresholds set on the evaluated human texts flatter TPR at low FPR | Reported per RAID's convention and, for the full datasets, with a separate calibration split |
| The lens was trained on human text and on full-precision weights | Logit-lens ablation separates lens error from depth; a 4-bit against fp32 check on GPT-2-XL is milestone M5 |
| A job could start on a busy or forbidden GPU | `detect.gpu.guard_device` exits before CUDA is touched; the run script waits until GPU 1 has no compute process |

## 6. Implementation

### 6.1 What exists

All files are new; nothing existing was changed, and no new Python package was installed.

```
detect/data/schema.py        Record (id, text, label, dataset, domain, generator, group, meta); normalise; jsonl I/O
detect/data/dgpt.py          Fast-DetectGPT files -> data/detect/dgpt.jsonl, with group and shared_chars
detect/fetch.py              pilot data, proxy model and lens downloads (network only)
detect/gpu.py                guard_device: refuse GPU 0 or a busy GPU
detect/depth/lens.py         Lens, load_tuned_lens, logit_lens, Proxy, load_proxy
detect/depth/score.py        layer_readout, score_texts, score_records, CLI   (the only GPU step)
detect/depth/store.py        sharded, resumable storage of the readouts
detect/depth/stats.py        word alignment, D, d_k, baseline f, residual, text scores
detect/depth/evaluate.py     scores, baselines, pilot gate, diagnostics -> json and markdown (CPU)
detect/metrics.py            AUROC, TPR at fixed FPR, group bootstrap, paired differences
detect/baselines/zeroshot.py log-likelihood, log-rank, entropy, LRR, single-model Fast-DetectGPT, DivEye statistics
detect/baselines/surface.py  length and nine layout features
detect/baselines/probe.py    cross-fitted logistic regression and linear probe
configs/detect_depth.yaml    proxies, scoring, statistics, pilot gate
scripts/run_detect_depth.sh  detached GPU run with waiting, thermal guard and --dry-run
tests/test_depth_{score,stats,eval}.py

added for the large datasets and the baselines (sections 6.6 and 7.7):
detect/data/{raid,mage,ghostbuster,detectrlx}.py   the four loaders; detect/data/build.py runs all five
detect/depth/standard.py     the protocol for the large datasets: thresholds, breakdowns, attacks, probes
detect/baselines/twomodel.py Fast-DetectGPT and Binoculars with a two-model pair          (GPU)
detect/baselines/encoder.py  fine-tuned DeBERTa-v3-base: train and predict               (GPU)
detect/baselines/scorefile.py resumable score files of those two; the evaluation picks them up
detect/preflight.py          are data, models, disk and GPU ready? with a GPU-time estimate
detect/report.py             one summary table over all finished evaluations
configs/detect_data.yaml     sources (pinned commits) and sample sizes of the four datasets
scripts/run_detect_all.sh    every stage in order, waiting for the GPU, resumable, --dry-run
tests/test_detect_data.py, tests/test_depth_standard.py, tests/test_detect_baselines.py
```

Reused from the MAGRET reproduction: `magret.whitebox.encode` and `start_token` (tokenising with offsets and a start token), the longest-first batching with out-of-memory back-off of `score_texts`, `load_scorer`'s 4-bit loading and `widen` (for milestone M5), `magret.thermal.Cooldown` and `gpu_index`, `magret.config`, and the detached-script pattern of `scripts/run_baseline.sh`.

### 6.2 Storage: every statistic can be recomputed without the GPU

The GPU step stores, for every predicted token, the surprisal (float16) and rank (uint16) at all 49 readouts. Depth definitions, bins, skips and variants can then be changed later on CPU.

- One uncompressed `.npz` per 2,000 texts, written atomically. A shard is skipped on rerun only if its text ids, proxy revision, lens checksum and settings match.
- Extra per-token fields from the final layer: target token, character span, entropy, the variance of log p, and the rank at every layer of the token the final layer predicts.
- Mean-pooled hidden states of six layers (8, 16, 24, 32, 40, 48) for the linear-probe baseline.
- These extras give log-likelihood, log-rank, LRR, entropy, single-model Fast-DetectGPT and the DivEye statistics from the same pass.
- Size: about 1.2 GB per lens for the pilot [estimate].

### 6.3 The GPU loop

- One forward pass of the base model with all hidden states; the language-model head is not called.
- For each layer, 1,024 positions at a time: `z = W_U · norm(h + A_l h + b_l)`, surprisal `logsumexp(z) − z[target]`, rank `1 + count(z > z[target])`. There is no sort and no stored copy of the full distribution.
- Memory on the 11 GB card [estimate]: model 6.2 GB, lens 0.5 GB, hidden states 1.3 GB for 4,096 padded tokens, vocabulary slices under 1 GB. About 9 GB in total.
- Cost per token [estimate]: 3 GFLOP for the forward pass and 8 GFLOP for the 48 lens readouts. The lens dominates.

### 6.4 What was checked on CPU [checked]

- **Tests.** `python -m pytest -q tests`: 74 passed (37 from the MAGRET reproduction, 37 for `detect/`). The tests of the method itself cover:
  - the final readout against the model's own logits, entropy and variance;
  - the intermediate readouts against the lens formula computed by hand;
  - zero translators equal to the logit lens;
  - invariance to padding, batch size and slice size;
  - Fast-DetectGPT from stored moments against the reference formula of its repository;
  - shard resume and invalidation;
  - the published lens file format, and errors for a wrong model size;
  - closed forms for D and d_k;
  - word alignment, including newline tokens and a cut-off last word;
  - residual zero in every bin of the reference set, and recovery of a planted shift;
  - score orientation;
  - metrics against scikit-learn;
  - bootstrap and cross-fitting by group;
  - refusal of `cuda:0` and of a busy GPU without touching CUDA;
  - the scoring job's self-check, which stops the run if the final readout does not reproduce the model's output.
- **Smoke run with the real `gpt2-xl` and lens** on 8 PubMedQA texts:
  - The final readout equals the model: the scoring job's self-check gives a largest difference of 3.1e-05 nats, and 0.003 nats after float16 storage; ranks are identical.
  - The tuned lens fits these weights: its mean surprisal is below the logit lens at all 48 intermediate layers (layer 0: 9.8 against 62.8 nats; layer 24: 4.8 against 6.1).
  - Top-1 agreement with the final layer at layers 8 / 24 / 40: tuned 0.23 / 0.36 / 0.71, logit 0.08 / 0.15 / 0.47.
  - Mean word depth of the human texts: 0.33 with the tuned lens, 0.12 with the logit lens. The logit-lens value is pulled down by the first step, as the literature warns.
  - Eight texts say nothing about detection. No detection number from the smoke run is reported.
- **Run script.** `scripts/run_detect_depth.sh --dry-run` sees GPU 1 busy and starts nothing.

Versions used: `openai-community/gpt2-xl` at commit `15ea56de…`; lens `lens/gpt2-xl` from the Space `AlignmentResearch/tuned-lens`, `params.pt` SHA-256 `7c9b8eaf307a…`. The lens config names base revision `33cdb5c0…`, an earlier commit of the same model; the surprisal check above shows the lens fits the weights we load.

### 6.5 Not built

- The per-word-class breakdown (section 7.5). It needs NLTK tagger data.
- A TF-IDF n-gram control and the off-the-shelf `chatgpt-detector-roberta` (parts of the proposal's B4 and B5). The length and layout controls and the fine-tuned encoder are built.
- Our own extension of the Fast-DetectGPT files with texts from the local generators (proposal, section 2.4).
- The small LINEUP subsets (RAID-XS and the others); they belong to a method that was not chosen.

### 6.6 Baselines with their own GPU pass, and the run queue

Built on the same day as the loaders, after the decision to prepare every experiment before the GPU is free.

- **Two-model baselines** (`detect.baselines.twomodel`). One pass with two models gives Binoculars and Fast-DetectGPT in its two-model analytic form, plus log-likelihood, log-rank and single-model Fast-DetectGPT of the larger model.
  - Pair: `NousResearch/Llama-2-7b-hf` as Binoculars' observer and Fast-DetectGPT's sampling model, `NousResearch/Llama-2-7b-chat-hf` as performer and scoring model, as the proposal's section 3.2 set. Both tokenizers give identical ids [checked].
  - Both are loaded together in 4-bit with fp32 arithmetic. Neither paper measured quantised scorers; this is a recorded deviation.
  - Every token after the start token counts, as in the two papers. A test compares both scores with the formulas of the two reference repositories on a small model.
- **Fine-tuned encoder** (`detect.baselines.encoder`). `microsoft/deberta-v3-base` is trained once on 30,000 MAGE training texts (`data/detect/mage_train.jsonl`, 1,500 human and 1,500 machine texts per domain) and applied to every dataset. On MAGE it is the supervised in-distribution reference; elsewhere it is an out-of-distribution test. Training writes a checkpoint every 1,000 steps and resumes from it. The model loads and scores on CPU [checked]; it has not been trained.
- **Score files.** Both write `outputs/detect/scores/<detector>/<dataset>.json`, with a partial file while running, so an interrupted run continues. The evaluation adds every finished score file to its tables.
- **Queue** (`scripts/run_detect_all.sh`). It runs the stages of section 8 in order, waits before every GPU step until GPU 1 has no other compute process, never uses GPU 0, and can be rerun to continue. Evaluations run on the CPU in the background while the GPU goes on with the next stage. `--dry-run` runs `detect.preflight` and starts nothing.
- **Second proxy and quantisation.** The queue ends with GPT-2-XL in 4-bit (same lens) and Llama-2-7B-chat in 4-bit with its published lens (`lens/meta-llama/Llama-2-7b-chat-hf`, 32 translators of 4096 × 4096, read and shape-checked on CPU [checked]), both on the pilot files.

**Checked on CPU [checked]**

- `scripts/run_detect_all.sh --dry-run` reports every data file and model as present, the disk as sufficient, and GPU 1 as busy with another project's job.
- A rehearsal with the real `gpt2-xl` and lens on 44 short MAGE texts ran the real commands end to end: scoring of a reference set and a test set, the standard evaluation with `--reference`, and the summary. The numbers of 44 texts mean nothing and are not reported.
- With made-up readouts of realistic size (16,000 texts, 49 readouts, 1,000 resamples) the standard evaluation takes about 4 minutes on 4 threads of the busy machine. The evaluation limits itself to 4 linear-algebra threads; without the limit the same step was about 20 times slower while other jobs were running.

**Not checked, because it needs the GPU**

- 4-bit loading of two 7B models side by side (about 8.2 GiB of weights [estimate]) and of the two 4-bit proxies. The loading code is the one the MAGRET reproduction used for its white-box baseline.
- Memory and speed of every GPU stage. Batch sizes fall back automatically after an out-of-memory error in the scoring jobs, but not in the encoder's training.
- The time estimates of section 8.

## 7. Evaluation protocol

### 7.1 Pilot data [checked]

The pilot uses the released Fast-DetectGPT protocol files ([repository](https://github.com/baoguangsheng/fast-detect-gpt), MIT, commit `971b0520…`), stored unchanged in `data/raw/fast-detect-gpt/` with checksums.

| | Cells | Pairs per cell | Source models |
|---|---|---|---|
| `exp_gpt3to4` | 9: {xsum, writing, pubmed} × 3 models | 150 | davinci, gpt-3.5-turbo, gpt-4 |
| `exp_main` | 15: {xsum, writing, squad} × 5 models | 500 (squad 300) | gpt2-xl, opt-2.7b, gpt-neo-2.7B, gpt-j-6B, gpt-neox-20b |

- 15,700 texts in 24 cells. There are 7,276 distinct human texts, and 501 of them occur in more than one cell.
- The two texts of a pair share their start. The median shared start is 24 to 25 words in xsum, writing and squad, and 15 words in pubmed (the question). It is left out per pair, which leaves a median of 129 to 135 words, and 34 in pubmed. In 2.9 % of the pubmed pairs fewer than 10 words remain.
- The three `gpt2-xl` cells are white-box for this proxy, since generator and proxy are the same model. They are reported but excluded from the gate.

### 7.2 Where the baseline f comes from

- **Pilot:** cross-fitting. Texts are split into five folds by group (the hash of the human text, so a pair and every copy of its human text stay together). The texts of a fold are scored with an f fitted on the human texts of the other four folds.
- **Full datasets:** f is fitted once on the 3,000 human texts of `data/detect/mage_ref.jsonl` (MAGE's training split; no text of it occurs in an evaluated file) and applied unchanged everywhere. This is the out-of-distribution test of the baseline itself. The trained heads are fitted on the same 6,000 reference texts (section 7.7).

### 7.3 The pilot gate (fixed before any GPU run)

The gate was fixed for the residual and was run and judged on it. It is left as it was; the change of 30 December does not touch it.

Settings: score `−mean R`, tuned lens, 20 bins, shared start left out, black-box cells only, cross-fitted f and heads.

| Outcome | Condition | What follows |
|---|---|---|
| **Go** | Adding R to a logistic regression on [log-likelihood, log-rank, entropy] raises the pooled AUROC; the 95 % group-bootstrap interval of the gain lies above 0; the gain is positive in at least 3 of the 4 domains | M4: the full datasets |
| **Go as a trained-feature claim** | The above fails, but adding the 49-number layer profile passes the same test | M4 with `profile_lr` as the method; the zero-shot claim is dropped |
| **No-go** | Neither passes | Write up the negative result with the stored readouts; do not run the large datasets |

`python -m detect.depth.evaluate --protocol pilot` computes this and prints the verdict.

### 7.4 Metrics and baselines

- **Metrics:** AUROC, TPR at 5 % FPR and TPR at 1 % FPR, per cell, per domain and pooled, with 1,000 group-bootstrap resamples for the pooled sets. Cells of 150 pairs are too small for TPR at 1 % FPR; read that number only on pooled sets.
- **From the same readouts:** log-likelihood, log-rank, entropy, LRR, Fast-DetectGPT with sampler equal to scorer, a DivEye-style classifier on nine surprisal statistics, a linear probe on pooled hidden states.
- **Artefact controls:** length only, and length plus nine layout features, both as cross-fitted logistic regressions. A detector is credited only where it beats them.
- **With their own GPU pass (section 6.6):** Fast-DetectGPT and Binoculars with a two-model pair, and a fine-tuned DeBERTa-v3-base, as in the proposal's section 3.2. In the pilot these read the whole text, including the start that a pair shares, as the published numbers do.
- **Published reference on these files:** Fast-DetectGPT reaches a mean AUROC of 0.9887 white-box over five open models, and 0.9615 on ChatGPT and 0.9061 on GPT-4 with a GPT-J and GPT-Neo pair ([Fast-DetectGPT, ICLR 2024](https://arxiv.org/abs/2310.05130)). Our single-model GPT-2-XL version should come close to the white-box figure on the `gpt2-xl` cells; this is check M2.

### 7.5 Ablations

- Raw depth against the residual; tuned against logit lens; D against d_1 and d_10; words against tokens.
- `drop0` and decreases-only variants; ratio of sums against mean of ratios.
- 20 bins against 50 and 100 bins and against linear interpolation.
- Depth by word class (function words, nouns and verbs, others), to rule out a word-class mix effect. Nouns and verbs are also the keywords of SGG-ATD.
- Length bins.
- Later: fp32 against 4-bit, and GPT-2-XL against Llama-2-7B-chat.

### 7.6 Diagnostics to read before any depth number

`evaluate` writes these next to the results:

- the correlation across texts between the raw depth score and log-likelihood, and between the residual score and log-likelihood (the plan expected the second to be much weaker; section 10 shows that it was not zero but negative);
- the number of intermediate layers at which this lens reads a lower mean surprisal than the other lens;
- mean surprisal by layer for human and machine text;
- top-1 agreement of each layer with the final layer;
- mean word depth for human and machine text, and the number of scored words per text.

### 7.7 The large datasets [checked]

All four are downloaded at pinned commits (`configs/detect_data.yaml`; `PROVENANCE.md` and checksums next to the raw files) and converted with `python -m detect.data.build`. Samples are drawn with a fixed seed.

| File in `data/detect/` | Texts | Content |
|---|---|---|
| `raid.jsonl` | 15,986 | per domain (8): 250 human test texts, 250 other human texts for thresholds, and 25 generations for each of the 34 generator × decoding configurations, all written for titles of the test human texts (6,798 after two empty generations); for 50 machine texts per configuration the paraphrase, synonym and homoglyph versions (5,100) |
| `mage.jsonl` | 10,662 | 300 human and 300 machine texts from each of the 10 domains of `test.csv`, the machine texts spread evenly over the domain's generators; the GPT-4 set (762 human, 800 machine); its paraphrased version (800 paraphrased GPT-4 texts and 800 paraphrased human texts, kept apart); 1,500 human texts of `valid.csv` for thresholds |
| `mage_ref.jsonl` | 6,000 | 300 human and 300 machine texts per domain of `train.csv`: never evaluated; source of f and of the trained heads |
| `mage_train.jsonl` | 30,000 | 1,500 human and 1,500 machine texts per domain of `train.csv`: training set of the encoder baseline; not scored by the proxy |
| `ghostbuster.jsonl` | 15,649 | per domain (essay, wp, reuter) the human, ChatGPT and Claude texts of the same prompts (2,994 + 3,000 + 3,000; six human essay files are empty); 3,091 texts of non-native writers (toefl91, lang8, ets, pelic); 3,564 perturbed texts (nine perturbation types at two strengths each) |
| `detectrlx.jsonl` | 23,388 | the 6,000 English test pairs; 3,000 polished, 3,000 paraphrased and 3,000 character-substituted LLM texts; 900 human texts of the train split for thresholds |

**What the downloads showed, against the open points of the proposal**

- **RAID.** The Hugging Face repository holds `train.csv`, `test.csv` and `extra.csv` only; the attack-free rows are filtered from `train.csv` (13,371 human documents, 454,614 attack-free generations). Unicode normalisation changes only 88 of the 1,700 homoglyph texts, so that attack survives our pre-processing; those 88 are also scored unnormalised.
- **MAGE.** The two out-of-distribution files have 1,562 and 2,362 rows. They share their 762 human texts, which are scored once.
- **Ghostbuster.** `perturb/labels.txt` uses 1 = ChatGPT; this was settled by matching the unperturbed texts to the main folders (198 of 200 found; the other two are left out). Generation prompts exist for essay and wp, headlines for reuter.
- **DetectRL-X.** English has 6,000 test and 9,600 train pairs in six domains (Academic, News, Novel, SEO, Webtext, Wiki). The variant files keep the human text and change only the LLM text. None of the English LLM texts starts with one of the usual chat preambles ("Sure", "Certainly", "Here is", "As an AI" and the like).
- **A template in DetectRL-X News.** 865 of the 1,000 human News test texts are wrapped as "Given a document to generate the summary of the document. Article: … Summary: …". The loader keeps the article only (`meta.template`); otherwise every such text would start with the same sentence, and any detector that reads text would separate the classes on it.
- **Line breaks.** MAGE and DetectRL-X texts contain none. In the Fast-DetectGPT files no human text has one and 86 % of the machine texts do. The layout baseline shows how much that alone gives.

**Protocol** (`detect/depth/standard.py`; `python -m detect.depth.evaluate --data … --reference data/detect/mage_ref.jsonl`)

- **Main pool:** the un-attacked texts of the test split. A group of machine texts (a generator, a decoding setting, an attack) is compared with the un-attacked human test texts of the same domains.
- **Thresholds** are set per domain, as RAID does. Three sources are reported: the human test texts themselves; the separate calibration texts, with the false-positive rate they actually give on the test texts; and, per domain, the human test texts of all other domains.
- **Nothing is learned from the evaluated dataset.** f and the trained heads (`base_lr`, `base+depth_lr`, `profile_lr`, `probe`, the length and layout controls) come from `mage_ref.jsonl`. Each head is also reported cross-fitted inside the dataset (`_cv`), as the in-distribution upper reference.
- **The question of the pilot gate is asked again on every dataset:** the AUROC gain of `base+depth_lr` over `base_lr`, with a group-bootstrap interval.
- **Attacks** are shown next to the same texts before the attack. **Probe sets** (non-native writers, perturbed human text) get a false-positive rate at the thresholds of the main human texts.
- **Breakdowns:** domain, generator, RAID's generator family and decoding setting, MAGE's testbed and prompt type, and four length bins.

**Differences from the proposal's protocol**

- DetectRL-X: 3,000 instead of 6,000 texts per variant file (125 of the 250 pairs per generator and domain), to keep the GPU time near one day. `variant_per_cell` in the config restores the full set.
- Ghostbuster: two strengths per perturbation type (3,564 texts) instead of "about 2,700".
- The readouts of the large datasets use the tuned lens only; the logit lens stays a pilot ablation (`FULL_LENSES` changes that).
- Human and machine texts are truncated to 512 tokens for every detector; the length and layout controls see the whole text.

## 8. Milestones

| Stage of the queue | Content | Check | GPU time [estimate] |
|---|---|---|---|
| **M0** | Report, package, tests, all data and models, CPU rehearsal | done on 2026-12-01 | none |
| `m1` | 200 pilot texts, both lenses | the final readout equals the model (the scoring job checks this itself; if it fails the queue stops); tuned lens below logit lens at every intermediate layer (printed); measured throughput (assumed: 500 tokens/s) | 5 minutes |
| `pilot` (M2, M3) | All 24 pilot cells, both lenses; then the gate on CPU | single-model Fast-DetectGPT reaches about 0.97 AUROC or more on the `gpt2-xl` cells; gate of section 7.3 | 4.6 h |
| `full` (M4) | `mage_ref`, MAGE, RAID, Ghostbuster, DetectRL-X with the tuned lens; then section 7.7 on CPU | — | 17 h |
| `encoder` (M4) | Fine-tune DeBERTa-v3-base; score all five datasets | AUROC on held-out MAGE training texts is printed | 2 h |
| `twomodel` (M5) | Fast-DetectGPT and Binoculars with the Llama-2 pair on all five datasets | — | 32 h |
| `quant` (M5) | GPT-2-XL with 4-bit weights on the pilot, tuned lens | compare with the fp32 pilot | 2.3 h |
| `llama` (M5) | Llama-2-7B-chat (4-bit) with its lens on the pilot, both lenses | self-check, as for `m1` | 7.7 h |
| `report` | Every evaluation again with the baselines' scores; `outputs/detect/results/SUMMARY.md` | — | none |

- The times assume 500 tokens/s for GPT-2-XL with a lens, 290 for the two-model pass and 300 for the Llama proxy, and add a third for thermal pauses. `m1` measures the first number; `python -m detect.preflight` prints the table again.
- The first version of this plan wrote the loaders and baselines only after the gate. On 2026-12-01 the team asked to have everything ready and to start all experiments at once, so the queue goes on after the pilot whatever the gate says. `STOP_ON_NOGO=1` restores the original staging: the queue then stops before the large datasets if the verdict is no-go.
- `STAGES` selects stages. `STAGES="m1 pilot full report"` is the DEPTH study without the two expensive baselines: about 22 hours.

## 9. Risks and what each outcome means

- **Depth duplicates the final-layer probability.** This is the central risk. The gate tests it directly: the residual must add to a classifier that already has the final-layer statistics. For raw depth, the zero-shot score, the risk came true in large part (section 10, block of 30 December).
- **The effect is small.** The reading-time effect is a fraction of a millinat per word. A similar effect here would show only on long texts and in pooled analyses.
- **Lens quality.** The published lenses are imperfect. If tuned and logit lens disagree about the direction of the effect, the result is about the lens and not about the text.
- **Word-class mix.** If the effect disappears within word classes, it was a difference in vocabulary mix.
- **Quantisation.** Nothing is known about lenses on 4-bit hidden states. Until M5, all claims are for fp32 GPT-2-XL.

| Outcome | Reading |
|---|---|
| R separates the classes beyond final-layer statistics, also with f taken from other data | A training-free signal in how a model computes, not only in what it outputs; M-RangeDetector's last-layer design leaves it unused |
| Only the layer profile helps | The layer axis is useful as a feature set, in line with the probing literature |
| Neither helps | Prediction dynamics carry no authorship signal; the middle-layer advantage reported by probing papers lies in hidden-state directions, not in when predictions form |

## 10. Commands, status and open questions

**Commands**

```bash
conda activate magret
python -m pytest -q tests                              # 74 tests, CPU
scripts/run_detect_all.sh --dry-run                    # is everything ready? what would run? starts nothing

# Everything, on both GPUs (two queues; each waits until its GPU is idle and can be rerun to continue):
scripts/start_detect_all.sh --dry-run                  # readiness of both GPUs and the plan
scripts/start_detect_all.sh                            # start, detached
scripts/start_detect_all.sh --status                   # what is running, last log lines, finished results
kill $(cat outputs/logs/detect_all_gpu1.pid)           # stop a queue (or gpu0)
# One queue on GPU 1 only, or only some stages:
nohup scripts/run_detect_all.sh > outputs/logs/detect_all_gpu1.log 2>&1 &
STAGES="m1 pilot full encoder report" nohup scripts/run_detect_all.sh > outputs/logs/detect_all_gpu1.log 2>&1 &

# Results
outputs/detect/results/SUMMARY.md                                  # one table over all datasets
outputs/detect/results/depth_gpt2-xl-tuned_dgpt_pilot.md           # the pilot and its gate
outputs/detect/results/depth_gpt2-xl-tuned_<dataset>_standard.md   # one per large dataset

# Any evaluation again with other settings, CPU only:
python -m detect.depth.evaluate --data data/detect/dgpt.jsonl --protocol pilot
python -m detect.depth.evaluate --data data/detect/raid.jsonl --reference data/detect/mage_ref.jsonl

# Already done; needed again only on a new machine (network, CPU):
python -m detect.fetch all && python -m detect.fetch datasets && python -m detect.fetch baselines
python -m detect.fetch models --proxies llama2-chat
python -m detect.data.build
```

`scripts/run_detect_depth.sh` from the first version still works for a single dataset and lens.

**Two GPUs (2026-12-06).** The team allowed GPU 0 for these runs. `scripts/start_detect_all.sh` starts two queues:

- GPU 1: `m1`, `pilot`, `full`, `quant`, `llama`, then the two-model baselines from the last dataset backwards, then `report`.
- GPU 0: `smoke` (a few texts through every path that only a GPU can test), `encoder`, then the two-model baselines from the first dataset forwards. Each queue skips a dataset the other one is scoring.
- GPU 0 overheats, so it is not added to `configs/runtime.yaml`. It is named for the run in `DETECT_EXTRA_GPUS` and gets stricter limits (`extra_gpu_thermal`: pause at 80 °C, resume at 70 °C, temperature read every 5 s). Expect it to spend much of its time paused.
- No GPU job starts when `nvidia-smi` gives no temperature, because the thermal guard would then let a job run unprotected.

**Status**

- [x] M0: report, code, tests, data, CPU smoke run
- [x] Loaders, standard protocol, baselines and queue for M1 to M5, tested on CPU
- [x] `m1`: 200-text GPU check, passed on 2026-12-06 (see below)
- [x] `pilot`: both lenses and the gate, 2026-12-06 (see below)
- [x] `full`: large datasets, scored and evaluated on 2026-12-07 (see below)
- [ ] `encoder`, `twomodel`: baselines
- [ ] `quant`, `llama`: quantisation and second proxy

**First GPU run, 2026-12-06 [checked]**

Both queues were started at 16:45 after a reboot had repaired the driver.

- **M1 passed.** The final readout differs from the model's own loss by at most 9.5e-07 nats on the GPU. The tuned lens reads a lower mean surprisal than the logit lens at 48 of 48 intermediate layers (200 texts). Throughput is about 550 tokens/s on GPU 1 (assumed: 500), with 9.9 GB of memory in use and no thermal pause.
- **The smoke stage found two faults, both fixed the same hour.**
  - 4-bit GPT-2-XL: GPT-2 ties its output layer to the input embedding, which stayed in fp16, so the output layer failed on fp32 hidden states. The tied table is now widened too (`fp32_arithmetic` in `detect/depth/lens.py`; a test reproduces the fault on CPU).
  - Encoder training: 8 texts of 512 tokens per forward pass did not fit in 11 GB. It now uses 4 texts and 4 passes per step, and halves again by itself on an out-of-memory error.
- **All five smoke checks pass after the fixes:** two 4-bit 7B models side by side, the 4-bit GPT-2-XL proxy, the Llama-2 proxy with its lens (235 tokens/s on GPU 0), encoder training and encoder scoring.
- **GPU 0** heats from 70 °C to 83 or 84 °C within seconds under load and is then paused for about 10 s, so it works roughly half of the time.

**Pilot gate, 2026-12-06 [checked]: passes on paper, but mostly through a layout artefact**

Tuned lens, GPT-2-XL, 15,700 texts; black-box pool of 6,550 pairs. Computed from the finished readouts before the queue wrote its own file.

| Black-box pool | All pairs | Pairs without a line break (862) |
|---|---|---|
| `depth_resid` alone, AUROC | 0.638 | 0.508 |
| `depth_raw` alone | 0.681 | 0.597 |
| log-likelihood / Fast-DetectGPT (same model) | 0.737 / 0.869 | 0.793 / 0.891 |
| LR[log-likelihood, log-rank, entropy] | 0.904 | 0.896 |
| gain from adding the residual | +0.0099 [0.008, 0.012], 3 of 4 domains | +0.0018 [−0.0005, 0.005] |
| gain from adding the layer profile | +0.0242 [0.021, 0.027], 4 of 4 | +0.0063 [0.002, 0.011], 3 of 4 |
| layout control `surface_lr` | 0.964 | 0.602 |

- **The artefact.** No human text of the Fast-DetectGPT files contains a line break; 86 % (SQuAD), 87 % (WritingPrompts) and 97 % (XSum) of the machine texts do (PubMed: 11 %). Counting line breaks alone gives AUROC 0.93. Every trained score on these files can use it, because the proxy reads the line-break tokens.
- **By the fixed rule the gate says go.** On the 1,000 pairs without any line break the residual adds nothing that can be measured, and the layer profile adds a little. That subset is small and selected (42 % PubMed), so it bounds the claim rather than settling it.
- **The stand-alone signal is real but weak, and its direction depends on the domain.** Residual AUROC by domain, all pairs / no line break: XSum 0.753 / 0.701, WritingPrompts 0.649 / 0.622, SQuAD 0.575 / 0.583, PubMed 0.403 / 0.382. PubMed goes the wrong way.
- **Where depth wins.** XSum with GPT-4: raw depth 0.945 against 0.884 for single-model Fast-DetectGPT. This cell has the artefact, so it needs the clean rerun below.
- **Sanity check passed:** single-model Fast-DetectGPT reaches 0.994 to 0.999 on the three GPT-2-XL cells.
- MAGE and DetectRL-X have no line breaks, so their results are free of this artefact.

**Pilot gate on the files without line breaks, 2026-12-06 [checked]: passes, with a small effect**

`data/detect/dgpt_flat.jsonl` is the pilot data with every line break replaced by one space (6,767 of 15,700 texts changed; `scripts/run_pilot_flat.sh`). Results: `outputs/detect/results/depth_gpt2-xl-tuned_dgpt_flat_pilot.md`. Black-box pool, 6,550 pairs; the layout control falls from 0.964 to 0.622.

| Score | AUROC | TPR at 5 % FPR |
|---|---|---|
| `depth_resid` alone | 0.595 | 0.060 |
| `depth_raw` alone | 0.632 | 0.100 |
| log-likelihood / log-rank / Fast-DetectGPT (same model) | 0.684 / 0.731 / 0.833 | 0.127 / 0.145 / 0.485 |
| LR[log-likelihood, log-rank, entropy] (gate base) | 0.882 | 0.557 |
| gate base + residual | 0.888, gain +0.0059 [0.005, 0.007], 3 of 4 domains | 0.580 |
| gate base + layer profile | 0.904, gain +0.0224 [0.019, 0.025], 4 of 4 domains | 0.636 |
| DivEye-style LR (final layer only) | 0.911 | 0.654 |
| strong final-layer LR (DivEye features, gate base, Fast-DetectGPT, LRR) | 0.933 | 0.725 |
| strong + residual | 0.936, gain +0.0030 [0.002, 0.004] | 0.725 |
| strong + layer profile | 0.945, gain +0.0118 [0.010, 0.014] | 0.767 |

- **The gate passes by its fixed rule on clean data**, with a gain of 0.006 instead of 0.010. The check on the 1,000 pairs without line breaks was too small to see it.
- **The gate base is weak.** A classifier on more final-layer statistics (0.911) beats the gate base with depth added (0.888). The fair test is the last three rows, run outside the queue: against the strong final-layer classifier the residual adds 0.003 and the layer profile 0.012 (4 points of TPR at 5 % FPR). The profile gain comes from PubMed (+0.020) and XSum (+0.028); SQuAD and WritingPrompts gain nothing.
- **As a zero-shot score DEPTH is not competitive**: 0.60 to 0.66 against 0.83 for Fast-DetectGPT with the same model, and the residual is reversed on PubMed (0.40).
- **Where depth helps: XSum.** Final-layer scores are near chance there for the open generators (log-likelihood 0.41 to 0.53), and the residual reaches 0.63 to 0.75. On XSum with GPT-4, raw depth gives 0.920 against 0.848 for Fast-DetectGPT; this survived the removal of line breaks (before: 0.945 against 0.884).
- **Logit lens:** depth scores are at chance (0.48), so the tuned lens is needed. The encoder baseline finished training (held-out MAGE AUROC 0.976).
- **Reading:** the supportable claim is "intermediate layers carry a small amount of detection signal that final-layer statistics miss, mainly on news text", as a trained feature, not a new zero-shot detector.

**Large datasets, 2026-12-07 [checked]**

GPT-2-XL, tuned lens; f and every trained head fitted on `mage_ref.jsonl`; main pools of un-attacked test texts. Result files: `outputs/detect/results/depth_gpt2-xl-tuned_<data>_standard.md`. Two-model baselines are not in yet.

| AUROC | MAGE | RAID | Ghostbuster | DetectRL-X |
|---|---|---|---|---|
| `depth_resid` | 0.513 | 0.486 | 0.415 | 0.599 |
| `depth_raw` | 0.600 | 0.691 | 0.609 | 0.604 |
| `fastdetect` | 0.673 | 0.769 | 0.921 | 0.638 |
| `base_lr` | 0.698 | 0.800 | 0.798 | 0.546 |
| `base+depth_lr` (gain) | 0.714 (+0.016) | 0.836 (+0.036) | 0.772 (−0.026) | 0.606 (+0.059) |
| `base+profile_lr` (gain) | 0.770 (+0.072) | 0.823 (+0.023) | 0.825 (+0.026) | 0.707 (+0.161) |
| `profile_lr` | 0.721 | 0.790 | 0.862 | 0.765 |
| `encoder` | 0.957 | 0.913 | 0.916 | 0.610 |

- **The layer profile adds to the final-layer classifier in every dataset; the residual does in three of four.** All intervals exclude zero.
- **The residual is highest on the news domain of every dataset** (MAGE cnn 0.79, RAID news 0.70, Ghostbuster reuter 0.63, DetectRL-X News 0.81, pilot XSum 0.68) and reversed on essays, poetry and stories (0.19 to 0.40).
- **Under attack the residual keeps its level** (DetectRL-X polishing 0.65, paraphrasing 0.58, character substitution 0.69; MAGE paraphrase 0.67; RAID homoglyph 0.99), while log-likelihood and Fast-DetectGPT fall below 0.5 on DetectRL-X. It also flags 62 to 71 % of heavily perturbed human Reuters texts, so on character attacks it detects the perturbation, not the author.
- **In-dataset heads (`_cv`) are not trustworthy on RAID, Ghostbuster and DetectRL-X:** `surface_lr_cv` reaches 0.90 to 0.93 and `probe_cv` 1.000 on DetectRL-X.
- **4-bit GPT-2-XL** changes the main pilot scores by at most 0.005 AUROC.
- Direction proposed to the team at this point (not yet confirmed): a combined detector (encoder + depth signals) with a demo page; not built yet.

**Final baselines, attack control and combined detector, 2026-12-08 [checked]**

Both queues finished at 17:30. Files: `outputs/detect/results/SUMMARY.md`, `attack_control.md`, `combined_detector.md`, `encoder_plus_binoculars.md`.

| AUROC / TPR at 5 % FPR, main pools | MAGE | RAID | Ghostbuster | DetectRL-X |
|---|---|---|---|---|
| Binoculars (Llama-2-7B pair, 4-bit) | 0.666 / 0.49 | 0.873 / 0.80 | 0.993 / 0.98 | 0.873 / 0.65 |
| Fast-DetectGPT, two models | 0.661 / 0.47 | 0.872 / 0.80 | 0.990 / 0.95 | 0.880 / 0.66 |
| `encoder` | 0.957 / 0.88 | 0.913 / 0.79 | 0.916 / 0.72 | 0.610 / 0.26 |
| `profile_lr` | 0.721 / 0.32 | 0.790 / 0.56 | 0.862 / 0.59 | 0.765 / 0.27 |
| `combo_lr4` (encoder, Fast-DetectGPT, base+profile, residual) | 0.963 / 0.87 | 0.930 / 0.77 | 0.888 / 0.66 | 0.639 / 0.31 |
| `combo_max3` (largest z-score of encoder, Fast-DetectGPT, base+profile) | 0.952 / 0.85 | 0.962 / 0.90 | 0.920 / 0.73 | 0.641 / 0.29 |
| `eb_mean` (mean z-score of encoder and Binoculars; added after the above) | 0.885 / 0.60 | 0.932 / 0.83 | 0.987 / 0.95 | 0.786 / 0.51 |

- **The two-model baselines beat every GPT-2-XL score on RAID, Ghostbuster and DetectRL-X.** The claim that the layer profile is the best detector on DetectRL-X no longer holds. On MAGE they are weak and the encoder leads.
- **Combined detector: the success test fixed in the brief is not met.** With the GPT-2-XL signals the combination stays near the encoder on DetectRL-X (0.64) and under character substitution (0.24). The logistic regression puts almost all weight on the encoder (3.86 against 0.02 for the profile classifier). The depth signals do not earn a place in the verdict.
- **Attack control** (`detect/data/attack_control.py`: the same attacks applied to 2,500 human texts). RAID homoglyph: the residual flags 99.4 % of attacked human texts; attacked machine vs attacked human is 0.479. It detects the attack. DetectRL-X character substitution: against attacked human texts the residual is 0.591 (before the attack 0.587) and `profile_lr` 0.738 (0.766); log-likelihood, Fast-DetectGPT and the encoder fall to 0.51 to 0.58. Their collapse below chance in the dataset's own comparison is mostly a shift that the attack causes in any text.
- **Second proxy (Llama-2-7B-chat, pilot files with line breaks):** residual 0.697, above its own Fast-DetectGPT (0.638); gains +0.070 (residual) and +0.131 (profile). The run on the files without line breaks started at 18:50 (`scripts/run_followups.sh`).
- Gradio could not be installed in the `magret` environment (it needs huggingface_hub >= 1.16 or pandas < 3); it is in a separate environment, outside the project: a virtual environment inside the project folder is activated automatically in new shells and shadows the conda environment.

**Demo and second proxy on the large datasets, 2026-12-09 [checked]**

- **Product decision (team, 2026-12-09):** the verdict comes from the encoder and Binoculars; DEPTH is the explanatory view.
- **Second proxy, pilot without line breaks:** residual 0.708 (GPT-2-XL: 0.595), above its own Fast-DetectGPT (0.686); gains over the final-layer classifier +0.064 (residual) and +0.097 (profile). The best depth-based classifier is still lower than with GPT-2-XL (0.836 against 0.904), because Llama-2-chat's final-layer statistics are weak on these files. PubMed is reversed again (0.36).
- **Attack control with Binoculars:** attacked machine against attacked human texts 0.817 (homoglyph) and 0.851 (character substitution); Binoculars keeps most of its level.
- **Llama-2 proxy on the large datasets** started at 16:22 on GPU 1 (`scripts/run_llama_full.sh`, about 19 h): MAGE reference, MAGE, DetectRL-X, RAID, Ghostbuster; each is evaluated when scored (`depth_llama2-chat-tuned_<data>_standard.md`).
- **Demo built** (`demo/README.md`; start with `scripts/start_demo.sh`, page on 127.0.0.1:7860). Backend `detect/demo/` (conda env), page `demo/app.py` (Gradio in a separate environment). Verdict = mean z-score of encoder and Binoculars with two fixed thresholds from 4,400 calibration human texts (`scripts/analysis/demo_calibration.py`). The live feature code reproduces the evaluation exactly on the MAGE main pool (0.513 / 0.673 / 0.770).
- **What the fixed thresholds give** (false alarms / detected at the "possibly" level): MAGE 1.3 % / 47 %, RAID 2.2 % / 74 %, Ghostbuster 0.3 % / 83 %, DetectRL-X 11.8 % / 47 %. Worst domain: DetectRL-X Webtext, 62 % of human texts flagged.
- **Timing per text:** encoder about 1 s (CPU), Binoculars 2 to 3 s (GPU 0), depth view 15 to 30 s on the CPU (GPT-2-XL goes to GPU 1 when that is free: set `proxy: cuda:1` in `configs/demo.yaml`).
- Screenshots of four examples: `outputs/detect/demo/render/`.

**Llama-2 proxy on the large datasets, 2026-12-10 [checked]**

Files: `outputs/detect/results/depth_llama2-chat-tuned_<data>_standard.md`. Main pools, f and heads from `mage_ref.jsonl`.

| AUROC | MAGE | RAID | Ghostbuster | DetectRL-X |
|---|---|---|---|---|
| `depth_resid` | 0.515 | 0.383 | 0.245 | 0.576 |
| `depth_raw` | 0.657 | 0.792 | 0.870 | 0.694 |
| `loglik` | 0.624 | 0.792 | 0.972 | 0.783 |
| `profile_lr` | 0.688 | 0.770 | 0.723 | 0.604 |

- With the stronger proxy the residual is at or below chance. The next entry explains why.

**Why the residual fails, and a published neighbour, 2026-12-26 [checked]**

- **The residual is tied to log-likelihood.** Across texts its Spearman correlation with log-likelihood is −0.22 to −0.56 in all eight proxy × dataset combinations. The baseline f is one curve for all contexts, so it over-corrects, and the score points the wrong way wherever likelihood detects well (Llama-2 on Ghostbuster: 0.245). Changing only the baseline moves that number anywhere between 0.245 and 0.80, following how much likelihood leaks back in.
- **The earlier reading "the residual is best on news" was this effect**: news is where log-likelihood is weak (MAGE xsum: log-likelihood 0.455, residual 0.642; pubmed: 0.977 and 0.180). It is withdrawn.
- **LensCT (Guo et al., NeurIPS 2026, poster 151027)** trains a ResNet-18 on a logit-lens map (three channels × layers × tokens) of a frozen LLM and classifies four levels of AI involvement on its own benchmark. The trained form of reading every layer is therefore published; section 4 is revised accordingly. Only its slides and conference page were read.

**Night run, 2026-12-28: trained DEPTH, centred DEPTH, training on several datasets [checked]**

Plan with definitions and three tests fixed in advance: `reports/Night plan 2026-12-28.md`. Tables: `outputs/detect/results/night_2026-12-28.md` (main pools), `outputs/detect/results/night/` (basic map network in the full protocol). Code: `detect.depth.score --extras` (extended readout), `detect/depth/mapnet.py`, `centred.py`, `compare.py`; run scripts in `scripts/night/`. Proxy: Llama-2-7B-chat (4-bit), tuned lens. New readouts are in `outputs/detect/depth_x/`; the old ones are untouched and agree with them (largest surprisal difference 0.008 nats on 120 texts).

| AUROC, main pools | MAGE | RAID | Ghostbuster | DetectRL-X |
|---|---|---|---|---|
| `encoder` (MAGE only) | 0.957 | 0.913 | 0.916 | 0.610 |
| Binoculars | 0.666 | 0.873 | 0.993 | 0.873 |
| `map:base_all` (surprisal and log-rank at all layers) | 0.942 | 0.938 | 0.946 | 0.731 |
| `map:base_final` (the same at the final layer only) | 0.856 | 0.877 | 0.950 | 0.697 |
| `map:full_all` (plus entropy and centred log-probability) | 0.963 | 0.964 | 0.972 | 0.735 |
| `map:full_final` | 0.893 | 0.912 | 0.921 | 0.618 |
| `map:lensct_all` (LensCT's three channels, tuned lens) | 0.954 | 0.938 | 0.942 | 0.607 |
| `depth_cr` (centred zero-shot DEPTH) | 0.471 | 0.442 | 0.540 | 0.533 |
| `eb_mean` (the demo's verdict) | 0.885 | 0.932 | 0.987 | 0.786 |
| `ebm_mean` (with `map:full_all` as third member) | 0.957 | 0.970 | 0.990 | 0.785 |

- **Test 1, layers matter: passed.** The map network with all layers beats its final-layer control on MAGE, RAID and DetectRL-X with the basic channels (+0.087, +0.061, +0.034; Ghostbuster −0.004) and on all four with the full channels (+0.070, +0.052, +0.051, +0.117). All intervals exclude zero. This is the positive result of the DEPTH idea: the layers below the output carry information that the output does not.
- **Test 2, helps the verdict on clean text: passed.** Adding `map:full_all` raises the verdict's AUROC on MAGE (+0.072), RAID (+0.039) and Ghostbuster (+0.003), not on DetectRL-X (−0.001); the mean false-positive rate at the fixed threshold falls from 12.5 % to 11.4 %.
- **Test 3, centred zero-shot score: failed.** `depth_cr` is free of log-likelihood as designed (Spearman +0.00, −0.15, +0.08, −0.01; the old residual −0.34 to −0.56) and behaves as a standard normal on text sampled from the proxy itself (mean −0.06, sd 0.98), but hardly any signal is left: above chance on two datasets, below on two. The hypothesis "machine text is resolved earlier", as a zero-shot scalar, does not hold once likelihood is removed.
- **The map network is fragile under edits** (basic channels, full protocol): MAGE paraphrase 0.544 (encoder 0.768, Binoculars 0.734), Ghostbuster with 200 word swaps 0.167 (Binoculars 0.848), DetectRL-X polishing 0.530 (Binoculars 0.759). It flags 29 % of Lang-8 learner texts (encoder 2 %, Binoculars 10 %) and 44 to 82 % of human texts with 200 character edits. Binoculars is the robust member.
- **Our channels against LensCT's**, same network and data: `full_all` is ahead on all four (+0.009, +0.026, +0.030, +0.128).

Training on several datasets (M = MAGE, R = RAID, D = DetectRL-X training texts; Ghostbuster never trained on):

| AUROC | MAGE | RAID | Ghostbuster | DetectRL-X |
|---|---|---|---|---|
| encoder, M only | 0.957 | 0.913 | 0.916 | 0.610 |
| encoder, that dataset left out (`rd` / `md` / all three / `mr`) | 0.826 | 0.958 | 0.936 to 0.987 | 0.843 |
| encoder, M + R + D | 0.964 | 0.986 | 0.968 | 0.998 |
| map network, M only | 0.963 | 0.964 | 0.972 | 0.735 |
| map network, that dataset left out | 0.835 | 0.967 | 0.978 to 0.991 | 0.779 |
| map network, M + R + D | 0.963 | 0.982 | 0.990 | 0.973 |
| `eb2_mean` (encoder M+R+D and Binoculars) | 0.901 | 0.960 | 0.994 | 0.987 |
| `ebm2_mean` (plus the map network M+R+D) | 0.960 | 0.987 | 0.998 | 0.992 |

- **Broad training data is what repairs DetectRL-X**: with DetectRL-X left out the encoder goes from 0.610 to 0.843 and the map network from 0.735 to 0.779; with it included both are above 0.97. At the one fixed threshold, `ebm2_mean` flags 4 to 7 % of human texts on every dataset and detects 83 to 99 % (`eb_mean`: 6 to 27 % and 58 to 95 %).
- **Caution:** the M+R+D variants have seen the training split of three of the four datasets, so only Ghostbuster is a clean test for them. The clean referee is the FRESH set of 29 December (next entry).
- **Run notes.** 171 shards in 5.3 h on workstation GPU 1 and up to six cluster GPUs. GPU 0 was switched off: it added 60 tokens/s at 90 °C peaks. At 04:06 four evaluations run at once exhausted the memory; the kernel also killed desktop programs. Stages now run at most two at a time.

**Run of 28 to 29 December 2026: FRESH, the verdict, attacks, layout, three waves of tests [checked]**

Plan, definitions and tests fixed in advance, with every change made during the run: `reports/Work plan 2026-12-28 to 29.md` (its "Results log" has the numbers in the order they arrived). Tables: `outputs/detect/results/fresh.md` and `fresh_flat.md`, `attack_veto.md`, `night2/` (new detectors in the whole standard protocol), `layer_contrast_stage2.md`, `localisation.md`, `localisation2.md`, `wave3.md`, `label_efficiency.md`, `flat_pools.md`, `sentence_whole.md`, `learner_english.md`, `prefix.md`, `toknet.md`, `toknet_full.md`. Code added: `detect/fresh/`, `detect/loc/`, `detect/depth/layercontrast.py`, `detect/depth/toknet.py`, `--lens`, `--augment`, `--cuts` and `Ensemble` in `detect/depth/mapnet.py`, the proxy `llama31` in `configs/detect_depth.yaml`.

All tests of the two days at a glance (each was written down with its pass condition before its numbers existed; tests 1 to 3 are in the block of 28 December above):

| Test | Question | Outcome |
|---|---|---|
| 1 | Does the map network with all layers beat the same network on the final layer only? | **passed** on all four datasets (full channels) |
| 2 | Does adding it to the first demo's verdict help on clean text? | **passed** (MAGE, RAID, Ghostbuster) |
| 3 | Does the centred zero-shot DEPTH score detect? | failed |
| 4 | Is a lower layer a substitute for the second model of Fast-DetectGPT and Binoculars? | failed as defined (it beats the one-model score, but comes close to two-model Binoculars only on MAGE) |
| 5 | Does a per-token network find where a model took over (machine part always at the end)? | failed (position alone did as well) |
| 6 | Does training with blanked and raised stretches make the network robust to edits? | failed |
| 7 | Does the tuned lens matter for the trained network? | no: the plain logit lens gives the same |
| 8 | Does the layer effect hold with Llama-3.1 and no tuned lens? | **passed** on 5 of 5 sets |
| 9 | With the machine part anywhere, do the layers find it? | **passed** (token AUROC 0.901 against 0.780) |
| 10 | Is the per-sentence view quiet on whole human texts? | failed by 0.1 points (10.1 % of sentences marked, limit 10 %) |
| 11 | Do learner essays in training remove the false alarms on other learner texts? | failed |
| 12 | Do the lower layers help when only 32 or 64 tokens are read? | failed (at 32 tokens no network detects anything; from 64 tokens they help, most at 128 to 192) |
| 13 | Does a level that knows the length of the text remove the false alarms on short human texts? | **passed** (MAGE 10.9 % -> 0.7 %, Lang-8 42.1 % -> 8.2 %, PELIC 30.8 % -> 4.1 %); the page now ranks trained DEPTH by length |
| 14 | Does training with cut texts help on short texts? | failed for whole short texts (-0.040); it helps a lot on the beginnings of long texts |
| 15 | Is resizing every text to 96 columns what makes the map network's score depend on length? | failed: a network that reads the tokens as they are depends on length just as much |
| 16 | Do the lower layers still help when the tokens are read as they are? | **passed** on 4 of 5 sets, with about half the gain of the resized design |
| 17 | And at full scale (three training datasets), against that stronger control? | **passed** on 5 of 5 sets: +0.03 to +0.06 AUROC |
| 18 | Does a network that reads the tokens as they are and is trained with cut copies do both jobs, beginnings and whole texts? | failed: beginnings much better on 5 of 5 sets (+0.03 to +0.12 at 64 tokens), but -0.007 on whole DetectRL-X texts and -0.026 on whole short MAGE texts |
| 19 | Is the layer effect general, or does a Llama proxy only help on texts by Llama models? | **passed**: positive for 51 of 53 writer models (sure for 47), and +0.03 in MAGE, RAID and FRESH without the Llama family; the proxy's relatives are where the layers add least |
| 20 | Do the lower layers stand in for kinship (the related proxy's advantage at the output shrinks when all layers are read)? | **passed** as defined in both cases; clean in one: on GPT-2 XL texts, Llama-2 goes from 0.817 to 0.929 against 0.971 for GPT-2-XL itself |
| 21 | Does trained DEPTH as a second opinion (it must confirm "possibly"; "likely" stands alone) remove most learner false alarms at a cost of at most 3 points of machine texts? | failed on MAGE (-4.7 points); TOEFL essays 41 % -> 13 %, the other four sets lose 0.3 to 2.3 points |
| 22 | Does the layer effect hold on FRESH with the third and oldest proxy, GPT-2-XL? | **passed**: +0.058 [+0.042, +0.077] (0.851 against 0.793), largest for the writers its final layer finds hard |
| 23 | Is the verdict strict on text beginnings because they break off in mid-sentence? | failed (4 of 6 cells; 5 required): ending at a sentence end lowers the false alarms by a third at 28 words (18 to 20 % instead of 28 %) and hardly at 60 to 100 words |
| rule of P1 | Which verdict for the demo? | `eb2_mean` on both versions of FRESH, no veto from the attack pools |

*FRESH: a test set that did not exist before.* 1,004 human texts (RAID documents that no file of ours had used, and Ghostbuster test texts with their original prompts), 8,030 texts written on 28 December for the same titles and prompts by eight open models (Phi-4-mini, SmolLM3, Qwen3-8B, Llama-3.1-8B, Granite-3.3, Qwen3.5-9B, Ministral-3-8B, Gemma-4-E4B), and 1,280 human texts polished by the same models. Every detector was frozen before the texts existed and scored them once.

- **FRESH as built gives the author away by layout, and so do RAID and Ghostbuster.** Its human texts carry hard line wraps and no blank lines, its machine texts blank lines and no wraps; a classifier of length and layout fitted inside FRESH reaches 0.991 (0.818 once the line breaks are gone; inside RAID 0.927 and 0.602). `fresh_flat.jsonl` is the same file with every line break turned into a space, and conclusions are drawn from it. The frozen detectors turned out not to need the layout: they lose about 0.01. The two encoders cannot see it at all, because DeBERTa's tokenizer reads a line break as a space.

| AUROC, machine against human texts | FRESH without line breaks | FRESH as built |
|---|---|---|
| Binoculars (Llama-2 pair) | 0.997 | 0.998 |
| `encoder` (MAGE only) | 0.851 | 0.851 |
| `enc:mrd` (encoder trained on MAGE, RAID, DetectRL-X) | 0.991 | 0.991 |
| `map:full_all` (MAGE only) | 0.943 | 0.954 |
| `map:full_final` (its final-layer control) | 0.867 | 0.877 |
| `map:lensct_all` (LensCT's three channels) | 0.866 | 0.879 |
| `map:w4_mrd` (map network trained on the three datasets) | 0.989 | 0.994 |
| `map:w4_md` (the same without RAID) | 0.988 | 0.991 |
| log-likelihood | 0.893 | 0.909 |
| `lfd@30` (layer contrast, zero-shot) | 0.931 | 0.930 |
| `depth_cr` (centred zero-shot DEPTH) | 0.414 | 0.421 |
| `eb_mean` (the first demo's verdict) | 0.971 | 0.977 |
| `ebm_mean` | 0.972 | 0.979 |
| `eb2_mean` (`enc:mrd` and Binoculars) | 0.999 | 0.999 |
| `ebm2_mean` (plus `map:w4_mrd`) | 0.999 | 0.999 |

- **The rule fixed in advance selects `eb2_mean` on both versions.** At the one threshold taken from the MAGE calibration texts it flags 5.0 % of the FRESH human texts and finds 99.5 % of the machine texts (`eb_mean`: 9.2 % and 91.1 %; `ebm2_mean`: 3.4 % and 99.6 %, within 0.005 of `eb2_mean` in AUROC, where the rule takes the smaller verdict). No verdict is vetoed by the attack pools.
- **Current open models are easy for Binoculars.** The Llama-2 pair alone reaches 0.997; the hardest writer is Gemma-4-E4B (Binoculars 0.987, `map:w4_mrd` 0.971, `map:full_all` 0.831, MAGE-only encoder 0.689). FRESH is therefore not where the detectors differ much; MAGE (Binoculars 0.666), DetectRL-X and edited text are.
- **Trained on the same MAGE texts, the layer map carries over to FRESH better than the fine-tuned encoder: 0.943 against 0.851.** The layer effect holds on text without line breaks (+0.076 over the final-layer control), and our channels stay ahead of LensCT's (+0.077).
- **Polished human texts are mostly not flagged:** `eb2_mean` flags 38 % of them (AUROC against untouched human texts 0.787; Binoculars 0.705, `map:w4_mrd` 0.742). For Ministral-3 the number is inflated: 108 of its 160 polished texts keep an assistant's opening sentence that the cleaning rule missed.

*Attacks and probe sets (the new detectors in the whole standard protocol).* Mean AUROC over the 27 attack pools: `eb_mean` 0.779, `ebm_mean` 0.793, `eb2_mean` 0.860, `ebm2_mean` 0.880; Binoculars alone 0.878, `map:w4_mrd` 0.866, `map:full_all` 0.785, `enc:mrd` 0.781, encoder 0.677.

- The map networks stay weak where the text was rewritten or heavily edited: MAGE paraphrase 0.50 (`full_all`) and 0.59 (`w4_mrd`), Ghostbuster with 200 word edits 0.25 to 0.54, where Binoculars keeps 0.85 to 0.96. On look-alike characters the three-dataset map network is the best single detector (RAID homoglyphs 0.91 to 0.93; Binoculars 0.51 to 0.89).
- **The map networks flag learner English.** Share of human texts above the 5 % threshold of the main human texts: Lang-8 52 % (`full_all`) and 41 % (`w4_mrd`), PELIC 36 % and 26 %, TOEFL 40 % and 23 %; the encoders 2 to 5 % on Lang-8 and PELIC, Binoculars 10 % and 14 %. A verdict that contains the map network inherits part of this (Lang-8: `eb2_mean` 6 %, `ebm2_mean` 10 %). This alone would speak against the map network as a verdict member.
- **Test 6, training with edits in mind: failed.** Blanking stretches of the map and raising 5 % of its tokens during training leaves the attack mean where it was (0.785 to 0.782 for `full_all`, 0.866 to 0.861 for `w4_mrd`; +0.03 was required) and the clean pools unchanged.

*RAID and Ghostbuster without line breaks (P13; `outputs/detect/results/flat_pools.md`).* RAID and Ghostbuster carry the same layout difference between human and machine texts as FRESH (length and layout alone, fitted inside the pool, give 0.927 on RAID as built and 0.602 after every line break is turned into a space; Ghostbuster 0.925 and 0.807). The frozen detectors were scored once on the flattened main pools. AUROC as built -> flattened:

| | RAID | Ghostbuster |
|---|---|---|
| encoder trained on three datasets (`enc:mrd`) | 0.986 -> 0.986 | 0.968 -> 0.968 |
| Binoculars | 0.873 -> 0.866 | 0.993 -> 0.992 |
| map network `w4_mrd` | 0.982 -> 0.972 | 0.990 -> 0.988 |
| map network `full_all` (trained on MAGE) | 0.964 -> 0.954 | 0.972 -> 0.964 |
| its final-layer control `full_final` | 0.912 -> 0.899 | 0.921 -> 0.905 |
| all layers minus final layer | +0.052 -> +0.054 [+0.049, +0.060] | +0.051 -> +0.059 [+0.053, +0.064] |
| verdict `eb2_mean` | 0.960 -> 0.959 | 0.994 -> 0.994 |
| `eb2_mean` at its fixed threshold: human texts flagged / machine texts found | 4.6 % / 84.9 % -> 4.9 % / 83.9 % | 5.7 % / 97.8 % -> 4.7 % / 97.2 % |

Nothing changes by more than 0.015, so no claim of this report rests on the layout of these two datasets; the encoders cannot see line breaks at all (their tokenizer turns them into spaces). The map networks lose about 0.01 on RAID, which is what the layout was worth to them.

*What the layers add, looked at three more ways.*

- **Test 4, layer contrast as a zero-shot score: failed as defined.** Fast-DetectGPT with readout 30 in place of a second model (`lfd@30`) beats one-model Fast-DetectGPT on all four samples of 1,000 texts (0.696 / 0.779 / 0.917 / 0.709 against 0.566 / 0.667 / 0.428 / 0.545, MAGE / RAID / Ghostbuster / DetectRL-X), but comes within 0.05 of two-model Binoculars only on MAGE (0.671 / 0.877 / 0.992 / 0.878). A shallower layer of the same model is a useful reference, not a replacement for the second model.
- **How deep one must read.** Map network on readouts 0 to 8: 0.889 / 0.925 / 0.811 / 0.636; 0 to 16: 0.923 / 0.941 / 0.913 / 0.721; 0 to 24: 0.952 / 0.950 / 0.955 / 0.703; all 33: 0.963 / 0.964 / 0.972 / 0.735; final only: 0.893 / 0.912 / 0.921 / 0.618. On MAGE, RAID and DetectRL-X the first quarter of the model, read through the lens, is about as good as the output of the whole model; the last eight readouts alone give 0.941 / 0.951 / 0.961 / 0.691.
- **A small proxy.** GPT-2-XL with the basic channels: all layers 0.930 / 0.934 / 0.904 / 0.647, final layer 0.880 / 0.927 / 0.802 / 0.464. The layer effect does not depend on Llama-2.

*Which words are machine-written.* **Test 5 failed.** On texts that start human and are continued by a model the networks never saw (979 texts), the per-token network with all layers reaches token-level AUROC 0.883 against 0.850 for its final-layer control (+0.033 [+0.027, +0.040]), but finds the hand-over only within 52 tokens in the median (30 were required), and "position in the text", a score without any model, reaches 0.888, because the machine part always came second. MIX2, with the machine part at the start, in the middle or at the end, is the fair version (below).

- **Test 9 passed: with the machine part anywhere, the layers are what finds it.** MIX2-test: the 979 FRESH human documents, part of each written by a model the networks never saw (Gemma-4-E4B, Ministral-3, Qwen3.5-9B, Granite-3.3), the machine part at the start (the model writes the opening for the given rest), in the middle (it fills a gap) or at the end, a third each; no line breaks; 2,889 texts, 1.13 million scored tokens, 46 % machine. Training: the same three layouts on MAGE training texts with three other writers.

| MIX2-test | token-level AUROC | start / middle / end | sentence-level AUROC | median error of the hand-over, tokens (start / end) |
|---|---|---|---|---|
| per-token network, all layers (`loc2_all`) | 0.901 [0.895, 0.906] | 0.912 / 0.883 / 0.907 | 0.911 | 13 / 39 |
| the same, final layer only (`loc2_final`) | 0.780 [0.770, 0.789] | 0.752 / 0.767 / 0.828 | 0.793 | 75 / 59 |
| log-likelihood in a window of 32 tokens | 0.659 | 0.598 / 0.661 / 0.731 | 0.683 | 59 / 142 |
| position in the text, no model | 0.485 | 0.058 / 0.477 / 0.889 | 0.465 | 132 / 139 |

  The difference between all layers and the final layer is +0.121 [+0.115, +0.128], about twice what the layers add at the level of whole texts, and it is the same for the four writers (0.897 to 0.905). Scored one text at a time, as the demo does, the number is the same (0.901; in the batch evaluation the last 30 tokens of a text are influenced by the padding of its batch). At the level of 95 % of the sentences of human calibration texts the network marks 74 % of the machine-written and 9 % of the human-written sentences of MIX2-test.

- **Test 10 failed by 0.1 points: on whole human texts the view marks one sentence in ten.** The test asked for at most 10 % of the sentences of the human FRESH texts above that level and at least 60 % for the machine texts of the five writers the network never saw (`outputs/detect/results/sentence_whole.md`, texts without line breaks, scored one at a time).

| Whole texts | sentences marked, human texts | human texts with no marked sentence | sentences marked, machine texts | machine texts with more than half marked |
|---|---|---|---|---|
| FRESH, five unseen writers | 10.1 % | 51.8 % | 83.5 % | 89.8 % |
| FRESH, the three writers of the network's training | (same human texts) | | 96.1 % | 99.5 % |
| FRESH, human texts polished by a model | | | 27.5 % | 15.2 % |
| MAGE main pool | 6.2 % | 72.2 % | 62.4 % | 51.6 % |
| DetectRL-X main pool | 12.7 % | 44.2 % | 67.0 % | 74.4 % |

  The demo page states these shares, so that one or two marked sentences in a long text are not read as a finding. Polished human texts look mostly human to the view, which fits what they are.
- **The per-token network is also a detector of whole texts, and on FRESH a strong one (descriptive, not a verdict candidate).** The mean of its token logits gives 0.996 [0.995, 0.997] on FRESH without line breaks and 0.994 for the five unseen writers (`map:w4_mrd` 0.989 and 0.983, Binoculars 0.997). On the older data it is below the map network trained there: MAGE 0.881 against 0.963, DetectRL-X 0.944 against 0.973. The likely reason for FRESH is its training data, 6,000 mixed texts with machine parts by three open models of 2024 and 2025, and not the per-token loss; the two were not separated. The layers carry this result too: the final-layer control `loc2_final` gives 0.959 on FRESH (difference +0.037 [+0.032, +0.043]), 0.940 for the unseen writers (+0.053), 0.800 on MAGE (+0.081) and 0.885 on DetectRL-X (+0.059).
- **What the verdict says about partly machine-written texts (P17, descriptive; `outputs/detect/results/verdict_mixed.md`).** The 2,889 test texts of MIX2 without line breaks: human FRESH documents in which a model the detectors never saw wrote the start, the middle or the end (49 % of the text on average). Verdict: the demo's, at its two levels. Last column: the per-sentence view marks at least a quarter of the scored sentences.

| Texts | n | verdict at "possibly" or above | verdict at "likely" | view marks a quarter of the sentences or more |
|---|---|---|---|---|
| human source documents | 979 | 5.8 % | 0.7 % | 12.0 % |
| mixed, all | 2,889 | 56.6 % | 29.1 % | 72.6 % |
| mixed, machine part at the start / in the middle / at the end | 975 / 935 / 979 | 62.7 / 44.4 / 62.3 % | 35.7 / 14.5 / 36.4 % | 80.3 / 65.9 / 71.3 % |
| mixed, under a third / a third to a half / more than half machine-written | 320 / 1,220 / 1,349 | 16.6 / 45.7 / 76.1 % | 2.5 / 13.0 / 50.0 % | 46.9 / 64.6 / 85.9 % |
| wholly machine-written, same four writers | 4,016 | 99.3 % | 96.9 % | 97.2 % |

  The verdict rates a text by how much of it a model wrote: it misses five of six texts in which a model wrote under a third. The per-sentence view marks about three times as many of those (46.9 % against 16.6 %) at twice the rate on the human documents (12.0 % against 5.8 %), so the two answer different questions and the page shows both. The rule fixed in advance (a sentence in the per-sentence box if the verdict flags fewer than half of the mixed texts) does not apply at 56.6 %; the demo README states the numbers under its known limits.

*Learner English (probe sets of human texts; `outputs/detect/results/learner_english.md` and `sentence_whole.md`).*

- **Test 11 failed: learner essays in training do not remove the false alarms on other learner texts.** At the level that 5 % of the MAGE calibration human texts exceed, `w4_mrd` flags 24.9 % of Lang-8, 13.9 % of PELIC, 12.1 % of the TOEFL essays of Liang et al. and 1.0 % of 300 held-out ETS essays. Trained with 700 ETS essays among its human texts it flags 26.2 %, 14.9 %, 15.4 % and 0.7 % (halving on Lang-8 and PELIC was required); the main pools and FRESH lose at most 0.002 AUROC.
- **The false alarms of the map network go with short texts, and learner texts are short.** Share of human texts flagged by `w4_mrd`, by length:

| Human texts | under 60 words | 60 to 119 | 120 to 249 | 250 and more |
|---|---|---|---|---|
| Lang-8 (learners) | 42.1 % | 24.6 % | 6.1 % | 0.0 % |
| PELIC (learners) | 30.8 % | 13.4 % | 4.6 % | 0.0 % |
| ETS essays (learners) | | | 4.5 % | 0.4 % |
| MAGE main pool | 10.9 % | 6.2 % | 1.6 % | 0.6 % |
| MAGE calibration texts | 10.3 % | 7.4 % | 1.4 % | 0.5 % |

  Long learner essays are not flagged; short learner texts are flagged four times as often as short native texts. The earlier statement that the map networks "flag learner English" (41 % of Lang-8 at the level of the Ghostbuster human texts) is therefore too broad: it holds for short learner texts.
- **The per-token network does not show this.** Its per-sentence view marks 2.1 to 5.4 % of the sentences of the four learner corpora (6 to 13 % in native human texts), and its mean token logit, used as a detector of whole texts at the same 5 % level, flags 1.9 % of Lang-8, 3.4 % of PELIC, 5.5 % of the TOEFL essays and none of the ETS essays. It pays elsewhere: it flags 34 % of the DetectRL-X human texts of 120 to 249 words and finds only 20 % of the MAGE machine texts under 60 words (map network 62 %).
- **The new verdict flags learner texts more often than the first demo's, and this was not part of the rule that chose it.** Share of human learner texts above the "possibly" / "likely" level of the demo (`outputs/detect/demo/calibration.json`, `outputs/detect/results/verdict_by_length.md`):

| Human texts by learners | texts | `eb2_mean` (current demo) | `eb_mean` (first demo) |
|---|---|---|---|
| TOEFL essays of Liang et al. (median 104 words) | 91 | 40.7 % / 12.1 % | 6.6 % / 0.0 % |
| PELIC | 1,000 | 14.2 % / 5.6 % | 3.5 % / 0.2 % |
| Lang-8 | 1,000 | 6.7 % / 1.4 % | 1.0 % / 0.1 % |
| ETS essays (median 316 words) | 1,000 | 2.1 % / 0.1 % | 0.0 % / 0.0 % |

  Both encoders score these texts alike (median z of the TOEFL essays +2.2 and +2.4; Binoculars +0.4); the difference is the level, 1.96 in the first demo and 1.42 now. The verdict was not changed on this evidence: the rule of P1 was fixed in advance and 91 texts are a small probe. The page and the README state the rates. On the MAGE human texts the verdict's false alarms do not depend on length (6 to 9 % in every length class).
- **Which of the two levels is the odd one (P16; `outputs/detect/results/verdict_levels.md`).** With Binoculars on the flattened learner texts, and with a third column: the current verdict with the level that 5 % of the human texts of flattened Ghostbuster exceed, a dataset the encoder never saw. Share at "possibly" or above:

| | first demo (level 1.96) | current demo (level 1.42) | current verdict, level from Ghostbuster (1.46) | current demo at "likely" (1.89) |
|---|---|---|---|---|
| human texts: MAGE / DetectRL-X / RAID / Ghostbuster / FRESH | 1.3 / 11.8 / 2.2 / 0.3 / 2.4 % | 7.9 / 6.9 / 5.6 / 6.2 / 5.8 % | 7.2 / 6.1 / 5.1 / 5.0 / 5.3 % | 1.5 / 1.7 / 1.0 / 0.4 / 0.8 % |
| learner texts: TOEFL essays / PELIC / Lang-8 / ETS | 6.6 / 3.5 / 1.0 / 0.0 % | 40.7 / 13.5 / 4.8 / 1.9 % | 37.4 / 12.7 / 4.3 / 1.7 % | 12.1 / 5.8 / 0.6 / 0.1 % |
| machine texts found: MAGE / DetectRL-X / RAID / Ghostbuster / FRESH | 47.4 / 47.5 / 73.6 / 82.6 / 87.3 % | 61.1 / 96.4 / 84.7 / 97.6 / 99.6 % | 59.8 / 95.8 / 84.1 / 97.3 / 99.5 % | 50.1 / 81.8 / 76.5 / 90.6 / 98.2 % |

  An earlier version of this paragraph said that the level fell because the three-dataset encoder is surer about the human texts of its own datasets, and that a level from outside data would be higher. The table refutes that: the level from a dataset the encoder never saw is the same (1.46), and the current level is an honest 5 to 8 % on all five sets, the two unseen ones included. The first demo's level was the odd one: its MAGE-only encoder scored the DetectRL-X human texts high, those texts were in the calibration pool, and the pooled level landed where only 0.3 to 2.4 % of the human texts of the other four sets were flagged. That caution spared the learner essays and cost half of the machine texts of MAGE and DetectRL-X. So the learner-essay rate is not a calibration artefact: at any honest 5 % level this pair of detectors puts about 40 % of the TOEFL essays above it. The choice is between the columns: the current verdict; the first demo; or the current verdict acted on only at "likely", which flags 0.4 to 1.7 % of native human texts and 12 % of the TOEFL essays and still finds more machine texts in every set than the first demo did at "possibly". It is left to the user; nothing was changed.

- **The verdict is for whole texts: on the beginning of a long human text it is two to five times too strict (P19; `outputs/detect/results/verdict_cut.md`).** 400 human and 400 machine texts of at least 256 tokens from FRESH (no set of the encoder) and from MAGE, cut after 48, 96 and 160 tokens at the end of a word, scored by both members on the GPU.

| | first 48 tokens (about 35 words) | first 96 (about 70) | first 160 (about 110) | the same texts whole (about 300) |
|---|---|---|---|---|
| human texts at "possibly" or above: FRESH / MAGE | 25.2 / 27.0 % | 17.5 / 18.8 % | 11.8 / 14.2 % | 6.0 / 5.5 % |
| human texts at "likely": FRESH / MAGE | 10.5 / 14.0 % | 4.2 / 7.0 % | 3.0 / 2.8 % | 1.0 / 0.5 % |
| machine texts found: FRESH / MAGE | 93.8 / 55.2 % | 98.8 / 67.8 % | 99.8 / 71.5 % | 99.8 / 72.8 % |
| median z of the human texts, encoder / Binoculars | +2.5 / -0.5 | +2.0 to +2.2 / -0.3 | +0.9 to +1.0 / -0.3 | -0.4 to -0.6 / -0.15 |

  The cause is the encoder: it reads a human text that stops early as machine-written, and Binoculars does not move. Whole short texts are a different case, as for trained DEPTH: whole human MAGE texts under 60, 120 and 250 words are at "possibly" or above 7.8 %, 8.7 % and 9.2 % of the time. The rule fixed in advance (more than 10 % of the human texts of either set at one of the three lengths) is met at all three. A second run with longer cuts (`verdict_cut_longer.md`; the sources with at least 384 tokens, cut after 208 and 256 tokens) shows where it ends: at a median of 141 to 150 words 8.6 % of the human texts of both sets are at "possibly" or above, at 174 to 185 words 8.6 % and 7.9 %, whole 6.1 % and 4.1 %; the encoder's median z-score falls from +2.6 at 35 words to +0.5 at 150 and 0 to +0.2 at 180. So the page now adds a note to every text under 150 words: if this is a part of a longer text, paste the whole text, with these rates. The verdict and its levels are unchanged. Why the encoder does this was looked at in two ways. Test 23 (`verdict_cut_sentences.md`): the same texts cut at the end of a sentence are rated a little less strictly (17.6 and 20.1 % instead of 27.5 and 28.6 % at about 28 words, 12.6 and 18.6 % instead of 17.1 and 18.8 % at about 60, 8.9 and 13.0 % instead of 11.8 and 14.2 % at about 100), so a text that breaks off in mid-sentence looks more machine-like to the encoder (machine texts are found less often too, 81 and 37 % instead of 94 and 55 % at the shortest length), but that is a part of the effect and not its cause; the test asked for 5 of 6 cells and got 4. And a count in the encoder's training texts: under 120 words RAID has 415 machine and 60 human texts, DetectRL-X has none, and the short human texts of MAGE are sentence completions, summaries, answers and reviews, so a short text in the register of an article or essay is almost always machine-written there. That the encoder learned length within a kind of text is the reading that fits; it was not tested as such **[inference]**. RAID is not needed for it: the first demo's encoder, trained on MAGE only, puts the same human beginnings almost as high (median z +2.2 against +2.5 at 35 words; `verdict_cut_first_demo.md`). The first demo's verdict stays under 10 % on beginnings (6.5 and 8.8 % at 35 words, 2.8 and 4.2 % at 70, against 3.2 and 0.5 % for the whole texts) only because its level is higher everywhere, and it finds 27 % instead of 55 % of the machine beginnings of that length in MAGE.
- **A fourth choice, measured: trained DEPTH as a second opinion (P26; `outputs/detect/results/second_opinion.md`).** Rule R2: a text is flagged if the verdict says "likely", or if it says "possibly" and the trained DEPTH score is above the level that 5 % of human texts of the same length exceed. R1 asks for the confirmation at both levels. A text too short for trained DEPTH is judged by the verdict alone.

| | page today ("possibly" or above) | "likely" only | R1 | R2 |
|---|---|---|---|---|
| TOEFL essays / PELIC / Lang-8 / ETS flagged | 40.7 / 13.5 / 4.8 / 2.3 % | 12.1 / 5.8 / 0.6 / 0.0 % | 5.5 / 5.6 / 1.0 / 0.0 % | 13.2 / 8.4 / 1.4 / 0.0 % |
| native human texts flagged: MAGE / DetectRL-X / RAID / Ghostbuster / FRESH | 7.9 / 6.9 / 5.6 / 6.2 / 5.8 % | 1.5 / 1.7 / 1.0 / 0.4 / 0.8 % | 1.7 / 3.5 / 1.8 / 1.6 / 1.9 % | 2.8 / 3.9 / 2.3 / 1.7 / 2.4 % |
| machine texts found: MAGE / DetectRL-X / RAID / Ghostbuster / FRESH | 61.1 / 96.4 / 84.7 / 97.6 / 99.6 % | 50.1 / 81.8 / 76.5 / 90.6 / 98.2 % | 48.2 / 93.4 / 76.7 / 94.5 / 96.7 % | 56.4 / 95.2 / 82.4 / 96.8 / 99.3 % |

  **Test 21 failed**: it asked that R2 flag at most 20 % of the TOEFL essays (13.2 %, met) and lose at most 3 points of machine texts on every set (MAGE loses 4.7, not met; the others 0.3 to 2.3). The table still changes the open decision. R2 is better than "likely only" on every row of machine texts (6 points more in MAGE and RAID, 13 more in DetectRL-X) for 1 point more TOEFL essays, and against the page today it halves the false alarms on native texts and cuts the TOEFL rate by two thirds. It works because trained DEPTH and the verdict err on different human texts: alone, at its level by length, trained DEPTH is above the level for 8 to 18 % of the long human texts of four sets, but it confirms few of the essays that the verdict rates "possibly". This would be the first role of the project's own method inside the verdict. On the beginnings of long texts (P19's texts; `second_opinion_cut.md`) R2 behaves almost like "likely only": human beginnings flagged 12 to 15 % at about 35 words, 5 to 8 % at 70 and 4 to 5 % at 110 (today 25 to 27 %, 18 to 19 %, 12 to 14 %), machine beginnings found in MAGE 37 / 57 / 66 % (today 55 / 68 / 72 %), because trained DEPTH has too little to read in 48 to 96 tokens to confirm much. The learner texts were read without their line breaks for both the verdict and trained DEPTH, as the demo reads them (a second readout; with the line breaks the cells differ by at most 0.3 points, and trained DEPTH alone flags Lang-8 24.3 % instead of 24.9 % and PELIC 11.1 % instead of 13.9 %, so its false alarms on learner English are not an effect of layout). It was measured only; the product's verdict was not changed, and which rule it should use is the user's decision.

*How much of a text trained DEPTH needs (P18; `outputs/detect/results/prefix.md`).* The proxy reads from left to right, so the first n rows of a stored readout are the readout of the text cut after n tokens (surprisal, rank, entropy and variance at a token depend on that token and the ones before it). A text can therefore be scored at any length on the CPU; on real readouts the map of the first 64 tokens equals the map of the cut readout exactly. Texts with at least 256 scored tokens of MAGE, DetectRL-X, FRESH and RAID (the last two without line breaks), each cut to its first n tokens. Cells: MAGE / DetectRL-X / FRESH / RAID.

| AUROC when only the first n tokens are read | 32 | 64 | 128 | 256 | whole |
|---|---|---|---|---|---|
| `w4_mrd` (the page's map network) | 0.49 / 0.52 / 0.54 / 0.57 | 0.64 / 0.53 / 0.61 / 0.73 | 0.89 / 0.72 / 0.89 / 0.91 | 0.98 / 0.94 / 0.99 / 0.96 | 0.99 / 0.98 / 0.99 / 0.97 |
| `w4_mrd_cut` (trained with a cut copy of every text) | 0.55 / 0.71 / 0.72 / 0.72 | 0.74 / 0.77 / 0.84 / 0.84 | 0.92 / 0.87 / 0.95 / 0.93 | 0.98 / 0.96 / 0.99 / 0.97 | 0.99 / 0.98 / 0.99 / 0.97 |
| per-token network `loc2_all`, mean token logit (sample of about 1,400 to 1,500 texts per set) | 0.59 / 0.66 / 0.82 / 0.77 | 0.77 / 0.82 / 0.91 / 0.86 | 0.93 / 0.93 / 0.98 / 0.93 | 0.98 / 0.95 / 0.99 / 0.95 | 0.99 / 0.95 / 0.99 / 0.95 |
| all layers minus final layer (`full_all`, `full_final`, trained on MAGE) | -0.016 / +0.033 / -0.014 / -0.044 | +0.054 / +0.098 / +0.048 / -0.001 | +0.116 / +0.154 / +0.107 / +0.046 | +0.096 / +0.167 / +0.094 / +0.049 | +0.053 / +0.112 / +0.069 / +0.046 |

- **The map network needs about 130 tokens of the beginning of a text; the per-token network about half.** At 32 tokens the map network is at chance on all four sets, and on Ghostbuster without line breaks too (`w4_mrd` 0.51 at 32 tokens, 0.61 at 64, 0.88 at 128; per-token network 0.81, 0.91, 0.97). The per-token network reads tokens as they are (the map network stretches a short text to 96 columns) and reaches at 64 tokens what the map network reaches at about 128.
- **Test 12 failed: at 32 tokens the lower layers add nothing, because nothing is detected there.** The test asked for an interval above zero at 32 and at 64 tokens on 3 of 5 sets; only DetectRL-X has both (+0.033 [+0.022, +0.045] and +0.098 [+0.088, +0.109]). The fifth set, Ghostbuster without line breaks, was added at 08:10 and shows the same picture as the other three: -0.019 [-0.033, -0.006] at 32 tokens, +0.079 [+0.065, +0.092] at 64. At 64 tokens four of five sets are above zero. The gain of the lower layers is largest at 128 to 192 tokens, about twice the gain on whole texts in MAGE (+0.116 against +0.053).
- **Length itself causes the false alarms of the map network.** P15 could only say that they go with short texts. Here the same human texts are read at several lengths. Share above the level that 5 % of the whole MAGE calibration human texts exceed (`w4_mrd`):

| Human texts of at least 256 tokens, read up to | 32 | 64 | 128 | 256 | whole |
|---|---|---|---|---|---|
| one level for all lengths | 47 / 53 / 50 / 51 % | 42 / 48 / 47 / 44 % | 9 / 11 / 11 / 9 % | 1 / 4 / 2 / 2 % | 1 / 4 / 2 / 2 % |
| the level of that length (5 % of the calibration texts cut to it) | 7 / 8 / 7 / 7 % | 4 / 7 / 6 / 5 % | 7 / 9 / 9 / 7 % | 8 / 16 / 13 / 13 % | 7 / 18 / 9 / 11 % |

  The level that 5 % of the calibration human texts exceed is +3.6 to +3.9 logits when they are cut to 20 to 64 tokens, +1.1 at 128, -1.1 at 256; for whole texts of all lengths together it is +0.87. One level for all lengths was 5 % only on average: about 11 % for short and 0.6 % for long MAGE texts.
- **Test 13 passed: with the level of its own length, `w4_mrd` flags 0.7 % of the MAGE human texts under 60 words (10.9 % before), 8.2 % of Lang-8 (42.1 %) and 4.1 % of PELIC (30.8 %);** the bar was 10 % in each. What it costs: short machine texts are found less often (MAGE under 60 words 61.7 % -> 20.1 %, 60 to 119 words 74.7 % -> 59.8 %), and long texts get a lower level than before, so more of them are flagged on both sides (250 words and more: machine texts 86 to 97 % -> 94 to 99 %, human texts 0.6 to 1.7 % -> 5.8 % in MAGE and 8 to 12 % in the three other sets). Over all lengths the human texts flagged go from 4.3 % to 4.8 % (MAGE), 4.5 % to 18.1 % (DetectRL-X), 2.0 % to 8.8 % (FRESH), 2.1 % to 10.3 % (RAID), 24.9 % to 10.5 % (Lang-8), 13.9 % to 7.6 % (PELIC).
- **What test 13 does not show.** The level comes from long texts that were cut, and those score higher than whole texts of the same length. For whole short texts it is therefore stricter than 5 % (0.7 % in MAGE), and that strictness is part of why the learner texts fall under 10 %. Lang-8 is still flagged about ten times as often as native short texts at the same level (8.2 % against 0.7 %; with one level 42.1 % against 10.9 %): a difference between kinds of writers remains. `w4_mrd` also separates whole short MAGE texts well (AUROC 0.858 under 60 words) and beginnings of long texts not at all (0.49 at 32 tokens): it knows what the short texts of its training sets look like, and a cut text is not one of them.
- **The page now ranks the trained DEPTH score among human texts cut to the length of the text in hand** (the change fixed in advance for a passed test 13; `map_by_length` in `outputs/detect/demo/calibration.json`). The verdict and its thresholds are unchanged.
- **Test 14 failed: training with cut texts does not help on whole short texts.** `w4_mrd_cut` reaches 0.818 on the MAGE texts under 60 words, `w4_mrd` 0.858 (-0.040 [-0.054, -0.026]); the pools lose at most 0.003. It does what it was trained for (table above: 0.71 to 0.72 instead of 0.52 to 0.57 at 32 tokens on three sets), and its score depends less on length (21 to 28 % of the human texts cut to 24 to 64 tokens above one fixed level, instead of 40 to 53 %). One network was not best at both kinds of short text. The page keeps `w4_mrd`.

*Trained DEPTH without resizing (P20; `outputs/detect/results/toknet.md`).* The map network resizes every text to 96 columns; the per-token network does not, and its score depends much less on length. To see whether the resizing is the reason, a network that differs from the map network in this one way: the same numbers per token, four dilated convolutions over the tokens as they are, then the mean and the maximum over the tokens, one label per text (`detect/depth/toknet.py`). Trained on the 12,000 MAGE texts of the reduced design, like the resized pair `r_l2t_all` / `r_l2t_final`; five seeds each. AUROC on whole texts (1,000 texts of each main pool, 2,004 of FRESH without line breaks):

| | MAGE | RAID | Ghostbuster | DetectRL-X | FRESH |
|---|---|---|---|---|---|
| tokens as they are, all layers (`tok_all`) | 0.953 | 0.960 | 0.942 | 0.744 | 0.944 |
| tokens as they are, final layer (`tok_final`) | 0.914 | 0.945 | 0.942 | 0.665 | 0.915 |
| resized, all layers (`r_l2t_all`) | 0.948 | 0.953 | 0.962 | 0.700 | 0.930 |
| resized, final layer (`r_l2t_final`) | 0.878 | 0.905 | 0.918 | 0.596 | 0.872 |
| all minus final, tokens as they are | +0.039 [+0.026, +0.053] | +0.015 [+0.006, +0.025] | +0.000 [-0.011, +0.010] | +0.079 [+0.057, +0.102] | +0.029 [+0.022, +0.037] |
| all minus final, resized | +0.070 [+0.052, +0.089] | +0.048 [+0.034, +0.061] | +0.044 [+0.032, +0.058] | +0.104 [+0.078, +0.129] | +0.059 [+0.049, +0.069] |
| tokens as they are minus resized, all layers | +0.005 [-0.004, +0.014] | +0.008 [+0.001, +0.015] | -0.020 [-0.028, -0.012] | +0.043 [+0.025, +0.063] | +0.014 [+0.007, +0.020] |

- **Test 16 passed, and it qualifies tests 1 and 8: the lower layers help without the resizing on 4 of 5 sets, by about half as much.** The final layer read token by token is a stronger control than the resized final layer (0.914 against 0.878 on MAGE, 0.665 against 0.596 on DetectRL-X), so part of the layer effect measured with the map network is owed to the resizing, which costs the final-layer control more than the all-layer network. On Ghostbuster the gain is gone. When the claim "the layers below the output add something" is made against a strong final-layer baseline, these are the numbers to quote: +0.04, +0.02, 0.00, +0.08, +0.03.
- **Test 15 failed: the resizing is not what makes the score depend on length.** At one fixed level the network without resizing flags 43 to 47 % of the long human texts cut to 32 tokens (resized: 38 to 44 %) and 23 to 32 % at 64 tokens (29 to 32 %); the test asked for half. The networks with all layers are the ones that depend on length: the final-layer networks flag 15 to 21 % (tokens as they are) and 23 to 37 % (resized) at 32 tokens. So the cause lies in what the lower layers show at the start of a text, where the proxy has little context, learned from whole texts in which position and label are not independent. The per-token network was trained on texts whose machine part can be anywhere; that is why its level holds on cut texts.
- **Reading the tokens as they are is the better design for short input.** On the beginnings of long texts it reaches 0.750 / 0.584 / 0.722 / 0.832 at 64 tokens (MAGE / DetectRL-X / FRESH / RAID; resized: 0.634 / 0.514 / 0.572 / 0.705) and 0.939 / 0.690 / 0.866 / 0.915 at 128 tokens (0.896 / 0.610 / 0.829 / 0.887); on whole texts it is ahead on three sets, level on MAGE and behind on Ghostbuster (-0.020). The page keeps the resized network `w4_mrd`, which was trained on three datasets and carried through the whole standard protocol; a three-dataset network without resizing was not trained.

*The layer effect at full scale against the strong control (P21; `outputs/detect/results/toknet_full.md`).* Because test 16 halves the layer effect in the reduced design, the same pair was trained like the page's network: on the training texts of MAGE, RAID and DetectRL-X (35,071 texts, a tenth of the groups held out, five seeds). RAID and Ghostbuster without line breaks, because these networks see RAID in training.

| | MAGE | RAID | Ghostbuster | DetectRL-X | FRESH |
|---|---|---|---|---|---|
| tokens as they are, all layers (`tok_mrd_all`) | 0.951 | 0.977 | 0.983 | 0.977 | 0.993 |
| tokens as they are, final layer (`tok_mrd_final`) | 0.920 | 0.948 | 0.947 | 0.917 | 0.965 |
| all layers minus final layer | +0.031 [+0.026, +0.036] | +0.029 [+0.026, +0.033] | +0.036 [+0.032, +0.039] | +0.060 [+0.056, +0.064] | +0.028 [+0.024, +0.033] |
| the page's resized network `w4_mrd`, same training texts | 0.963 | 0.972 | 0.988 | 0.973 | 0.989 |
| tokens as they are minus resized | -0.012 [-0.016, -0.009] | +0.006 [+0.004, +0.008] | -0.005 [-0.007, -0.003] | +0.005 [+0.003, +0.006] | +0.004 [+0.002, +0.006] |

- **Test 17 passed on 5 of 5 sets (4 were required): against the strongest final-layer control of this project, trained on three datasets, the layers below the output add 0.03 to 0.06 AUROC, on Ghostbuster too.** This is the number to quote for the main claim. The earlier figures (+0.05 to +0.13 with the resized pair) overstate it, because resizing weakens the final-layer control.
- On whole texts the two designs are level (within 0.012 either way). On the beginnings of long texts the network without resizing is clearly ahead: at 64 tokens 0.76 / 0.82 / 0.76 / 0.73 / 0.81 against 0.64 / 0.73 / 0.59 / 0.54 / 0.59 for `w4_mrd`, at 128 tokens 0.95 / 0.93 / 0.92 / 0.90 / 0.95 against 0.91 / 0.91 / 0.88 / 0.74 / 0.90. Its score depends on length as much as the resized one's.
- At one fixed level the network without resizing is the more cautious on long texts (0.3 to 0.8 % of the human texts of the four other sets flagged, 58 to 85 % of the machine texts found; `w4_mrd` 1.3 to 4.5 % and 84 to 92 %), because for both networks the level is set by the short calibration texts. It flags fewer learner texts (Lang-8 11.9 % against 24.9 %, TOEFL essays 3.3 % against 12.1 %), but still about a third of those under 60 words.
- Not done: a calibration by length, the standard protocol and the attack pools for this network. The page keeps `w4_mrd`. The combination that this bullet first recommended for a next version (tokens as they are, trained with cut copies) was then tested; see the next paragraph.

*One network for whole texts and for beginnings (P23; `outputs/detect/results/toknet_cut.md`).* `tok_mrd_cut` is `tok_mrd_all` with every training text entering a second time, cut to a random length (log-uniform between 20 tokens and its own length). Test 18 asked for three things at once: better on the beginnings of long texts at 64 tokens on 4 of 5 sets, on no set more than 0.005 worse on whole texts, and not more than 0.01 worse on the whole MAGE texts under 60 words.

| AUROC | MAGE | RAID | Ghostbuster | DetectRL-X | FRESH | whole MAGE texts under 60 words |
|---|---|---|---|---|---|---|
| first 32 tokens: trained with cut copies / without / `w4_mrd` | 0.61 / 0.53 / 0.47 | 0.79 / 0.72 / 0.56 | 0.87 / 0.67 / 0.51 | 0.81 / 0.59 / 0.51 | 0.82 / 0.70 / 0.55 | |
| first 64 tokens: trained with cut copies / without / `w4_mrd` | 0.81 / 0.76 / 0.64 | 0.86 / 0.82 / 0.73 | 0.85 / 0.76 / 0.59 | 0.85 / 0.73 / 0.54 | 0.87 / 0.81 / 0.59 | |
| at 64 tokens, with cut copies minus without | +0.048 [+0.034, +0.063] | +0.034 [+0.019, +0.049] | +0.084 [+0.068, +0.100] | +0.120 [+0.103, +0.137] | +0.058 [+0.032, +0.087] | |
| whole texts: trained with cut copies / without / `w4_mrd` | 0.952 / 0.951 / 0.963 | 0.976 / 0.977 / 0.972 | 0.981 / 0.983 / 0.988 | 0.970 / 0.977 / 0.973 | 0.990 / 0.993 / 0.989 | 0.746 / 0.772 / 0.858 |
| whole texts, with cut copies minus without | +0.001 | -0.001 | -0.002 | -0.007 [-0.008, -0.006] | -0.002 | -0.026 [-0.039, -0.011] |

- **Test 18 failed: the first part is met on 5 of 5 sets, the other two are not** (-0.007 on whole DetectRL-X texts, -0.026 on whole short MAGE texts).
- What it shows is still useful. Cut copies teach a network to read the beginning of a long text: at 32 tokens this is the first of our networks that detects anything on four of the five sets, and the same human texts cut to 32 tokens are above the fixed level 34 to 44 % of the time instead of 56 to 61 % (at 64 tokens 12 to 19 % instead of 18 to 29 %; `w4_mrd` 41 to 49 %).
- A whole short text is not the beginning of a long one. Both cut-trained networks lose on whole short MAGE texts (test 14: -0.040 resized; here -0.026), and the resized network `w4_mrd`, the worst on beginnings, is the best there (0.858 against 0.772 and 0.746). So no single network of this project is best for both. For a next version: tokens as they are and cut copies for views of a part of a text (per sentence, first paragraph); for short whole texts, short whole texts in training, or the level by length that the page already has.

*Is the layer effect a matter of kinship between proxy and writer? (P24; `outputs/detect/results/layer_gain_by_writer.md`)* Test 17 pooled all machine texts of a set. A sceptic's reading of DEPTH is that a Llama proxy settles early on what a Llama wrote, and that the lower layers help only there. The five pools have 53 writer cells (MAGE 28, RAID 11, Ghostbuster 2, DetectRL-X 4, FRESH 8), six of them from the Llama family; the proxy is Llama-2-7B-chat. Each cell: that writer's texts against all human texts of the pool, `tok_mrd_all` minus `tok_mrd_final` (the full-scale networks of P21), paired bootstrap over groups.

| All layers minus final layer | MAGE | RAID | FRESH |
|---|---|---|---|
| all writers | +0.031 [+0.026, +0.036] | +0.029 [+0.026, +0.033] | +0.028 [+0.024, +0.033] |
| Llama family (LLaMA 7B to 65B; Llama-2-70B-chat; Llama-3.1-8B) | +0.004 [-0.006, +0.015] | +0.007 [+0.005, +0.010] | +0.003 [+0.001, +0.004] |
| all other writers | +0.034 [+0.029, +0.040] | +0.032 [+0.028, +0.036] | +0.032 [+0.027, +0.037] |
| final layer alone: Llama family / other writers | 0.912 / 0.921 | 0.991 / 0.943 | 0.997 / 0.960 |

- **Test 19 passed.** The gain is positive in 51 of the 53 writer cells (43 were required) and its interval is above zero in 47 (27 were required); without the Llama-family writers it stays at +0.03 in all three pools that have them. Outside the family it is positive in 47 of 47 cells and sure in 45.
- **The kinship reading is refuted in the strong sense: the proxy's relatives are where the lower layers add least.** For the two Llama chat models the final layer alone is at 0.991 and 0.997 and little is left to gain. For the four LLaMA base models in MAGE that is not the reason: the final layer is at 0.87 to 0.93 and the lower layers add nothing (-0.004 to +0.014, no interval above zero). The reason was not tested; a guess is that the output probabilities of a related proxy already carry what its lower layers could say about such a text **[inference]**.
- The gain goes with how hard a writer is for the final layer (rank correlation -0.67 over the 53 cells): the lower layers close a median 66 % of what the final-layer network leaves to 1.0. Largest gains: Cohere in RAID +0.085, Gemma-4 in FRESH +0.084, Gemini-2.5-flash in DetectRL-X +0.079, Claude in Ghostbuster +0.064, the OPT models and BLOOM in MAGE +0.05 to +0.09.
- By domain the gain is positive in all 34 cells with enough human texts (interval above zero in 31). In RAID it is larger for sampled text (+0.049; with repetition penalty +0.033) than for greedy text (+0.013; +0.020), again in the order of how hard the final layer finds them (0.896, 0.961, 0.979, 0.975).
- The resized pair trained on MAGE only gives the same answer: positive with an interval above zero in all 53 writer cells.
- **Test 22 passed (P27; `outputs/detect/results/third_proxy_fresh.md`): the layer effect on FRESH with the third proxy.** GPT-2-XL (2019, 1.5 billion parameters) reading 2,004 FRESH texts without line breaks, written in December 2026 by models none of which is its relative; map networks with surprisal and log-rank, trained on MAGE: all layers 0.851, final layer 0.793, +0.058 [+0.042, +0.077]. The Llama-2 pair of the same design on the same texts: 0.901 and 0.878, +0.023 [+0.013, +0.034]. By writer the GPT-2-XL gain is +0.11 to +0.17 for Gemma-4, Qwen3.5 and Ministral-3, where its final layer is at 0.55 to 0.63, and about zero for the four writers where it is above 0.93.
- **Test 20 (P25; `outputs/detect/results/kinship.md`): the same pattern, predicted in advance for a second proxy.** If the lower layers add least for a proxy's relatives because its output already detects them, then the related proxy's advantage should exist at the final layer and shrink with all layers. RAID main pool, pairs of the same design trained on the same MAGE texts with GPT-2-XL and with Llama-2 as proxy; D is the related proxy's lead over the foreign one on the writer's own texts, minus its lead on the ten other writers.

| RAID texts by | read by | final layer | all layers | D(final) | D(all) | D(all) minus D(final) |
|---|---|---|---|---|---|---|
| GPT-2 XL (798) | GPT-2-XL (itself) / Llama-2 | 0.971 / 0.817 | 0.969 / 0.929 | +0.117 [+0.102, +0.132] | +0.049 [+0.039, +0.060] | -0.068 [-0.080, -0.055] |
| Llama-2-70B-chat (800) | Llama-2-7B-chat / GPT-2-XL | 0.981 / 0.973 | 0.988 / 0.972 | +0.067 [+0.058, +0.075] | +0.014 [+0.007, +0.022] | -0.053 [-0.062, -0.043] |
| the other writers, for comparison | GPT-2-XL / Llama-2 | 0.922 / 0.885 | 0.930 / 0.939 | | | |

  The test passed as defined in both cases, but only the first is the clean picture: at the output GPT-2-XL is 0.15 ahead of Llama-2 on its own texts, and Llama-2's lower layers take back 0.11 of that. In the second case both proxies are near the ceiling and D shrinks because Llama-2's lower layers gain 0.068 on the other writers and 0.007 on its relative's texts. A third, descriptive case (125 Llama-3.1 texts of FRESH read by Llama-3.1 and Llama-2) is at the ceiling for both proxies and shows nothing. What holds throughout: a proxy's lower layers add little on texts by its own model or family and most on texts by unrelated writers, which is the case a detector meets in use. That the lower layers make a foreign proxy nearly as good as the writer's own model rests on one case.

*Which lens, which proxy (reduced design: the map network trained on 12,000 MAGE training texts, tested on 1,000 texts of each main pool and on 2,004 texts of FRESH without line breaks; `outputs/detect/results/wave3.md`).*

- **Test 7: the tuned lens does not matter for trained DEPTH.** The test asked whether the network on tuned-lens readouts beats the same network on plain logit-lens readouts (the model's own final norm and unembedding applied to every layer, nothing trained) with an interval above zero on at least 3 of 5 test sets. It does on none.

| AUROC | MAGE | RAID | Ghostbuster | DetectRL-X | FRESH, no line breaks |
|---|---|---|---|---|---|
| tuned lens, all layers | 0.948 | 0.953 | 0.962 | 0.700 | 0.930 |
| logit lens, all layers | 0.947 | 0.953 | 0.957 | 0.727 | 0.931 |
| final layer only (needs no lens) | 0.878 | 0.905 | 0.918 | 0.596 | 0.872 |
| tuned minus logit | +0.001 [-0.009, +0.012] | -0.000 [-0.009, +0.008] | +0.005 [-0.003, +0.012] | -0.027 [-0.047, -0.007] | -0.001 [-0.007, +0.006] |
| logit lens, all layers minus final | +0.069 | +0.048 | +0.039 | +0.131 | +0.059 |

  The layer effect is the same with either lens. For the method this is a simplification: a tuned lens takes hours of training per proxy model and exists for few models, the logit lens comes with every model. The zero-shot DEPTH statistics of the earlier sections were defined on the tuned lens and are not affected by this result; it concerns the trained network only.
- **Test 8 passed: the layer effect holds with a 2024 proxy that has no tuned lens.** Llama-3.1-8B-Instruct, plain logit lens, the same network trained on 6,000 MAGE texts; the test asked for all layers above the final layer with an interval above zero on at least 3 of 5 sets, and it is so on all 5.

| AUROC (6,000 training texts) | MAGE | RAID | Ghostbuster | DetectRL-X | FRESH, no line breaks |
|---|---|---|---|---|---|
| Llama-3.1, logit lens, all layers | 0.942 | 0.939 | 0.927 | 0.668 | 0.933 |
| Llama-3.1, final layer only | 0.860 | 0.917 | 0.830 | 0.617 | 0.907 |
| all layers minus final | +0.081 [+0.062, +0.100] | +0.022 [+0.008, +0.036] | +0.096 [+0.077, +0.117] | +0.051 [+0.019, +0.085] | +0.026 [+0.016, +0.035] |
| Llama-2, tuned lens, all layers | 0.937 | 0.944 | 0.957 | 0.675 | 0.915 |
| Llama-3.1 minus Llama-2, all layers | +0.005 | -0.005 | -0.031 [-0.044, -0.016] | -0.007 | +0.018 [+0.007, +0.029] |

  The newer proxy is not better overall: ahead on FRESH (also without the texts Llama-3.1 itself wrote, 0.924 against 0.905), behind on Ghostbuster. With GPT-2-XL from the first wave the layer effect is now shown for three proxies and two lenses.

- **A second proxy adds little (P22, descriptive; `outputs/detect/results/two_proxies.md`).** The mean of two map networks gains about 0.005 to 0.01 AUROC over its better member whatever the two read: Llama-3.1 with Llama-2, trained on the same 6,000 texts, +0.016 / +0.012 / +0.007 / +0.012 / +0.009 (MAGE / RAID / Ghostbuster / DetectRL-X / FRESH; the DetectRL-X interval includes zero); one proxy read through two lenses +0.009 / +0.008 / +0.004 / -0.001 / +0.007. Llama-2 with GPT-2-XL on the main pools: +0.012, +0.011, -0.005, -0.021. The proxies mostly see the same thing.

*How many labelled texts are needed (descriptive; `outputs/detect/results/label_efficiency.md`).* The map network and the fine-tuned encoder, both trained on the same random MAGE training texts and applied unchanged. AUROC, map network / encoder:

| MAGE training texts | MAGE | RAID | Ghostbuster | DetectRL-X | FRESH, no line breaks | mean of the four other sets |
|---|---|---|---|---|---|---|
| 300 | 0.843 / 0.796 | 0.925 / 0.772 | 0.909 / 0.856 | 0.596 / 0.709 | 0.844 / 0.810 | 0.818 / 0.787 |
| 1,000 | 0.894 / 0.888 | 0.925 / 0.860 | 0.956 / 0.836 | 0.676 / 0.514 | 0.875 / 0.764 | 0.858 / 0.743 |
| 3,000 | 0.929 / 0.902 | 0.941 / 0.886 | 0.955 / 0.779 | 0.698 / 0.541 | 0.890 / 0.778 | 0.871 / 0.746 |
| 10,000 | 0.950 / 0.929 | 0.956 / 0.921 | 0.965 / 0.870 | 0.717 / 0.607 | 0.923 / 0.821 | 0.890 / 0.805 |
| 30,000 | 0.963 / 0.957 | 0.964 / 0.913 | 0.972 / 0.916 | 0.735 / 0.610 | 0.943 / 0.851 | 0.904 / 0.822 |

- **Outside its training data the layer map is ahead at every size, and by more with few labels.** With 1,000 MAGE texts it reaches 0.858 on the four other sets, more than the encoder with 30,000 (0.822). Inside MAGE the two are close from 1,000 texts on. The encoder's transfer does not grow steadily with more MAGE texts (0.787, 0.743, 0.746, 0.805, 0.822 for 300, 1,000, 3,000, 10,000, 30,000): at first it learns MAGE. One seed per encoder size, so differences of a few hundredths between its rows are within noise; the map networks are 5 seeds each.
- One cell goes the other way: with 300 texts the encoder is better on DetectRL-X (0.709 against 0.596).

**Bins of equal width for the depth baseline, 2026-12-29 afternoon [checked]**

A question from the team, not one of the twenty-three tests: what if the 20 bins of the baseline f (section 3.4) have equal width instead of equal word count? `stats.fit_baseline(..., edges=)` now takes `quantile` (the method, the default everywhere), `width` (equal width from the smallest to the largest reference surprisal) and `width:99` (equal width up to the 99th percentile, the rest in the last bin). `scripts/analysis/bin_widths.py` repeats the fifteen stored evaluations on their main pools with each; its quantile column equals the stored numbers exactly. Table: `outputs/detect/results/bin_widths.md`.

- **Equal width nearly switches the baseline off.** One word of 75 to 94 nats sets the range, so a bin is 3.8 to 4.7 nats wide, 63 to 70 % of the reference words fall into the first bin and 14 of the 20 bins hold under 0.1 % each. Most words get the same expected depth, and the residual becomes raw depth again (rank correlation across texts 0.93 to 0.99; with quantile bins −0.16 to 0.92).
- **AUROC of `depth_resid` therefore moves towards raw depth:** up where the quantile residual was at or below chance (large datasets: higher in 7 of 8, Llama-2 on RAID 0.383 → 0.754 and on Ghostbuster 0.245 → 0.778, GPT-2-XL on RAID 0.486 → 0.617), down where the residual was better than raw depth (pilot with Llama-2: 0.697 → 0.680, flat 0.708 → 0.663). Over all fifteen: higher in 8, lower in 4, no difference in 3. On the large datasets it stays below raw depth in all 8 and at or below log-likelihood in 7 of 8 (Llama-2 on MAGE: 0.630 against 0.624), so the gain is likelihood coming back in, as the block of 26 December said.
- **`width:99`** keeps a real baseline (bins of 0.7 to 0.8 nats, largest bin 17 to 27 %) and is slightly better than quantile bins in 13 of 15 runs, by 0.01 to 0.05 in most; the two large gains (+0.13 on RAID and Ghostbuster with Llama-2) end at 0.51 and 0.38.
- **What the residual adds to [log-likelihood, log-rank, entropy] does not change in kind.** Pilot: the same gain with all three (GPT-2-XL +0.010 / +0.011 / +0.012, Llama-2 +0.070 / +0.070 / +0.090). Large datasets: mixed (GPT-2-XL on RAID +0.036 → +0.055; Llama-2 on DetectRL-X +0.037 → −0.092; negative on Ghostbuster with every binning).
- **Conclusion unchanged:** no choice of bins makes the zero-shot score a detector. The choice decides how much final-layer likelihood stays in the score, which is the quantity the residual was meant to remove. The trained networks, centred DEPTH and the layer-contrast scores do not use the bins.

**The best binning of the baseline, a staged search, 2026-12-29 evening [checked]**

The team then asked which binning is best. `scripts/analysis/bin_search.py` tried 165 baselines in 17 families: bin edges by quantile, by equal width with and without a cap, in log, square-root and probability scale, by k-means, by a regression tree and by the usual histogram rules; 1 to 1,000 bins; mean, median or interpolated values; curves without bins; bins on the rank, on a second variable, and on texts instead of words. The rules were fixed before any of them was scored on labelled text: selection on training splits only (`mage_train` with both proxies, `raid_train` and `detectrlx_train` with Llama-2), then the finalists once on twelve test sets (the eight stored evaluations of the large datasets, the pilot without line breaks and FRESH without line breaks, each with both proxies). The script reproduces the stored AUROCs exactly. Tables and protocol: `outputs/detect/results/bin_search.md`.

- **For the AUROC of the score alone, the best binning of the final surprisal is no binning.** One bin is raw depth: 0.696 on average over the twelve test sets, against 0.501 for the 20 quantile bins of the method, 0.546 for width:99 and 0.648 for plain width with 20 bins. Raw depth is surely above the method in 11 of 12 sets (the exception: the pilot with Llama-2, 0.654 against 0.708).
- **Why: the baseline curve rises only below about 3 nats** (from 0.24 to 0.39 with GPT-2-XL, from 0.31 to 0.50 with Llama-2) and is flat above. A binning that resolves this region removes what machine text gains from having more easy words. On the selection sets every family falls from 0.650 with one bin to the same 0.50 to 0.51: quantile bins with 20 bins, width:99 with 200, plain width with 1,000. Twenty equal-width bins put a single bin on that region, which is the whole of their advantage in the block above. 72 to 108 % of raw depth's gap between the classes comes from the mix of easy and hard words (selection sets).
- **Plain equal width with 20 bins is also unstable:** baselines from two halves of the reference rank the same texts with a correlation of 0.969 (quantile bins: 0.9997), because one word sets the range.
- **The candidate that won by the rule is not a depth result.** Bins on a word's surprisal relative to the mean of its text reach 0.778 on the test sets (above raw depth in 12 of 12, above log-likelihood in 8 of 12). The part of that score that uses the final layer only reaches 0.791 alone: it follows the spread of word surprisal inside a text (rank correlation 0.91 to 0.95), which needs no layer below the output. Choosing a baseline by the AUROC of the score turns the baseline into the detector; the table therefore gives that final-layer part (F) for every candidate.
- **What the layers add does not depend on the bins.** Raw depth is below plain log-likelihood in 9 of 12 test sets (0.696 against 0.751). Among texts of equal likelihood every binning that resolves the first 3 nats gives the same AUROC (0.64 to 0.66; raw depth 0.585), and the final-layer part of the method's own score gives 0.64 there alone.
- **What this meant for the method.** On 29 December nothing was changed: the 20 quantile bins stayed, with `depth_raw` next to the residual. On 30 December the team made raw depth, the one-bin case, the zero-shot score (block of 30 December below). The block of 26 December ("the residual is tied to log-likelihood") now has its mechanism.

**Which of the four values trained DEPTH needs, 2026-12-29 late evening [checked]**

A question from the team: one final-layer control is not enough, so every one of the 15 combinations of surprisal, log-rank, entropy and curvature was trained on all layers and on the final layer, in the design of `full_all` / `full_final` (MAGE training texts, five seeds; 30 runs on the CPU). Protocol fixed before training in the docstring of `scripts/analysis/channel_sets.py`; tables in `outputs/detect/results/channel_sets.md`; runs in `outputs/detect/mapnet_channels/`. The two combinations that existed were trained again and agree with the stored runs within 0.003 (final layer of the four values: 0.009 on DetectRL-X).

- **The layer effect does not depend on the values read (question A).** All layers are above the final layer with an interval above zero on at least 4 of 5 test sets for 15 of 15 combinations, and on 5 of 5 for 12. The three exceptions are surprisal, log-rank and the two together on Ghostbuster (-0.002 to -0.007), where the final-layer surprisal is already at 0.95.
- **Surprisal alone, all layers:** 0.928 / 0.925 / 0.943 / 0.737 / 0.883 (MAGE / RAID / Ghostbuster / DetectRL-X / FRESH), 0.03 to 0.06 below the four values except on DetectRL-X. Its final-layer control: 0.830 / 0.848 / 0.946 / 0.686 / 0.846.
- **Surprisal + log-rank + entropy:** 0.962 / 0.962 / 0.970 / 0.716 / 0.939, the same as the four values (at most 0.003 lower) except on DetectRL-X (-0.021). The validation texts put it first (0.966 against 0.965), which is no difference.
- **What matters is a second kind of value.** Every pair that joins surprisal or log-rank with entropy or curvature reaches 0.955 to 0.961 on MAGE; surprisal + log-rank, two views of the same thing, stays at 0.942. Entropy and curvature describe the whole predicted distribution, surprisal and rank only the word that came.
- **DetectRL-X behaves differently:** the combinations with fewer values carry over better there (surprisal + curvature 0.795, surprisal + entropy 0.775, four values 0.737). Chosen on the test set, so not a recommendation **[inference: fewer values fit MAGE less closely]**.
- **Curvature at the final layer alone is weak** (0.686 on MAGE, 0.555 on Ghostbuster) and gains most from the layers (+0.11 to +0.35).
- Nothing changes in the product: the page's network keeps the four values.

**The zero-shot score is now raw depth, 2026-12-30 [checked]**

The team replaced the depth residual by raw depth (section 3.3). No new run was needed: `depth_raw` is in every evaluation since 6 December, and the numbers below are read from those files. The shared demo uses raw depth too.

| AUROC (TPR at 5 % FPR), main pools | MAGE | RAID | Ghostbuster | DetectRL-X |
|---|---|---|---|---|
| **Raw depth, GPT-2-XL** | 0.600 (0.21) | 0.691 (0.35) | 0.609 (0.23) | 0.604 (0.12) |
| log-likelihood, GPT-2-XL | 0.649 (0.37) | 0.764 (0.64) | 0.914 (0.73) | 0.626 (0.27) |
| residual, GPT-2-XL | 0.513 (0.10) | 0.486 (0.09) | 0.415 (0.08) | 0.599 (0.15) |
| **Raw depth, Llama-2-7B-chat** | 0.657 (0.34) | 0.792 (0.61) | 0.870 (0.65) | 0.694 (0.23) |
| log-likelihood, Llama-2-7B-chat | 0.624 (0.43) | 0.792 (0.69) | 0.972 (0.96) | 0.783 (0.42) |
| residual, Llama-2-7B-chat | 0.515 (0.11) | 0.383 (0.08) | 0.245 (0.02) | 0.576 (0.12) |

- **Why the change.** Raw depth is simpler: no reference texts, no bins, nothing fitted. It is also the better score on its own: 0.696 against 0.501 on average over the twelve test sets of the bin search, surely higher in 11 of them.
- **How to read it.** The choice was made after these test results were known, so it is a decision about what to show and not a result that was predicted in advance. The orientation is the one fixed on 1 December.
- **What it costs.** Raw depth no longer claims to be independent of the final layer. Across the main-pool texts its rank correlation with log-likelihood is +0.06 to +0.55 with GPT-2-XL and +0.51 to +0.82 with Llama-2-7B-chat. It is surely below plain log-likelihood in 9 of the 12 test sets and above it in 2.
- **Where it fails.** By domain it goes from 0.96 (MAGE imdb, Llama-2) down to below chance (GPT-2-XL: DetectRL-X Webtext 0.39, MAGE hswag 0.40; Llama-2: Webtext 0.42). Under RAID's homoglyph attack the two proxies disagree completely: 0.977 with GPT-2-XL and 0.004 with Llama-2-7B-chat. It then reads the damaged characters and not the author: with GPT-2-XL, 97 % of human texts with the same attack are flagged as well, and attacked machine against attacked human texts gives 0.535 (`attack_control.md`).
- **What does not change.** The earlier blocks keep their numbers and their wording, apart from the last bullet of the bin search. Where they say "the residual", "the headline" or "the method's 20 bins", they mean the score of that day. The gate, the twenty-three tests and the trained networks are not affected. The evaluation code and its result files still carry the label `headline: depth_resid`. The main result stays the trained network and what the lower layers add to it.

**Open questions**

1. On 2026-12-06 no GPU job could start: an automatic update of 2026-12-04 installed NVIDIA libraries 580.196 while the loaded kernel module is still 580.178, so CUDA and `nvidia-smi` fail until the machine is rebooted. After the reboot, `scripts/start_detect_all.sh` starts everything.
2. Should the gate treat the three API generators (davinci, gpt-3.5-turbo, gpt-4) separately from the open ones? They are the cells closest to real use, but only 150 pairs each.
3. The two-model baselines take half of the GPU time. If time is short, run them last or on fewer datasets (`STAGES`, `DATASETS`).
4. If the gate passes only as a trained-feature claim, is that still the project the team wants, or should LINEUP be started instead?
5. Cutting the template from the DetectRL-X News texts changes that benchmark's human side. Numbers on it are then not comparable with published ones for the News domain; the per-domain tables show the other five domains untouched.
6. Raw data takes 17 GB, of which RAID's `train.csv` is 11.8 GB. It is needed only to rebuild `raid.jsonl` and can be deleted.
