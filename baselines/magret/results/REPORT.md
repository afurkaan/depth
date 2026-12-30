# MAGRET reproduction — results

Classes: Human, LLaMA, Wizard, Qwen, GLM. Rewritten texts from: LLaMA, Wizard, Qwen, GLM. Seeds: [0, 1, 2] (mean ± std over seeds). squad: 1700 test texts, eli5: 1700 test texts, yelp: 1700 test texts.

SeqXGPT is our re-implementation of the baseline, fed with word-level log-probabilities from: LLaMA, Wizard, Qwen, GLM.

Our choices and deviations are listed in [README.md](../README.md#choices).

## Table 3 — multiclass F1 (test)

**SQuAD**

| | Human | LLaMA | Wizard | Qwen | GLM | Macro-F1 |
|---|---|---|---|---|---|---|
| SeqXGPT (ours) | 0.721 | 0.983 | 0.970 | 0.925 | 0.898 | 0.899 ± 0.002 |
| SeqXGPT (paper) | 0.346 | 0.990 | 0.998 | 0.857 | 0.730 | 0.784 over these classes (0.791 over all 7) |
| MAGRET (ours) | 0.876 | 0.915 | 0.912 | 0.850 | 0.878 | 0.886 ± 0.002 |
| MAGRET (paper) | 0.822 | 0.941 | 0.970 | 0.885 | 0.888 | 0.901 over these classes (0.920 over all 7) |
| w/o Sem (ours) | 0.805 | 0.921 | 0.942 | 0.861 | 0.853 | 0.877 ± 0.001 |
| w/o Sem (paper) | 0.796 | 0.921 | 0.954 | 0.864 | 0.876 | 0.882 over these classes (0.905 over all 7) |
| w/o ReT (ours) | 0.759 | 0.757 | 0.814 | 0.552 | 0.612 | 0.699 ± 0.005 |
| w/o ReT (paper) | 0.787 | 0.829 | 0.941 | 0.578 | 0.550 | 0.737 over these classes (0.754 over all 7) |

**ELI5**

| | Human | LLaMA | Wizard | Qwen | GLM | Macro-F1 |
|---|---|---|---|---|---|---|
| SeqXGPT (ours) | 0.962 | 1.000 | 1.000 | 0.995 | 0.995 | 0.990 ± 0.002 |
| SeqXGPT (paper) | 0.597 | 0.999 | 0.998 | 0.993 | 0.988 | 0.915 over these classes (0.911 over all 7) |
| MAGRET (ours) | 0.982 | 0.959 | 0.959 | 0.906 | 0.897 | 0.941 ± 0.004 |
| MAGRET (paper) | 0.949 | 0.971 | 0.945 | 0.915 | 0.921 | 0.940 over these classes (0.954 over all 7) |
| w/o Sem (ours) | 0.897 | 0.953 | 0.966 | 0.885 | 0.899 | 0.920 ± 0.002 |
| w/o Sem (paper) | 0.933 | 0.952 | 0.937 | 0.892 | 0.900 | 0.923 over these classes (0.941 over all 7) |
| w/o ReT (ours) | 0.913 | 0.848 | 0.484 | 0.468 | 0.497 | 0.642 ± 0.005 |
| w/o ReT (paper) | 0.872 | 0.905 | 0.568 | 0.611 | 0.567 | 0.705 over these classes (0.761 over all 7) |

**Yelp**

| | Human | LLaMA | Wizard | Qwen | GLM | Macro-F1 |
|---|---|---|---|---|---|---|
| SeqXGPT (ours) | 0.809 | 0.960 | 0.976 | 0.885 | 0.854 | 0.897 ± 0.007 |
| SeqXGPT (paper) | 0.678 | 0.997 | 0.994 | 0.974 | 0.981 | 0.925 over these classes (0.930 over all 7) |
| MAGRET (ours) | 0.963 | 0.978 | 0.984 | 0.917 | 0.914 | 0.951 ± 0.006 |
| MAGRET (paper) | 0.952 | 0.978 | 0.969 | 0.954 | 0.948 | 0.960 over these classes (0.967 over all 7) |
| w/o Sem (ours) | 0.803 | 0.905 | 0.982 | 0.882 | 0.875 | 0.890 ± 0.003 |
| w/o Sem (paper) | 0.940 | 0.964 | 0.920 | 0.896 | 0.872 | 0.918 over these classes (0.936 over all 7) |
| w/o ReT (ours) | 0.938 | 0.970 | 0.963 | 0.809 | 0.800 | 0.896 ± 0.008 |
| w/o ReT (paper) | 0.933 | 0.954 | 0.914 | 0.871 | 0.928 | 0.920 over these classes (0.927 over all 7) |

## Table 4 — binary F1 (test)

"Paper convention" is how the paper's MAGRET rows were computed: the human F1 of the multiclass run and the mean of the per-model F1s. "Collapsed" re-scores the predictions as human vs machine. The SeqXGPT rows are different: there the first three columns come from a separately trained human-vs-machine model, in the paper and here.

| Task | Model | Human | Machine | Macro | Human (collapsed) | Machine (collapsed) | Macro (collapsed) |
|---|---|---|---|---|---|---|---|
| squad | SeqXGPT (ours) | 0.705 | 0.983 | 0.844 | 0.721 | 0.983 | 0.852 |
| squad | SeqXGPT (paper) | 0.489 | 0.976 | 0.732 | – | – | – |
| squad | MAGRET (ours) | 0.876 | 0.889 | 0.883 | 0.876 | 0.992 | 0.934 |
| squad | MAGRET (paper) | 0.822 | 0.937 | 0.880 | – | – | – |
| squad | w/o Sem (ours) | 0.805 | 0.895 | 0.850 | 0.805 | 0.986 | 0.895 |
| squad | w/o Sem (paper) | 0.796 | 0.922 | 0.859 | – | – | – |
| squad | w/o ReT (ours) | 0.759 | 0.684 | 0.722 | 0.759 | 0.986 | 0.873 |
| squad | w/o ReT (paper) | 0.787 | 0.749 | 0.768 | – | – | – |
| eli5 | SeqXGPT (ours) | 0.867 | 0.992 | 0.930 | 0.962 | 0.998 | 0.980 |
| eli5 | SeqXGPT (paper) | 0.694 | 0.996 | 0.845 | – | – | – |
| eli5 | MAGRET (ours) | 0.982 | 0.930 | 0.956 | 0.982 | 0.999 | 0.990 |
| eli5 | MAGRET (paper) | 0.949 | 0.955 | 0.952 | – | – | – |
| eli5 | w/o Sem (ours) | 0.897 | 0.926 | 0.911 | 0.897 | 0.993 | 0.945 |
| eli5 | w/o Sem (paper) | 0.933 | 0.943 | 0.938 | – | – | – |
| eli5 | w/o ReT (ours) | 0.913 | 0.574 | 0.743 | 0.913 | 0.995 | 0.954 |
| eli5 | w/o ReT (paper) | 0.872 | 0.743 | 0.808 | – | – | – |
| yelp | SeqXGPT (ours) | 0.785 | 0.985 | 0.885 | 0.809 | 0.988 | 0.898 |
| yelp | SeqXGPT (paper) | 0.678 | 0.989 | 0.833 | – | – | – |
| yelp | MAGRET (ours) | 0.963 | 0.948 | 0.955 | 0.963 | 0.998 | 0.980 |
| yelp | MAGRET (paper) | 0.952 | 0.970 | 0.961 | – | – | – |
| yelp | w/o Sem (ours) | 0.803 | 0.911 | 0.857 | 0.803 | 0.985 | 0.894 |
| yelp | w/o Sem (paper) | 0.940 | 0.935 | 0.938 | – | – | – |
| yelp | w/o ReT (ours) | 0.938 | 0.886 | 0.912 | 0.938 | 0.996 | 0.967 |
| yelp | w/o ReT (paper) | 0.933 | 0.926 | 0.930 | – | – | – |

## Figure 3 — Macro-F1 by sampling parameter (temperature = top-p)

![Macro-F1 by sampling parameter](fig3_f1_by_parameter.png)

| Task | Model | 0.3 | 0.5 | 0.7 | 0.9 | paper at 0.3 → 0.9 (read off the plot) |
|---|---|---|---|---|---|---|
| squad | SeqXGPT | 0.907 | 0.897 | 0.900 | 0.885 | ≈ 0.75 → 0.75 |
| squad | MAGRET | 0.969 | 0.933 | 0.870 | 0.821 | ≈ 0.93 → 0.90 |
| squad | w/o Sem | 0.976 | 0.951 | 0.872 | 0.773 | ≈ 0.92 → 0.88 |
| squad | w/o ReT | 0.707 | 0.694 | 0.691 | 0.676 | ≈ 0.75 → 0.75 |
| eli5 | SeqXGPT | 0.987 | 0.987 | 0.987 | 0.985 | ≈ 0.82 → 0.82 |
| eli5 | MAGRET | 0.992 | 0.967 | 0.932 | 0.879 | ≈ 0.96 → 0.94 |
| eli5 | w/o Sem | 0.993 | 0.981 | 0.918 | 0.845 | ≈ 0.95 → 0.93 |
| eli5 | w/o ReT | 0.647 | 0.639 | 0.636 | 0.620 | ≈ 0.76 → 0.76 |
| yelp | SeqXGPT | 0.911 | 0.910 | 0.914 | 0.871 | ≈ 0.83 → 0.84 |
| yelp | MAGRET | 0.989 | 0.968 | 0.951 | 0.906 | ≈ 0.97 → 0.95 |
| yelp | w/o Sem | 0.984 | 0.955 | 0.887 | 0.812 | ≈ 0.94 → 0.92 |
| yelp | w/o ReT | 0.886 | 0.911 | 0.900 | 0.867 | ≈ 0.92 → 0.93 |

## Tables 1–2 — 1-gram Jaccard ratios on the diagonal (temperature = top-p)

Table 1: similarity of a model's sampled text to its own greedy text, relative to the other models' greedy texts (> 1 expected). Table 2: similarity of the human text to the model's sampled text, relative to the same baseline (< 1 expected). The paper reports ChatGPT only, on an unnamed dataset.

| Task | Model | Table | 0.3 | 0.5 | 0.7 | 0.9 |
|---|---|---|---|---|---|---|
| squad | LLaMA | 1: own / cross | 4.78 | 3.74 | 2.01 | 1.53 |
| squad | LLaMA | 2: human / cross | 0.57 | 0.55 | 0.55 | 0.56 |
| squad | Wizard | 1: own / cross | 2.67 | 2.29 | 1.64 | 1.50 |
| squad | Wizard | 2: human / cross | 0.45 | 0.46 | 0.46 | 0.46 |
| squad | Qwen | 1: own / cross | 3.52 | 2.18 | 1.55 | 1.35 |
| squad | Qwen | 2: human / cross | 0.41 | 0.42 | 0.43 | 0.46 |
| squad | GLM | 1: own / cross | 4.19 | 2.19 | 1.55 | 1.33 |
| squad | GLM | 2: human / cross | 0.42 | 0.42 | 0.43 | 0.45 |
| eli5 | LLaMA | 1: own / cross | 2.53 | 2.07 | 1.48 | 1.33 |
| eli5 | LLaMA | 2: human / cross | 0.42 | 0.43 | 0.43 | 0.44 |
| eli5 | Wizard | 1: own / cross | 1.90 | 1.66 | 1.44 | 1.33 |
| eli5 | Wizard | 2: human / cross | 0.38 | 0.38 | 0.38 | 0.38 |
| eli5 | Qwen | 1: own / cross | 2.44 | 1.60 | 1.26 | 1.15 |
| eli5 | Qwen | 2: human / cross | 0.42 | 0.42 | 0.42 | 0.42 |
| eli5 | GLM | 1: own / cross | 2.19 | 1.58 | 1.35 | 1.22 |
| eli5 | GLM | 2: human / cross | 0.40 | 0.39 | 0.40 | 0.41 |
| yelp | LLaMA | 1: own / cross | 5.25 | 4.46 | 2.49 | 1.84 |
| yelp | LLaMA | 2: human / cross | 0.71 | 0.72 | 0.73 | 0.75 |
| yelp | Wizard | 1: own / cross | 3.65 | 2.93 | 2.19 | 2.00 |
| yelp | Wizard | 2: human / cross | 0.68 | 0.67 | 0.69 | 0.69 |
| yelp | Qwen | 1: own / cross | 4.11 | 2.51 | 1.77 | 1.47 |
| yelp | Qwen | 2: human / cross | 0.57 | 0.57 | 0.58 | 0.60 |
| yelp | GLM | 1: own / cross | 4.55 | 2.56 | 1.68 | 1.40 |
| yelp | GLM | 2: human / cross | 0.57 | 0.56 | 0.57 | 0.63 |
| paper | ChatGPT | 1: own / cross | 5.15 | 4.88 | 4.32 | 3.31 |
| paper | ChatGPT | 2: human / cross | 0.60 | 0.61 | 0.63 | 0.63 |

## Figure 2 — Cohen's d of each similarity metric

How strongly a metric separates "similarity to the text's own model's greedy rewrite" from "similarity to another model's greedy rewrite" (higher = more useful).

![Cohen's d per metric and model](fig2_cohens_d.png)

| Task | Model | 1-gram | 2-gram | BLEU | ROUGE-L | Cosine | Levenshtein |
|---|---|---|---|---|---|---|---|
| squad | LLaMA | 1.94 | 1.87 | 2.21 | 2.24 | 1.39 | 2.02 |
| squad | Wizard | 1.83 | 1.59 | 2.04 | 1.92 | 1.60 | 1.61 |
| squad | Qwen | 1.63 | 1.45 | 1.75 | 1.79 | 1.01 | 1.58 |
| squad | GLM | 1.62 | 1.52 | 1.78 | 1.86 | 1.00 | 1.67 |
| eli5 | LLaMA | 1.93 | 1.85 | 2.30 | 2.22 | 1.25 | 1.96 |
| eli5 | Wizard | 2.04 | 1.76 | 2.30 | 1.99 | 1.43 | 1.50 |
| eli5 | Qwen | 1.46 | 1.41 | 1.72 | 1.67 | 0.86 | 1.46 |
| eli5 | GLM | 1.80 | 1.59 | 1.98 | 1.82 | 1.15 | 1.52 |
| yelp | LLaMA | 2.43 | 2.31 | 2.57 | 2.70 | 1.68 | 2.59 |
| yelp | Wizard | 2.73 | 2.03 | 2.66 | 2.62 | 2.31 | 2.49 |
| yelp | Qwen | 1.90 | 1.72 | 2.04 | 2.11 | 1.32 | 2.08 |
| yelp | GLM | 1.83 | 1.72 | 2.07 | 2.17 | 1.08 | 2.11 |

## Generated texts

"= greedy" is the share of sampled texts that are word for word the greedy text of the same prompt, i.e. identical to their own rewritten text.

| Task | Source | Texts | Words (mean) | Empty | Cut off at the token limit | Refusals | = greedy at 0.3 | 0.5 | 0.7 | 0.9 |
|---|---|---|---|---|---|---|---|---|---|---|
| squad | Human | 152 | 123 | | | | | | | |
| squad | LLaMA | 760 | 144 | 0 | 0 | 0 | 41 % | 16 % | 1 % | 0 % |
| squad | Wizard | 760 | 215 | 0 | 0 | 0 | 5 % | 1 % | 0 % | 0 % |
| squad | Qwen | 760 | 149 | 0 | 0 | 0 | 27 % | 1 % | 0 % | 0 % |
| squad | GLM | 760 | 129 | 0 | 0 | 0 | 43 % | 2 % | 0 % | 0 % |
| eli5 | Human | 152 | 136 | | | | | | | |
| eli5 | LLaMA | 760 | 398 | 0 | 28 | 11 | 12 % | 2 % | 0 % | 0 % |
| eli5 | Wizard | 760 | 491 | 0 | 5 | 0 | 3 % | 0 % | 0 % | 0 % |
| eli5 | Qwen | 760 | 332 | 0 | 0 | 5 | 14 % | 1 % | 0 % | 0 % |
| eli5 | GLM | 760 | 403 | 0 | 0 | 0 | 5 % | 0 % | 0 % | 0 % |
| yelp | Human | 152 | 139 | | | | | | | |
| yelp | LLaMA | 760 | 103 | 0 | 0 | 1 | 57 % | 31 % | 1 % | 0 % |
| yelp | Wizard | 760 | 285 | 0 | 0 | 0 | 5 % | 1 % | 0 % | 0 % |
| yelp | Qwen | 760 | 101 | 0 | 0 | 3 | 41 % | 2 % | 0 % | 0 % |
| yelp | GLM | 760 | 82 | 0 | 0 | 0 | 43 % | 2 % | 0 % | 0 % |

