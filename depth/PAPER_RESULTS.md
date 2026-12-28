# DEPTH classifier ablations

Frozen GPT-2-XL and tuned lens. Same 6,000 MAGE training texts and length bins
(<65, 65–255, 256+ scored tokens) for every condition. Each run fits three XGBoost
models with the deployed hyperparameters. Seeds 42, 7, 17, 73 and 101 vary tree
sampling only. No changes to the deployed weights. [Per-seed results](PAPER_SEEDS.csv).

Final = mean log likelihood, mean log rank and entropy at the final readout.
Profile = 49 means of surprisal. Delta = 48 adjacent differences. Bands = 24 summaries
over four layer ranges. Shape = curvature, two profile gaps and final entropy minus
surprisal. Depth and Word = seven distribution summaries each of word depth and
final word surprisal. No changes drops Delta, Bands and the first three Shape terms.
No intermediate layers uses Final and the final entropy gap. It still uses length routing.
No word stats drops both Depth and Word. The original 52 combine Final and Profile.
Some information is redundant. Dropping derived inputs does not prevent trees from
using the underlying profile. No Depth retains the existing word eligibility mask. Final plus word summaries is a
post-hoc control adding seven word surprisal statistics to the four final inputs.
Its cached word eligibility mask still depends on a minimum layer change, so it
is not a strictly final-layer-only detector.

AUROC, accuracy and AI F1 show mean ± sample SD over seeds at threshold 0.5 for
classification. Delta is Full minus variant AUROC. Paired DeLong inference averages
pairwise wins over fixed seeds before estimating variance across test rows, including
half credit for ties. Intervals are pointwise 95% normal intervals. Holm correction
covers all 28 two-sided comparisons across both datasets. Rows are assumed independent.
Intervals exclude training sample uncertainty and prior model selection. These are
exploratory results on previously inspected test sets.

## MAGE (n=500)

| Features | Inputs | AUROC | Accuracy | AI F1 | Delta [95% CI] | p | Holm p |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full | 142 | 0.8963 ± 0.0030 | 0.8016 ± 0.0079 | 0.7952 ± 0.0078 | — | — | — |
| Final only | 3 | 0.8306 ± 0.0026 | 0.7272 ± 0.0048 | 0.7175 ± 0.0055 | +0.0657 [+0.0368, +0.0947] | 8.63e-06 | 0.00019 |
| Profile only | 49 | 0.7814 ± 0.0036 | 0.6928 ± 0.0050 | 0.6845 ± 0.0052 | +0.1150 [+0.0841, +0.1458] | 2.67e-13 | 6.94e-12 |
| Original 52 | 52 | 0.8529 ± 0.0014 | 0.7608 ± 0.0076 | 0.7537 ± 0.0079 | +0.0434 [+0.0196, +0.0673] | 0.000349 | 0.00594 |
| No changes | 67 | 0.8963 ± 0.0012 | 0.8056 ± 0.0030 | 0.8003 ± 0.0036 | +0.0001 [-0.0123, +0.0125] | 0.99 | 1 |
| No word stats | 128 | 0.8658 ± 0.0035 | 0.7724 ± 0.0073 | 0.7636 ± 0.0072 | +0.0305 [+0.0118, +0.0493] | 0.00141 | 0.0197 |
| No intermediate layers | 4 | 0.8515 ± 0.0009 | 0.7556 ± 0.0036 | 0.7495 ± 0.0050 | +0.0449 [+0.0179, +0.0719] | 0.00113 | 0.017 |
| Final plus word summaries | 11 | 0.8874 ± 0.0007 | 0.7900 ± 0.0042 | 0.7828 ± 0.0045 | +0.0089 [-0.0085, +0.0263] | 0.315 | 1 |
| No Final | 139 | 0.8957 ± 0.0030 | 0.8052 ± 0.0033 | 0.7995 ± 0.0033 | +0.0006 [-0.0025, +0.0038] | 0.695 | 1 |
| No Profile | 93 | 0.8965 ± 0.0016 | 0.8028 ± 0.0054 | 0.7965 ± 0.0056 | -0.0001 [-0.0048, +0.0045] | 0.958 | 1 |
| No Delta | 94 | 0.9027 ± 0.0015 | 0.8088 ± 0.0064 | 0.8047 ± 0.0068 | -0.0064 [-0.0155, +0.0027] | 0.17 | 1 |
| No Bands | 118 | 0.8926 ± 0.0021 | 0.7996 ± 0.0036 | 0.7941 ± 0.0025 | +0.0038 [-0.0011, +0.0086] | 0.13 | 1 |
| No Shape | 138 | 0.8619 ± 0.0037 | 0.7664 ± 0.0091 | 0.7568 ± 0.0111 | +0.0345 [+0.0190, +0.0499] | 1.22e-05 | 0.000255 |
| No Depth | 135 | 0.8962 ± 0.0032 | 0.8032 ± 0.0077 | 0.7974 ± 0.0079 | +0.0002 [-0.0051, +0.0055] | 0.944 | 1 |
| No Word | 135 | 0.8689 ± 0.0024 | 0.7712 ± 0.0030 | 0.7663 ± 0.0033 | +0.0274 [+0.0102, +0.0447] | 0.00185 | 0.0241 |

## Ghostbuster (n=1199)

| Features | Inputs | AUROC | Accuracy | AI F1 | Delta [95% CI] | p | Holm p |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full | 142 | 0.9698 ± 0.0013 | 0.9076 ± 0.0047 | 0.9062 ± 0.0046 | — | — | — |
| Final only | 3 | 0.9078 ± 0.0031 | 0.8550 ± 0.0034 | 0.8429 ± 0.0042 | +0.0620 [+0.0484, +0.0756] | 4.98e-19 | 1.39e-17 |
| Profile only | 49 | 0.9445 ± 0.0017 | 0.8492 ± 0.0014 | 0.8603 ± 0.0010 | +0.0253 [+0.0168, +0.0339] | 6.37e-09 | 1.53e-07 |
| Original 52 | 52 | 0.9631 ± 0.0006 | 0.8877 ± 0.0013 | 0.8918 ± 0.0013 | +0.0067 [+0.0003, +0.0132] | 0.0388 | 0.427 |
| No changes | 67 | 0.9542 ± 0.0020 | 0.8894 ± 0.0032 | 0.8854 ± 0.0034 | +0.0157 [+0.0099, +0.0215] | 1.14e-07 | 2.63e-06 |
| No word stats | 128 | 0.9593 ± 0.0009 | 0.8709 ± 0.0039 | 0.8779 ± 0.0035 | +0.0106 [+0.0055, +0.0156] | 4.89e-05 | 0.000881 |
| No intermediate layers | 4 | 0.9203 ± 0.0023 | 0.8595 ± 0.0079 | 0.8519 ± 0.0095 | +0.0495 [+0.0375, +0.0616] | 8e-16 | 2.16e-14 |
| Final plus word summaries | 11 | 0.9409 ± 0.0009 | 0.8814 ± 0.0035 | 0.8731 ± 0.0039 | +0.0289 [+0.0199, +0.0380] | 3.12e-10 | 7.8e-09 |
| No Final | 139 | 0.9698 ± 0.0007 | 0.9074 ± 0.0021 | 0.9064 ± 0.0024 | +0.0001 [-0.0007, +0.0008] | 0.888 | 1 |
| No Profile | 93 | 0.9702 ± 0.0018 | 0.9091 ± 0.0046 | 0.9078 ± 0.0048 | -0.0003 [-0.0019, +0.0013] | 0.678 | 1 |
| No Delta | 94 | 0.9657 ± 0.0008 | 0.8994 ± 0.0033 | 0.8981 ± 0.0030 | +0.0042 [+0.0018, +0.0066] | 0.00055 | 0.0088 |
| No Bands | 118 | 0.9671 ± 0.0012 | 0.9089 ± 0.0029 | 0.9071 ± 0.0030 | +0.0027 [+0.0006, +0.0049] | 0.0118 | 0.142 |
| No Shape | 138 | 0.9698 ± 0.0024 | 0.9023 ± 0.0054 | 0.9028 ± 0.0052 | +0.0001 [-0.0034, +0.0036] | 0.964 | 1 |
| No Depth | 135 | 0.9738 ± 0.0014 | 0.9146 ± 0.0021 | 0.9130 ± 0.0023 | -0.0039 [-0.0058, -0.0021] | 2.49e-05 | 0.000474 |
| No Word | 135 | 0.9582 ± 0.0010 | 0.8621 ± 0.0014 | 0.8706 ± 0.0011 | +0.0117 [+0.0064, +0.0170] | 1.54e-05 | 0.000307 |

## Feature importance

Seed 42 only. Exact native XGBoost TreeSHAP contributions on the raw log-odds
scale summed with the bias reproduce each margin. Group values are the mean absolute
sum of signed contributions within each group. Gain averages normalized split gain
across the three length models with equal weight. Correlated features may split credit.
These are associations, not causal effects.

| Group | Summed gain | MAGE mean absolute group SHAP | Ghostbuster mean absolute group SHAP |
|---|---:|---:|---:|
| Final | 0.0203 | 0.0444 | 0.0247 |
| Profile | 0.3549 | 0.2731 | 0.3180 |
| Delta | 0.2606 | 0.3844 | 0.4864 |
| Bands | 0.1551 | 0.3161 | 0.6873 |
| Shape | 0.0520 | 0.8327 | 1.4121 |
| Depth | 0.0562 | 0.1533 | 0.3765 |
| Word | 0.1010 | 0.8402 | 1.3395 |

| Feature (top 10 on MAGE) | MAGE mean absolute SHAP | Ghostbuster mean absolute SHAP |
|---|---:|---:|
| entropy gap | 0.8198 | 1.3899 |
| word surprisal p90 | 0.5123 | 1.0016 |
| word surprisal p25 | 0.3365 | 0.4694 |
| word surprisal sd | 0.2481 | 0.4719 |
| word surprisal p75 | 0.2014 | 0.1382 |
| word surprisal p50 | 0.1718 | 0.3263 |
| word surprisal p10 | 0.0910 | 0.0228 |
| 9–24 sum | 0.0873 | 0.2624 |
| 1–8 max | 0.0820 | 0.1234 |
| 41–48 sum | 0.0785 | 0.1533 |

## Training-only calibration and thresholds

Seed 42. The logistic calibrator fits clipped logits of five-fold out-of-fold MAGE
training predictions. Thresholds maximize Youden J or recall under the indicated
training false positive rate limit. Ties use the highest threshold. Limits do not
guarantee the same test FPR. ECE uses ten equal-width probability bins. Calibration
and threshold experiments are separate. Only the Platt row uses calibrated scores.
The deployed app still uses raw scores at 0.5.

Calibrated logit = 1.037826 × raw logit +0.016418.

| Test | Policy | Threshold | Accuracy | AI F1 | FPR | AI recall | Brier | ECE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| MAGE | Default | 0.500000 | 0.8040 | 0.7958 | 0.1560 | 0.7640 | 0.1343 | 0.0249 |
| MAGE | Youden | 0.491244 | 0.8020 | 0.7950 | 0.1640 | 0.7680 | 0.1343 | 0.0249 |
| MAGE | FPR ≤ 1% | 0.899961 | 0.6940 | 0.5666 | 0.0120 | 0.4000 | 0.1343 | 0.0249 |
| MAGE | FPR ≤ 5% | 0.742369 | 0.7520 | 0.6884 | 0.0440 | 0.5480 | 0.1343 | 0.0249 |
| MAGE | Platt | 0.500000 | 0.8020 | 0.7950 | 0.1640 | 0.7680 | 0.1343 | 0.0243 |
| Ghostbuster | Default | 0.500000 | 0.9049 | 0.9037 | 0.0741 | 0.8843 | 0.0688 | 0.0320 |
| Ghostbuster | Youden | 0.491244 | 0.9024 | 0.9014 | 0.0791 | 0.8843 | 0.0688 | 0.0320 |
| Ghostbuster | FPR ≤ 1% | 0.899961 | 0.8907 | 0.8788 | 0.0017 | 0.7851 | 0.0688 | 0.0320 |
| Ghostbuster | FPR ≤ 5% | 0.742369 | 0.8982 | 0.8917 | 0.0320 | 0.8298 | 0.0688 | 0.0320 |
| Ghostbuster | Platt | 0.500000 | 0.9049 | 0.9037 | 0.0741 | 0.8843 | 0.0690 | 0.0322 |

## Reproduction

With the experiment caches in place, run from the repo root.

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m depth.paper
.venv/bin/python -m depth.paper_report > depth/PAPER_RESULTS.md
```
