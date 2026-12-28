# DEPTH classifier comparison

All 12 candidates use the same frozen GPT-2-XL and tuned lens. The primary selection
criterion is mean AUROC over five MAGE training folds stratified by label and domain
(6,000 texts, seed 42). Test scores were computed after selecting the winner.
MAGE test is a previously used benchmark. Ghostbuster uses the bundled in-domain
test partition for external evaluation with no Ghostbuster training or calibration.
No normalized exact matches to MAGE training were found. This does not rule out
shared sources, prompts or pretraining overlap.

Raw = 49 layer means and three final statistics. Extra adds 48 first differences,
change statistics over four layer ranges, curvature, surprisal gaps, and distributions
of word depth and final surprisal. Split trains separate classifiers for fewer than
65, 65–255 and at least 256 scored tokens. All uses one classifier.
LR = balanced logistic regression, MLP = two hidden layers (64, 16), XGB = 180 trees
of maximum depth 4. Accuracy uses threshold 0.5. No probability calibration was fitted.

| Model | CV AUROC | MAGE AUROC | MAGE acc. | Ghostbuster AUROC | Ghostbuster acc. |
|---|---:|---:|---:|---:|---:|
| lr-raw-all | 0.7594 | 0.7229 | 0.6960 | 0.9153 | 0.8299 |
| lr-raw-split | 0.8274 | 0.7858 | 0.7260 | 0.9687 | 0.8824 |
| lr-extra-all | 0.7933 | 0.7747 | 0.7200 | 0.9313 | 0.8507 |
| lr-extra-split | 0.8785 | 0.8596 | 0.7880 | 0.9647 | 0.8982 |
| xgb-raw-all | 0.8278 | 0.8418 | 0.7480 | 0.9604 | 0.8991 |
| xgb-raw-split | 0.8539 | 0.8527 | 0.7660 | 0.9626 | 0.8874 |
| xgb-extra-all | 0.8815 | 0.8912 | 0.7820 | 0.9664 | 0.8932 |
| **xgb-extra-split** | 0.9081 | 0.8921 | 0.8040 | 0.9683 | 0.9049 |
| mlp-raw-all | 0.8447 | 0.8619 | 0.7800 | 0.9500 | 0.8924 |
| mlp-raw-split | 0.8658 | 0.8594 | 0.7620 | 0.9497 | 0.8607 |
| mlp-extra-all | 0.8757 | 0.8782 | 0.7760 | 0.9723 | 0.8982 |
| mlp-extra-split | 0.8868 | 0.8698 | 0.7760 | 0.9681 | 0.9041 |

## mage_test

| Group | n | LR AUROC | Selected AUROC | LR acc. | Selected acc. | Selected FPR | Selected FNR |
|---|---:|---:|---:|---:|---:|---:|---:|
| all | 500 | 0.7229 | 0.8921 | 0.6960 | 0.8040 | 0.1560 | 0.2360 |
| <65 | 142 | 0.5652 | 0.6440 | 0.5704 | 0.6197 | 0.3913 | 0.3699 |
| 65–255 | 205 | 0.7751 | 0.8911 | 0.7317 | 0.8293 | 0.0762 | 0.2700 |
| 256+ | 153 | 0.8431 | 0.9867 | 0.7647 | 0.9412 | 0.0526 | 0.0649 |
| cmv | 52 | 0.7263 | 0.9512 | 0.6346 | 0.8269 | 0.0385 | 0.3077 |
| eli5 | 51 | 0.7646 | 0.9108 | 0.6863 | 0.8235 | 0.1200 | 0.2308 |
| hswag | 45 | 0.5573 | 0.7431 | 0.5778 | 0.7333 | 0.2727 | 0.2609 |
| roct | 52 | 0.5962 | 0.8180 | 0.6154 | 0.7115 | 0.3077 | 0.2692 |
| sci_gen | 51 | 0.7446 | 0.9692 | 0.7255 | 0.9020 | 0.0000 | 0.2000 |
| squad | 51 | 0.7923 | 0.8969 | 0.7255 | 0.8235 | 0.0769 | 0.2800 |
| tldr | 50 | 0.6736 | 0.8576 | 0.7000 | 0.7800 | 0.2800 | 0.1600 |
| wp | 50 | 0.8320 | 0.9888 | 0.8400 | 0.9400 | 0.0400 | 0.0800 |
| xsum | 50 | 0.7344 | 0.9264 | 0.6600 | 0.8200 | 0.1600 | 0.2000 |
| yelp | 48 | 0.7500 | 0.7760 | 0.7917 | 0.6667 | 0.2917 | 0.3750 |

Paired row bootstrap 95% interval for AUROC change (2,000 resamples, seed 42): [0.1222, 0.2191].

## ghostbuster_test

| Group | n | LR AUROC | Selected AUROC | LR acc. | Selected acc. | Selected FPR | Selected FNR |
|---|---:|---:|---:|---:|---:|---:|---:|
| all | 1199 | 0.9153 | 0.9683 | 0.8299 | 0.9049 | 0.0741 | 0.1157 |
| 65–255 | 58 | 0.7222 | 0.6806 | 0.7069 | 0.6207 | 0.1667 | 0.7273 |
| 256+ | 1141 | 0.9246 | 0.9750 | 0.8361 | 0.9194 | 0.0681 | 0.0926 |
| essay | 396 | 0.9292 | 0.9986 | 0.7879 | 0.9419 | 0.1237 | 0.0000 |
| reuter | 418 | 0.9902 | 0.9973 | 0.9187 | 0.9641 | 0.0622 | 0.0096 |
| wp | 385 | 0.8824 | 0.9467 | 0.7766 | 0.8026 | 0.0402 | 0.3656 |

Paired row bootstrap 95% interval for AUROC change (2,000 resamples, seed 42): [0.0393, 0.0673].

FPR counts human texts classified as AI. FNR counts AI texts classified as human. Intervals do not account for related texts or training variation.
