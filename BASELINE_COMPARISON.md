# App detector comparison

[External OUTFOX evaluation](OUTFOX_COMPARISON.md)

The same source texts are passed through each detector's own preprocessing.
DEPTH uses the cached XGBoost experiment predictions. Length groups use its scored tokens.
SGG-ATD uses the joint RAIDAR checkpoint. M-Range uses Ghostbuster indomain_all.
DEPTH trained on MAGE. Neither test set is external to all three models.
AUROC is pooled across texts. Error rates are conditional on the true class.
Unscored rows are excluded from all three models for paired comparisons.
Threshold 0.5, with ties assigned to AI for DEPTH and human for both baselines.

After the DEPTH experiments run `python -m app.compare_detectors sgg`, then
`python -m app.compare_detectors mrange`, then `python -m app.compare_detectors report`.


## MAGE

Common predictions: 500 / 500

DEPTH abstentions: 0

SGG-ATD abstentions: 0

M-Range abstentions: 0

| Group | n | Detector | AUROC | Accuracy | AI F1 | Human → AI | AI → human |
|---|---:|---|---:|---:|---:|---:|---:|
| All | 500 | DEPTH | 0.8921 | 0.8040 | 0.7958 | 0.1560 | 0.2360 |
| All | 500 | SGG-ATD | 0.4752 | 0.4920 | 0.2825 | 0.2160 | 0.8000 |
| All | 500 | M-Range | 0.5680 | 0.5500 | 0.1993 | 0.0120 | 0.8880 |
| <65 | 142 | DEPTH | 0.6440 | 0.6197 | 0.6301 | 0.3913 | 0.3699 |
| <65 | 142 | SGG-ATD | 0.5364 | 0.5141 | 0.4651 | 0.3768 | 0.5890 |
| <65 | 142 | M-Range | 0.4973 | 0.4930 | 0.0270 | 0.0000 | 0.9863 |
| 65–255 | 205 | DEPTH | 0.8911 | 0.8293 | 0.8066 | 0.0762 | 0.2700 |
| 65–255 | 205 | SGG-ATD | 0.4679 | 0.4976 | 0.2482 | 0.1905 | 0.8300 |
| 65–255 | 205 | M-Range | 0.5028 | 0.5707 | 0.2542 | 0.0286 | 0.8500 |
| 256+ | 153 | DEPTH | 0.9867 | 0.9412 | 0.9412 | 0.0526 | 0.0649 |
| 256+ | 153 | SGG-ATD | 0.4537 | 0.4641 | 0.0682 | 0.1053 | 0.9610 |
| 256+ | 153 | M-Range | 0.7186 | 0.5752 | 0.2697 | 0.0000 | 0.8442 |
| cmv | 52 | DEPTH | 0.9512 | 0.8269 | 0.8000 | 0.0385 | 0.3077 |
| cmv | 52 | SGG-ATD | 0.5710 | 0.5385 | 0.1429 | 0.0000 | 0.9231 |
| cmv | 52 | M-Range | 0.6405 | 0.5577 | 0.2069 | 0.0000 | 0.8846 |
| eli5 | 51 | DEPTH | 0.9108 | 0.8235 | 0.8163 | 0.1200 | 0.2308 |
| eli5 | 51 | SGG-ATD | 0.6169 | 0.5686 | 0.3529 | 0.0800 | 0.7692 |
| eli5 | 51 | M-Range | 0.4169 | 0.5294 | 0.1429 | 0.0000 | 0.9231 |
| hswag | 45 | DEPTH | 0.7431 | 0.7333 | 0.7391 | 0.2727 | 0.2609 |
| hswag | 45 | SGG-ATD | 0.3715 | 0.4000 | 0.2286 | 0.3636 | 0.8261 |
| hswag | 45 | M-Range | 0.6364 | 0.4889 | 0.0000 | 0.0000 | 1.0000 |
| roct | 52 | DEPTH | 0.8180 | 0.7115 | 0.7170 | 0.3077 | 0.2692 |
| roct | 52 | SGG-ATD | 0.3491 | 0.3846 | 0.3333 | 0.5385 | 0.6923 |
| roct | 52 | M-Range | 0.5740 | 0.5577 | 0.2069 | 0.0000 | 0.8846 |
| sci_gen | 51 | DEPTH | 0.9692 | 0.9020 | 0.8889 | 0.0000 | 0.2000 |
| sci_gen | 51 | SGG-ATD | 0.4292 | 0.4902 | 0.3158 | 0.2692 | 0.7600 |
| sci_gen | 51 | M-Range | 0.4631 | 0.5490 | 0.1481 | 0.0000 | 0.9200 |
| squad | 51 | DEPTH | 0.8969 | 0.8235 | 0.8000 | 0.0769 | 0.2800 |
| squad | 51 | SGG-ATD | 0.3615 | 0.4510 | 0.1250 | 0.1923 | 0.9200 |
| squad | 51 | M-Range | 0.5385 | 0.5294 | 0.0769 | 0.0000 | 0.9600 |
| tldr | 50 | DEPTH | 0.8576 | 0.7800 | 0.7925 | 0.2800 | 0.1600 |
| tldr | 50 | SGG-ATD | 0.5136 | 0.4600 | 0.3077 | 0.3200 | 0.7600 |
| tldr | 50 | M-Range | 0.6000 | 0.5800 | 0.4000 | 0.1200 | 0.7200 |
| wp | 50 | DEPTH | 0.9888 | 0.9400 | 0.9388 | 0.0400 | 0.0800 |
| wp | 50 | SGG-ATD | 0.4976 | 0.5200 | 0.4286 | 0.3200 | 0.6400 |
| wp | 50 | M-Range | 0.6992 | 0.6000 | 0.3333 | 0.0000 | 0.8000 |
| xsum | 50 | DEPTH | 0.9264 | 0.8200 | 0.8163 | 0.1600 | 0.2000 |
| xsum | 50 | SGG-ATD | 0.5872 | 0.5600 | 0.2143 | 0.0000 | 0.8800 |
| xsum | 50 | M-Range | 0.6576 | 0.6000 | 0.3333 | 0.0000 | 0.8000 |
| yelp | 48 | DEPTH | 0.7760 | 0.6667 | 0.6522 | 0.2917 | 0.3750 |
| yelp | 48 | SGG-ATD | 0.4280 | 0.5417 | 0.2667 | 0.0833 | 0.8333 |
| yelp | 48 | M-Range | 0.5469 | 0.5000 | 0.0000 | 0.0000 | 1.0000 |

## GHOSTBUSTER

Common predictions: 1199 / 1199

DEPTH abstentions: 0

SGG-ATD abstentions: 0

M-Range abstentions: 0

| Group | n | Detector | AUROC | Accuracy | AI F1 | Human → AI | AI → human |
|---|---:|---|---:|---:|---:|---:|---:|
| All | 1199 | DEPTH | 0.9683 | 0.9049 | 0.9037 | 0.0741 | 0.1157 |
| All | 1199 | SGG-ATD | 0.7678 | 0.6489 | 0.5507 | 0.1246 | 0.5736 |
| All | 1199 | M-Range | 1.0000 | 0.9958 | 0.9959 | 0.0000 | 0.0083 |
| 65–255 | 58 | DEPTH | 0.6806 | 0.6207 | 0.3529 | 0.1667 | 0.7273 |
| 65–255 | 58 | SGG-ATD | 0.7790 | 0.6724 | 0.6122 | 0.3333 | 0.3182 |
| 65–255 | 58 | M-Range | 1.0000 | 0.9483 | 0.9268 | 0.0000 | 0.1364 |
| 256+ | 1141 | DEPTH | 0.9750 | 0.9194 | 0.9200 | 0.0681 | 0.0926 |
| 256+ | 1141 | SGG-ATD | 0.7726 | 0.6477 | 0.5473 | 0.1111 | 0.5832 |
| 256+ | 1141 | M-Range | 1.0000 | 0.9982 | 0.9983 | 0.0000 | 0.0034 |
| essay | 396 | DEPTH | 0.9986 | 0.9419 | 0.9481 | 0.1237 | 0.0000 |
| essay | 396 | SGG-ATD | 0.9507 | 0.8636 | 0.8650 | 0.0914 | 0.1762 |
| essay | 396 | M-Range | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 |
| reuter | 418 | DEPTH | 0.9973 | 0.9641 | 0.9650 | 0.0622 | 0.0096 |
| reuter | 418 | SGG-ATD | 0.7879 | 0.5239 | 0.0995 | 0.0048 | 0.9474 |
| reuter | 418 | M-Range | 1.0000 | 0.9976 | 0.9976 | 0.0000 | 0.0048 |
| wp | 385 | DEPTH | 0.9467 | 0.8026 | 0.7564 | 0.0402 | 0.3656 |
| wp | 385 | SGG-ATD | 0.6267 | 0.5636 | 0.4684 | 0.2814 | 0.6022 |
| wp | 385 | M-Range | 1.0000 | 0.9896 | 0.9891 | 0.0000 | 0.0215 |
