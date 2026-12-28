# OUTFOX external evaluation

No detectors were retrained or recalibrated. DEPTH uses the MAGE length-specific XGBoost models.
M-Range uses Ghostbuster indomain_all, not the separate OUTFOX-trained checkpoint.
SGG-ATD uses the joint RAIDAR checkpoint. None of the 2,000 source texts matched a detector's
supervised training text after removing punctuation, spaces and underscores and folding case.
This does not rule out shared prompts, related sources or pretraining overlap.

Each condition reuses the same 500 human essays. The other 500 essays are original ChatGPT
outputs, [DIPPER rewrites](https://github.com/ryuryukke/OUTFOX/blob/main/src/attacking/dipper_attacking.py)
or [OUTFOX generations](https://github.com/ryuryukke/OUTFOX/blob/main/src/attacking/outfox_attacking.py).
Only DIPPER rewrites the original generated text in source order. OUTFOX uses a task and human
reference. The three conditions are not independent.

Scores use each detector's own preprocessing and threshold 0.5. Ties count as AI for DEPTH
and human for both baselines. Rows without a prediction are excluded for all detectors.
AI recall is the detection rate among generated texts. FPR is the fraction of human essays
flagged as AI. Changes in AI recall are percentage points relative to original ChatGPT.

| Condition | Detector | n | AUROC | Accuracy | AI F1 | AI recall | FPR | Recall change (pp) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| test | DEPTH | 1000 | 0.9511 | 0.9000 | 0.8994 | 0.8940 | 0.0940 | +0.0 |
| test | M-Range | 1000 | 0.9010 | 0.5740 | 0.2578 | 0.1480 | 0.0000 | +0.0 |
| test | SGG-ATD | 1000 | 0.8879 | 0.6280 | 0.4114 | 0.2600 | 0.0040 | +0.0 |
| dipper | DEPTH | 1000 | 0.6990 | 0.5880 | 0.3959 | 0.2700 | 0.0940 | -62.4 |
| dipper | M-Range | 1000 | 0.9177 | 0.5010 | 0.0040 | 0.0020 | 0.0000 | -14.6 |
| dipper | SGG-ATD | 1000 | 0.6915 | 0.5190 | 0.0803 | 0.0420 | 0.0040 | -21.8 |
| outfox | DEPTH | 1000 | 0.9970 | 0.9480 | 0.9501 | 0.9900 | 0.0940 | +9.6 |
| outfox | M-Range | 1000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | +85.2 |
| outfox | SGG-ATD | 1000 | 0.9811 | 0.8630 | 0.8420 | 0.7300 | 0.0040 | +47.0 |

## DIPPER paired changes

| Detector | Detected originals | Missed after rewrite | Evasion among detected | Newly detected |
|---|---:|---:|---:|---:|
| DEPTH | 447 | 336 | 75.17% | 24 |
| M-Range | 74 | 73 | 98.65% | 0 |
| SGG-ATD | 130 | 112 | 86.15% | 3 |

## Reproduction

From the repository root with the DEPTH experiment environment, MAGE CSVs and app models installed,
run the commands below. Remove stale outfox score caches before changing checkpoints.
The audit uses the SGG checkpoint's held-out indices and assumes the original RAIDAR row order.

```bash
.venv/bin/python baselines/sgg-atd/src/download_data.py
.venv/bin/python -m app.outfox_audit
for detector in depth sgg mrange; do .venv/bin/python -m app.outfox "$detector"; done
.venv/bin/python -m app.outfox report > OUTFOX_COMPARISON.md
```
