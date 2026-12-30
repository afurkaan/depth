# Binoculars and Fast-DetectGPT

Two detectors that need no training, to compare DEPTH with: [Binoculars](https://arxiv.org/abs/2401.12070) (Hans et al.,
ICML 2024) and [Fast-DetectGPT](https://arxiv.org/abs/2310.05130) (Bao et al., ICLR 2024) with two language models.

Both ask the same question: are the words more predictable than one would expect at this place? One model, the performer,
rates the actual words. The other, the observer, says what was to be expected.

| Score | Definition | |
|---|---|---|
| `binoculars` | mean surprisal divided by mean cross-entropy of the two models | negative sign, so that higher = AI |
| `fastdetect2` | log-likelihood minus its expected value, divided by the standard deviation | higher = AI |

`pair.py` computes both from one pass of each model.

## Test results

AUROC on 500 human and 500 AI texts of each dataset, all of them without line breaks.

| AUROC | MAGE | FRESH | RAID | DetectRL-X | Ghostbuster |
|---|---|---|---|---|---|
| Binoculars | 0.669 | 0.996 | 0.886 | 0.869 | 0.990 |
| Fast-DetectGPT, two models | 0.665 | 0.997 | 0.885 | 0.876 | 0.987 |
| for comparison: zero-shot DEPTH (raw depth, Llama-2-7B) | 0.654 | 0.848 | 0.792 | 0.709 | 0.859 |

## Choices

| | Papers | Here |
|---|---|---|
| Models | Falcon-7B and Falcon-7B-Instruct (Binoculars); GPT-J and GPT-Neo-2.7B (Fast-DetectGPT) | Llama-2-7B as observer, Llama-2-7B-chat as performer. DEPTH reads the same chat model, so the app loads it once |
| Precision | not quantised | 4-bit weights with fp32 arithmetic, so that each model fits on an 11 GB card |
| Text | | first 512 tokens, line breaks and repeated spaces become one space |
| Threshold | fixed by the authors for their models | from human texts of MAGE, see [app/fit_options.py](../../app/fit_options.py) |

The scores equal those of our experiments to five decimals (checked on eight texts).
