# Fine-tuned DeBERTa

The usual supervised detector, and the strongest one we compared DEPTH with on texts like its training data:
[DeBERTa-v3-base](https://huggingface.co/microsoft/deberta-v3-base) fine-tuned to tell human from AI text.

`predict.py` loads one trained model and scores a text: logit(AI) - logit(human) of the first 512 tokens. The app turns the
score into a probability with `app/option_scores.json`.

| Version | Training texts |
|---|---|
| `mrd` | MAGE, RAID and DetectRL-X, 37,700 |
| `mr`, `md`, `rd` | two of the three |
| `60k0`, `60k1` | MAGE, 57,000; two runs that differ only in the random seed |
| `mage` | MAGE, 28,500 |
| `n10000`, `n3000`, `n1000`, `n300` | MAGE, 300 to 10,000 texts |

Training: two epochs, AdamW, learning rate 2e-5, 16 texts per step, fp32. 5% of the texts were held out.
No training text is in a test set.

## Test results

AUROC on 500 human and 500 AI texts of each dataset, all of them without line breaks. Bold: the dataset was in training.

| AUROC | MAGE | FRESH | RAID | DetectRL-X | Ghostbuster |
|---|---|---|---|---|---|
| `mrd` | **0.969** | 0.992 | **0.986** | **0.999** | 0.966 |
| `mr` | **0.958** | 0.961 | **0.987** | 0.856 | 0.941 |
| `md` | **0.971** | 0.981 | 0.963 | **0.999** | 0.963 |
| `rd` | 0.845 | 0.996 | **0.986** | **1.000** | 0.981 |
| `60k0` | **0.964** | 0.832 | 0.914 | 0.626 | 0.902 |
| `60k1` | **0.963** | 0.879 | 0.945 | 0.660 | 0.935 |
| `mage` | **0.962** | 0.843 | 0.913 | 0.626 | 0.924 |
| `n10000` | **0.929** | 0.807 | 0.922 | 0.617 | 0.877 |
| `n3000` | **0.893** | 0.762 | 0.895 | 0.547 | 0.788 |
| `n1000` | **0.885** | 0.749 | 0.865 | 0.523 | 0.836 |
| `n300` | **0.796** | 0.798 | 0.794 | 0.700 | 0.844 |
| for comparison: DEPTH, network trained on the texts of `mrd` | **0.961** | 0.989 | **0.972** | **0.973** | 0.988 |

- More MAGE texts help on MAGE. On the other datasets the gain is irregular, and on DetectRL-X there is none. The two runs
  on the same 57,000 texts differ by up to 0.044, so small differences between versions mean nothing.
- The versions trained on several datasets are also better on the ones they have not seen (FRESH, Ghostbuster).

## Weights

About 740 MB per version, so they are not in git and not on the web. They are on the workstation where they were trained.
To run one on another computer, copy its folder to `models/<version>/` (`config.json`, `model.safetensors` and the
tokenizer files). It runs on the CPU in well under a second per text. Without the weights the app shows stored results for
its example texts.
