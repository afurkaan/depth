"""Generate the MAGE and external Ghostbuster comparison after both evaluations."""
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from depth.experiment import cache, load

base = 'lr-raw-all'
sets = ['mage_test', 'ghostbuster_test']
results = [json.loads((cache/f'{name}_results.json').read_text()) for name in sets]
a, b = results
best = a['winner']
assert b['winner'] == best and a['cv'] == b['cv']
print("""# DEPTH classifier comparison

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
|---|---:|---:|---:|---:|---:|""")
for key, score in a['cv'].items():
    label = f'**{key}**' if key == best else key
    vals = [score]+[r[key]['all'][m] for r in results for m in ('auroc','accuracy')]
    print('| '+label+' | '+' | '.join(f'{v:.4f}' for v in vals)+' |')
for name,r in zip(sets,results):
    print(f'\n## {name}\n\n| Group | n | LR AUROC | Selected AUROC | LR acc. | Selected acc. | Selected FPR | Selected FNR |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for k,t in r[best].items():
        if not t['n']:
            continue
        old = r[base][k]
        label = {'0':'<65','1':'65–255','2':'256+'}.get(k,k)
        vals=[old['auroc'],t['auroc'],old['accuracy'],t['accuracy'],t['fpr'],t['fnr']]
        print(f"| {label} | {t['n']} | "+' | '.join('—' if v is None else f'{v:.4f}' for v in vals)+' |')
    y=load(name)[1]
    pred=[np.load(cache/f'{name}_{k}.npy') for k in (base,best)]
    rng=np.random.default_rng(42)
    diffs=[]
    for _ in range(2000):
        idx=rng.integers(len(y),size=len(y))
        diffs.append(roc_auc_score(y[idx],pred[1][idx])-roc_auc_score(y[idx],pred[0][idx]))
    lo,hi=np.quantile(diffs,[.025,.975])
    print(f'\nPaired row bootstrap 95% interval for AUROC change (2,000 resamples, seed 42): [{lo:.4f}, {hi:.4f}].')
print('\nFPR counts human texts classified as AI. FNR counts AI texts classified as human. Intervals do not account for related texts or training variation.')
