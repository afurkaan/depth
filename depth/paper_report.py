"""Paired inference for mean AUROC across fixed seeds, and training-only calibration."""
import csv
import numpy as np
from scipy.special import logit
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, f1_score, roc_curve
from depth.paper import BLOCKS, GROUPS, OUT, SEEDS


def placements(y, scores):
    # Mean of seed-specific pairwise wins, not AUC of averaged predictions.
    def wins(a,b):
        b = np.sort(b)
        return (b.searchsorted(a,'left') + b.searchsorted(a,'right'))/(2*len(b))
    pos, neg = scores[:,y==1], scores[:,y==0]
    return (np.mean([wins(a,b) for a,b in zip(pos,neg)],axis=0),
            np.mean([wins(-b,-a) for a,b in zip(pos,neg)],axis=0))


def contrast(full, reduced):
    diff = [a-b for a,b in zip(full,reduced)]
    delta = diff[0].mean()
    se = np.sqrt(sum(v.var(ddof=1)/len(v) for v in diff))
    p = 2*norm.sf(abs(delta)/se) if se else float(delta==0)
    return delta,se,p


def holm(values):
    order = np.argsort(values)
    out = np.empty(len(order))
    out[order] = np.minimum(1,np.maximum.accumulate(np.array(values)[order]*np.arange(len(order),0,-1)))
    return out


def calibration(y,p):
    bins = np.minimum((10*p).astype(int),9)
    return sum(abs((p-y)[bins==i].sum()) for i in range(10))/len(y)


def rates(y,p,t):
    a = p>=t
    return [(a==y).mean(),f1_score(y,a),a[y==0].mean(),a[y==1].mean()]


def main():
    labels = np.load(OUT/'labels.npz')
    scores = {k:np.stack([np.load(OUT/f'{k}_{s}.npy') for s in SEEDS]) for k in GROUPS}
    datasets = {'MAGE':slice(0,500),'Ghostbuster':slice(500,None)}
    comparisons = {}
    with open('depth/PAPER_SEEDS.csv','w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['dataset','features','seed','auroc','accuracy','f1_ai','fpr','recall_ai'])
        for name,idx in datasets.items():
            y = labels['test'][idx]
            for k,v in scores.items():
                a = v[:,idx]
                metrics = np.array([[roc_auc_score(y,p),*rates(y,p,.5)] for p in a])
                for s,row in zip(SEEDS,metrics):
                    writer.writerow([name,k,s,*row])
                pair = placements(y,a)
                np.testing.assert_allclose([part.mean() for part in pair],metrics[:,0].mean())
                if k=='Full':
                    ref = pair
                comparisons[name,k] = (metrics,contrast(ref,pair))
    keys = [i for i in comparisons if i[1]!='Full']
    adjusted = dict(zip(keys,holm([comparisons[i][1][-1] for i in keys])))
    print("""# DEPTH classifier ablations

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
exploratory results on previously inspected test sets.""")
    for name,idx in datasets.items():
        print(f'\n## {name} (n={len(labels["test"][idx])})\n')
        print('| Features | Inputs | AUROC | Accuracy | AI F1 | Delta [95% CI] | p | Holm p |')
        print('|---|---:|---:|---:|---:|---:|---:|---:|')
        for k,cols in GROUPS.items():
            m,(d,se,p) = comparisons[name,k]
            vals = ' | '.join(f'{v.mean():.4f} ± {v.std(ddof=1):.4f}' for v in m.T[:3])
            tail = '— | — | —' if k=='Full' else f'{d:+.4f} [{d-1.96*se:+.4f}, {d+1.96*se:+.4f}] | {p:.3g} | {adjusted[name,k]:.3g}'
            print(f'| {k} | {len(cols)} | {vals} | {tail} |')
    explain(labels,datasets)
    thresholds(labels,datasets,scores['Full'][0])


def explain(labels,datasets):
    info = np.load(OUT/'importance.npz')
    print("""
## Feature importance

Seed 42 only. Exact native XGBoost TreeSHAP contributions on the raw log-odds
scale summed with the bias reproduce each margin. Group values are the mean absolute
sum of signed contributions within each group. Gain averages normalized split gain
across the three length models with equal weight. Correlated features may split credit.
These are associations, not causal effects.

| Group | Summed gain | MAGE mean absolute group SHAP | Ghostbuster mean absolute group SHAP |
|---|---:|---:|---:|""")
    for k,(lo,hi) in BLOCKS.items():
        gain = info['gain'][:,lo:hi].sum(1).mean()
        vals = [abs(info['shap'][idx,lo:hi].sum(1)).mean() for idx in datasets.values()]
        print(f'| {k} | {gain:.4f} | {vals[0]:.4f} | {vals[1]:.4f} |')
    names = ['log likelihood','log rank','entropy']+[f'layer {i}' for i in range(49)]
    names += [f'delta {i} to {i+1}' for i in range(48)]
    names += [f'{b} {s}' for b in ('1–8','9–24','25–40','41–48') for s in ('sum','sd','abs mean','min','max','positive share')]
    names += ['curvature','max gap','min gap','entropy gap']
    names += [f'{g} {s}' for g in ('depth','word surprisal') for s in ('mean','sd','p10','p25','p50','p75','p90')]
    assert len(names)==142
    print('\n| Feature (top 10 on MAGE) | MAGE mean absolute SHAP | Ghostbuster mean absolute SHAP |\n|---|---:|---:|')
    a,b = [abs(info['shap'][idx]).mean(0) for idx in datasets.values()]
    for i in np.argsort(-a)[:10]:
        print(f'| {names[i]} | {a[i]:.4f} | {b[i]:.4f} |')


def thresholds(labels,datasets,pred):
    y=labels['y']
    oof=np.load(OUT/'oof.npy')
    def transform(p):
        return logit(np.clip(p,1e-6,1-1e-6))[:,None]
    clf=LogisticRegression(C=1e6,tol=1e-10).fit(transform(oof),y)
    prob=clf.predict_proba(transform(pred))[:,1]
    f,t,cut=roc_curve(y,oof,drop_intermediate=False)
    choices={'Default':.5,'Youden':cut[np.argmax(t-f)]}
    for cap in (.01,.05):
        choices[f'FPR ≤ {cap:.0%}']=cut[np.argmax(np.where(f<=cap,t,-1))]
    print("""
## Training-only calibration and thresholds

Seed 42. The logistic calibrator fits clipped logits of five-fold out-of-fold MAGE
training predictions. Thresholds maximize Youden J or recall under the indicated
training false positive rate limit. Ties use the highest threshold. Limits do not
guarantee the same test FPR. ECE uses ten equal-width probability bins. Calibration
and threshold experiments are separate. Only the Platt row uses calibrated scores.
The deployed app still uses raw scores at 0.5.
""")
    print(f'Calibrated logit = {clf.coef_[0,0]:.6f} × raw logit {clf.intercept_[0]:+.6f}.')
    print('\n| Test | Policy | Threshold | Accuracy | AI F1 | FPR | AI recall | Brier | ECE |\n|---|---|---:|---:|---:|---:|---:|---:|---:|')
    for name,idx in datasets.items():
        y=labels['test'][idx]
        for key,threshold in {**choices,'Platt':.5}.items():
            p=(prob if key=='Platt' else pred)[idx]
            vals=[*rates(y,p,threshold),np.mean((p-y)**2),calibration(y,p)]
            print(f'| {name} | {key} | {threshold:.6f} | '+' | '.join(f'{v:.4f}' for v in vals)+' |')
    print("""
## Reproduction

With the experiment caches in place, run from the repo root.

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m depth.paper
.venv/bin/python -m depth.paper_report > depth/PAPER_RESULTS.md
```""")


if __name__=='__main__':
    main()
