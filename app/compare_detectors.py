"""Run from repo root after DEPTH experiments: python -m app.compare_detectors [sgg|mrange|report]."""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from app.detectors import MRangeDetector, SGGATD
from app.evaluate_mrange import mage, ghostbuster

cache = Path('depth/cache')


def evaluate(name):
    d = {'sgg': SGGATD, 'mrange': MRangeDetector}[name]()
    d.load()
    for dataset, rows in [('mage',mage()), ('ghostbuster',ghostbuster())]:
        out = cache/f'{dataset}_{name}.jsonl'
        with out.open('w') as f:
            for i,(domain,text,y) in enumerate(rows):
                p = next(d.run(text))['p_ai']
                f.write(json.dumps([domain,y,p])+'\n')
                if i%100==99:
                    f.flush()
                    print(dataset,i+1,flush=True)


if __name__ == '__main__' and sys.argv[1]!='report':
    evaluate(sys.argv[1])


def report(dataset):
    rows = list(map(json.loads, (cache/f'{dataset}_test.jsonl').read_text().splitlines()))
    y = np.array([not r['human'] for r in rows])
    tokens = np.array([r['tokens'] for r in rows])
    domains = np.array([r['domain'] for r in rows])
    expected = 500 if dataset=='mage' else 1199
    assert len(y)==expected
    if dataset=='mage':
        from depth.fit import sample_mage
        assert [r['row'] for r in rows] == [r[0] for r in sample_mage('mage_test.csv',250)]
    else:
        assert [r['row'] for r in rows] == list(range(expected))
    scores = {'DEPTH': np.load(cache/f'{dataset}_test_xgb-extra-split.npy')}
    for key,label in [('sgg','SGG-ATD'), ('mrange','M-Range')]:
        test = list(map(json.loads,(cache/f'{dataset}_{key}.jsonl').read_text().splitlines()))
        assert [r[1] for r in test] == y.tolist()
        scores[label] = np.array([r[2] for r in test],float)
    common = np.logical_and.reduce([np.isfinite(p) for p in scores.values()])
    print(f'\n## {dataset.upper()}\n')
    print('Common predictions:', int(common.sum()), '/', len(y))
    for name,p in scores.items():
        print(f'\n{name} abstentions: {np.isnan(p).sum()}')
    print('\n| Group | n | Detector | AUROC | Accuracy | AI F1 | Human → AI | AI → human |')
    print('|---|---:|---|---:|---:|---:|---:|---:|')
    groups={'All':common, '<65':tokens<65, '65–255':(tokens>=65)&(tokens<256), '256+':tokens>=256}
    groups.update({k:domains==k for k in sorted(set(domains))})
    for group,mask in groups.items():
        idx = mask & common
        if not idx.any(): continue
        for name,p in scores.items():
            t = y[idx]
            q = p[idx]
            pred = q>=.5 if name=='DEPTH' else q>.5
            auc = roc_auc_score(t,q) if len(set(t))==2 else np.nan
            f1 = 2*(pred&t).sum()/max(1,int(pred.sum()+t.sum()))
            values = [auc,(t==pred).mean(),f1,pred[~t].mean(),(~pred[t]).mean()]
            print(f'| {group} | {len(t)} | {name} | '+' | '.join(f'{v:.4f}' for v in values)+' |')


if __name__ == '__main__' and sys.argv[1]=='report':
    print("""# App detector comparison

The same source texts are passed through each detector's own preprocessing.
DEPTH uses the cached XGBoost experiment predictions. Length groups use its scored tokens.
SGG-ATD uses the joint RAIDAR checkpoint. M-Range uses Ghostbuster indomain_all.
DEPTH trained on MAGE. Neither test set is external to all three models.
AUROC is pooled across texts. Error rates are conditional on the true class.
Unscored rows are excluded from all three models for paired comparisons.
Threshold 0.5, with ties assigned to AI for DEPTH and human for both baselines.

After the DEPTH experiments run `python -m app.compare_detectors sgg`, then
`python -m app.compare_detectors mrange`, then `python -m app.compare_detectors report`.
""")
    for dataset in ['mage','ghostbuster']:
        report(dataset)
