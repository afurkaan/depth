"""Select models on MAGE training folds, then evaluate frozen candidates."""
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from depth.features import enrich, length_bin

cache = Path('depth/cache')


def load(name):
    rows = list(map(json.loads, (cache/(name+'.jsonl')).read_text().splitlines()))
    expected = {'mage_train':6000, 'mage_test':500, 'ghostbuster_test':1199}
    if len(rows) != expected[name]:
        raise ValueError(f'{name}: expected {expected[name]} rows, got {len(rows)}')
    x = np.stack([enrich(r['features'], r['depth'], r['final']) for r in rows])
    assert np.isfinite(x).all() and len({r['row'] for r in rows}) == len(rows)
    return (x, np.array([int(not r['human']) for r in rows]),
            np.array([length_bin(r['tokens']) for r in rows]), np.array([r['domain'] for r in rows]))


def estimator(kind):
    if kind == 'xgb':
        return XGBClassifier(n_estimators=180, learning_rate=.05, max_depth=4,
            min_child_weight=5, subsample=.85, colsample_bytree=.8, n_jobs=4, random_state=42)
    if kind == 'mlp':
        clf = MLPClassifier(hidden_layer_sizes=(64, 16), alpha=.1, early_stopping=True,
                            max_iter=200, n_iter_no_change=15, random_state=42)
    else:
        clf = LogisticRegression(max_iter=5000, class_weight='balanced')
    return make_pipeline(StandardScaler(), clf)


def train(name, data, idx):
    kind, mode, split = name.split('-')
    x, y, bins, _ = data
    x = x[:, :52] if mode == 'raw' else x
    models = []
    for b in range(3 if split == 'split' else 1):
        i = idx[bins[idx] == b] if split == 'split' else idx
        models.append(estimator(kind).fit(x[i], y[i]))
    return models


def predict(models, data):
    x, _, bins, _ = data
    out = np.empty(len(x))
    for b, model in enumerate(models):
        idx = bins == b if len(models)>1 else np.ones(len(x), bool)
        if idx.any():
            out[idx] = model.predict_proba(x[idx, :model.n_features_in_])[:, 1]
    return out


def select(data):
    x, y, bins, domain = data
    folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(x, [f'{d}/{v}' for d,v in zip(domain,y)]))
    result = {}
    for kind in ('lr','xgb','mlp'):
        for mode in ('raw','extra'):
            for split in ('all','split'):
                name = '-'.join((kind,mode,split))
                scores = []
                for tr, val in folds:
                    p = predict(train(name, data, tr), tuple(a[val] for a in data))
                    scores.append(roc_auc_score(y[val],p))
                result[name] = float(np.mean(scores))
                print(name, result[name], flush=True)
    winner = max(result, key=result.get)
    (cache/'selection.json').write_text(json.dumps(dict(winner=winner, cv=result),indent=2))


def metrics(data,p):
    _, y, bins, domains = data
    groups = {'all': np.ones(len(y),bool), **{str(b):bins==b for b in range(3)},
              **{d:domains==d for d in np.unique(domains)}}
    return {key:dict(n=int(m.sum()), auroc=roc_auc_score(y[m],p[m]) if len(set(y[m]))==2 else None,
                     accuracy=float(((p[m]>=.5)==y[m]).mean()) if m.any() else None,
                     fpr=float((p[m&(y==0)]>=.5).mean()) if (m&(y==0)).any() else None,
                     fnr=float((p[m&(y==1)]<.5).mean()) if (m&(y==1)).any() else None)
            for key,m in groups.items()}


if __name__ == '__main__':
    data = load('mage_train')
    if sys.argv[1] == 'select':
        select(data)
    else:
        result = json.loads((cache/'selection.json').read_text())
        test = load(sys.argv[1])
        for name in result['cv']:
            p = predict(train(name, data, np.arange(len(data[0]))),test)
            result[name] = metrics(test,p)
            print(name,result[name]['all'],flush=True)
            np.save(cache/(sys.argv[1]+'_'+name+'.npy'),p)
        (cache/(sys.argv[1]+'_results.json')).write_text(json.dumps(result,indent=2))
