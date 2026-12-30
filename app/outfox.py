"""Evaluate deployed detector checkpoints on the three bundled OUTFOX conditions."""
import gzip
import hashlib
import json
from pathlib import Path
import sys

from app.detectors import MRangeDetector, SGGATD

cache = Path('depth/cache')
names = ['test', 'dipper', 'outfox']


class Depth:
    """DEPTH on GPT-2-XL with the three XGBoost classifiers. The app uses the Llama-2 network instead."""
    def load(self):
        from depth import scorer, trees
        from depth.features import classify
        self.reader, self.classify, self.classifiers = scorer.DepthReader(), classify, trees.load()


models = {'depth':Depth, 'mrange':MRangeDetector, 'sgg':SGGATD}


def groups():
    root = Path('baselines/mrange')
    index = json.loads((root/'datasets/index.json').read_text())
    result = {}
    for name in names:
        e = index[f'data/outfox-processed/{name}.jsonl']
        raw = b''.join(gzip.decompress((root/p).read_bytes()) for p in e['parts'])
        assert hashlib.sha256(raw).hexdigest() == e['sha256']
        rows = list(map(json.loads,raw.splitlines()))
        assert [r['label'] for r in rows] == [0]*500+[1]*500
        human = [r['text'] for r in rows[:500]]
        assert result.setdefault('human',human) == human
        result[name] = [r['text'] for r in rows[500:]]
    return result


def score(name):
    cache.mkdir(exist_ok=True)
    d = models[name]()
    d.load()
    path = cache/f'outfox_{name}.jsonl'
    seen = dict(map(json.loads,path.read_text().splitlines())) if path.exists() else {}
    with path.open('a', buffering=1) as out:
        for group, texts in groups().items():
            for i,text in enumerate(texts):
                key = hashlib.sha256(text.encode()).hexdigest()
                if key not in seen:
                    if name=='depth':
                        import numpy as np
                        from depth.scorer import raw_depth
                        r = d.reader.read(' '.join(text.split()))
                        p = d.classify(d.classifiers,r) if raw_depth(r) is not None and np.isfinite(r.features).all() else None
                    else:
                        p = next(d.run(text))['p_ai']
                    seen[key] = p
                    out.write(json.dumps([key,p],allow_nan=False)+'\n')
                if i%100==99:
                    print(group,i+1,flush=True)


if __name__=='__main__' and sys.argv[1] in models:
    score(sys.argv[1])


def report():
    import numpy as np
    from sklearn.metrics import roc_auc_score, f1_score

    overlap = json.loads((cache/'outfox_overlap.json').read_text())
    assert not any(v for parts in overlap.values() for v in parts.values())
    rows = groups()
    predictions = {}
    for name in models:
        scores = dict(map(json.loads,(cache/f'outfox_{name}.jsonl').read_text().splitlines()))
        predictions[name] = {k: np.array([scores[hashlib.sha256(t.encode()).hexdigest()]
                                         for t in texts],float) for k,texts in rows.items()}
    mask = {k:np.logical_and.reduce([np.isfinite(p[k]) for p in predictions.values()])
            for k in rows}
    print("""# OUTFOX external evaluation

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
|---|---|---:|---:|---:|---:|---:|---:|---:|""")
    detected = {}
    labels = {'depth':'DEPTH','mrange':'M-Range','sgg':'SGG-ATD'}
    for name,p in predictions.items():
        detected[name] = {k: v>=.5 if name=='depth' else v>.5 for k,v in p.items()}
    for k in names:
        for name,p in predictions.items():
            a = detected[name]
            neg, pos = a['human'][mask['human']], a[k][mask[k]]
            y = np.r_[np.zeros(len(neg)),np.ones(len(pos))]
            prob = np.r_[p['human'][mask['human']],p[k][mask[k]]]
            pred = np.r_[neg,pos]
            vals = [roc_auc_score(y,prob),(y==pred).mean(),f1_score(y,pred),pos.mean(),neg.mean()]
            delta = 100*(pos.mean()-a['test'][mask['test']].mean())
            print(f"| {k} | {labels[name]} | {len(y)} | "+' | '.join(f'{v:.4f}' for v in vals)+f' | {delta:+.1f} |')
    print('\n## DIPPER paired changes\n')
    print('| Detector | Detected originals | Missed after rewrite | Evasion among detected | Newly detected |')
    print('|---|---:|---:|---:|---:|')
    both = mask['test'] & mask['dipper']
    for name,d in detected.items():
        a,b = d['test'][both],d['dipper'][both]
        missed = (a & ~b).sum()
        print(f'| {labels[name]} | {a.sum()} | {missed} | {missed/a.sum():.2%} | {(~a & b).sum()} |')
    print("""
## Reproduction

From the repository root with the DEPTH experiment environment, MAGE CSVs and app models installed,
run the commands below. Remove stale outfox score caches before changing checkpoints.
The audit uses the SGG checkpoint's held-out indices and assumes the original RAIDAR row order.

```bash
.venv/bin/python baselines/sgg-atd/src/download_data.py
.venv/bin/python -m app.outfox_audit
for detector in depth sgg mrange; do .venv/bin/python -m app.outfox "$detector"; done
.venv/bin/python -m app.outfox report > OUTFOX_COMPARISON.md
```""")


if __name__=='__main__' and sys.argv[1]=='report':
    report()
