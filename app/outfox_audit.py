"""Check overlap in normalized full texts and inspect attack alignment."""
import gzip
import json
import re
from pathlib import Path

import torch
from sklearn.feature_extraction.text import TfidfVectorizer

from app.outfox import groups,cache
from depth.fit import sample_mage


def norm(text):
    return re.sub(r'[\W_]+','',text.casefold())


def audit():
    rows=groups()
    ck=torch.load('baselines/sgg-atd/weights/sgg-atd-all.pt',map_location='cpu',weights_only=True)
    train=set()
    for d in ck['domains']:
        hold=set(ck['test_idx'][d])
        for i,r in enumerate(map(json.loads,open(f'baselines/sgg-atd/data/{d}.jsonl'))):
            if i not in hold:
                train.add(norm(r['text']))
    base=Path('baselines/mrange')
    idx=json.loads((base/'datasets/index.json').read_text())
    entry=idx['data/ghostbuster-indomain/all/train.jsonl']
    raw=b''.join(gzip.decompress((base/p).read_bytes()) for p in entry['parts'])
    pools={'sgg':train,'mrange':{norm(r['text']) for r in map(json.loads,raw.splitlines())},
           'depth':{norm(r[1]) for r in sample_mage('mage_train.csv',3000)}}
    overlap={name:{key:[i for i,t in enumerate(texts) if norm(t) in pool]
                   for key,texts in rows.items()} for name,pool in pools.items()}
    (cache/'outfox_overlap.json').write_text(json.dumps(overlap))
    for name,c in overlap.items():
        print(name,{k:len(v) for k,v in c.items()})
    for attack in ('dipper','outfox'):
        z=TfidfVectorizer(stop_words='english').fit_transform(rows['test']+rows[attack])
        sim=(z[:500]@z[500:].T).toarray()
        print(attack,'top1 aligned',sum(sim.argmax(0)==range(500)),sim.diagonal().mean(),sim.mean())
    for k,v in rows.items():
        print(k,len(set(v)),sum(not norm(s) for s in v))


if __name__=='__main__':
    audit()
