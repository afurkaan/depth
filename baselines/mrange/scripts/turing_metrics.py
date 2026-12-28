import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out = Path('outputs/turingbench/aa')
labels = json.loads(Path('data/turingbench-processed/manifest.json').read_text())['labels']
names = sorted(labels,key=labels.get)
test = json.loads((out/'test.json').read_text())
m = np.array(test['confusion_matrix'])
assert m.shape == (len(names),len(names)) and m.sum()==test['count']
p = m.diagonal()/m.sum(0).clip(min=1)
r = m.diagonal()/m.sum(1).clip(min=1)
f = 2*m.diagonal()/(m.sum(0)+m.sum(1)).clip(min=1)
assert np.isclose(f.mean(),test['f1_macro'])
stats = dict(precision_macro=p.mean(), recall_macro=r.mean(), f1_macro=f.mean(),
             averaging='unweighted mean over 20 classes', classes={
                 name:dict(precision=p[i], recall=r[i], f1=f[i]) for i,name in enumerate(names)})
(out/'metrics.json').write_text(json.dumps(stats,indent=2))
print(p.mean(),r.mean(),f.mean())
fig,ax = plt.subplots(figsize=(12,10),layout='constrained')
pct = 100*m/m.sum(1,keepdims=True)
im=ax.imshow(pct,cmap='Blues',vmin=0,vmax=100)
ax.set_xticks(range(len(names)),names,rotation=60,ha='right')
ax.set_yticks(range(len(names)),names)
ax.set(xlabel='Tahmin',ylabel='Gerçek sınıf',title='TuringBench • 20 sınıf | Satır yüzdeleri (≥ %1)')
for i,j in zip(*np.where(pct>=1)):
    ax.text(j,i,f'{pct[i,j]:.0f}',ha='center',va='center',color='white' if pct[i,j]>52 else '#102641',fontsize=9)
fig.colorbar(im,ax=ax,shrink=.75,label='%')
fig.savefig(out/'confusion.png',dpi=160)
