"""Score the bundled Ghostbuster test split without fitting on it."""
import gzip
import hashlib
import json
from pathlib import Path

from depth.fit import clean, sample_mage, score_texts
from depth.scorer import DepthReader

if __name__ == '__main__':
    base = Path('baselines/mrange')
    entry = json.loads((base/'datasets/index.json').read_text())['data/ghostbuster-indomain/all/test.jsonl']
    data = b''.join(gzip.decompress((base/p).read_bytes()) for p in entry['parts'])
    assert hashlib.sha256(data).hexdigest() == entry['sha256']
    seen = {r[1].lower() for r in sample_mage('mage_train.csv', 3000)}
    rows = [(i, clean(r['text']), r['label'] == 0, r['domain'])
            for i, r in enumerate(map(json.loads, data.splitlines()))]
    kept = [r for r in rows if r[1].lower() not in seen]
    print('Excluded MAGE training matches:', len(rows)-len(kept), flush=True)
    score_texts(DepthReader(), kept, 'depth/cache/ghostbuster_test.jsonl')
