"""Rebuild app boosters and check their predictions against the evaluation."""
import json
from pathlib import Path

import numpy as np
from xgboost import XGBClassifier

from depth import trees
from depth.experiment import cache, load, predict, train

if __name__ == '__main__':
    result = json.loads((cache/'mage_test_results.json').read_text())
    name = result['winner']
    assert name == 'xgb-extra-split'
    data = load('mage_train')
    models = train(name, data, np.arange(len(data[0])))
    out = Path('depth/weights')
    for i, model in enumerate(models):
        path = out / f'depth-{i}.ubj'
        model.save_model(path)
        models[i] = XGBClassifier(n_jobs=1)
        models[i].load_model(path)
    np.testing.assert_allclose(predict(models, load('mage_test')),
                               np.load(cache/f'mage_test_{name}.npy'), atol=1e-7)
    trees.convert()        # the app reads weights/trees.npz, without XGBoost
    (out/'classifier.json').write_text(json.dumps(dict(name=name, mage=result[name]['all']),indent=2)+'\n')
