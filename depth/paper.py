"""Fixed length-specific XGBoost ablations. Run from the repository root."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from sklearn.model_selection import StratifiedKFold
from xgboost import DMatrix
from depth.experiment import load, estimator, cache

SEEDS = [42, 7, 17, 73, 101]
SETS = ['mage_test', 'ghostbuster_test']
BLOCKS = {'Final':(0,3), 'Profile':(3,52), 'Delta':(52,100),
          'Bands':(100,124), 'Shape':(124,128), 'Depth':(128,135), 'Word':(135,142)}
A = np.arange(142)
GROUPS = {'Full':A, 'Final only':A[:3], 'Profile only':A[3:52],
          'Original 52':A[:52], 'No changes':np.r_[A[:52],A[127:]],
          'No word stats':A[:128], 'No intermediate layers':np.r_[A[:3],127]}
GROUPS['Final plus word summaries'] = np.r_[A[:3],127,A[135:142]]
for key,(lo,hi) in BLOCKS.items():
    GROUPS['No '+key] = np.delete(A, np.s_[lo:hi])
OUT = cache/'paper'


def run():
    OUT.mkdir(exist_ok=True)
    train = load('mage_train')
    tests = [load(name) for name in SETS]
    x,y,bins,domains = train
    test_x, test_y, test_bins = [np.concatenate([t[i] for t in tests]) for i in range(3)]
    assert x.shape == (6000,142)
    np.savez(OUT/'labels.npz', y=train[1], test=test_y, bins=test_bins)
    def fit(task):
        key, seed, idx, valid = task
        cols = GROUPS[key]
        xt, bt = (test_x,test_bins) if valid is None else (x[valid], bins[valid])
        prob = np.empty(len(xt))
        explain = valid is None and key=='Full' and seed==42
        if explain:
            shap = np.empty_like(xt)
            gain = np.zeros((3,len(cols)))
        for b in range(3):
            i = idx[bins[idx]==b]
            j = bt==b
            model = estimator('xgb').set_params(random_state=seed,n_jobs=2)
            model.fit(x[i][:,cols], y[i])
            z = xt[j][:,cols]
            prob[j] = model.predict_proba(z)[:,1]
            if explain:
                gain[b] = model.feature_importances_
                values = model.get_booster().predict(DMatrix(z, nthread=2),pred_contribs=True)
                np.testing.assert_allclose(values.sum(1),model.predict(z, output_margin=True),atol=3e-5)
                shap[j] = values[:,:-1]
        if explain:
            for name,p in zip(SETS,np.split(prob,[500])):
                np.testing.assert_allclose(p,np.load(cache/f'{name}_xgb-extra-split.npy'),atol=1e-7)
            np.savez(OUT/'importance.npz',shap=shap,gain=gain)
        if valid is None:
            np.save(OUT/f'{key}_{seed}.npy',prob)
        return valid,prob

    tasks = [(k,s,np.arange(len(y)),None) for k in GROUPS for s in SEEDS]
    folds = StratifiedKFold(5,shuffle=True,random_state=42)
    strata = [f'{d}/{v}' for d,v in zip(domains,y)]
    tasks += [('Full',42,i,j) for i,j in folds.split(x,strata)]
    oof = np.full(len(y),np.nan)
    with ThreadPoolExecutor(4) as pool:
        for n,(idx,p) in enumerate(pool.map(fit,tasks),1):
            if idx is not None:
                oof[idx] = p
            if n%5==0:
                print(n,len(tasks),flush=True)
    assert np.isfinite(oof).all()
    np.save(OUT/'oof.npy',oof)


if __name__ == '__main__':
    run()
