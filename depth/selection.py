"""Select regularization with training folds only. Export in the original 52-feature basis."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def select(x, y, domains):
    strata = [f"{d}/{label}" for d, label in zip(domains, y)]
    folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(x, strata))
    raw = np.eye(x.shape[1])
    # Adjacent-layer changes cancel the common surprisal level across layers.
    changes = np.diff(raw[3:], axis=0)
    candidates = []
    for name, basis in [('profile', raw), ('profile+changes', np.vstack([raw, changes]))]:
        features = x @ basis.T
        for c in (0.01, 0.1, 1., 10., 100.):
            model = make_pipeline(StandardScaler(), LogisticRegression(
                C=c, class_weight='balanced', max_iter=5000))
            auc = cross_val_score(model, features, y, cv=folds, scoring='roc_auc', error_score='raise')
            candidates.append((dict(basis=name, C=c, cv_auroc=float(auc.mean())), basis, model))
    choice, basis, model = max(candidates, key=lambda item: item[0]['cv_auroc'])
    scaler, lr = model.fit(x @ basis.T, y)
    # Fold both scaling and the linear change of basis into the original classifier.
    original = StandardScaler().fit(x)
    coef = (lr.coef_[0] / scaler.scale_ @ basis) * original.scale_
    intercept = float(model.decision_function(original.mean_[None, :] @ basis.T)[0])
    np.testing.assert_allclose(original.transform(x) @ coef + intercept,
                               model.decision_function(x @ basis.T), atol=1e-8)
    return (dict(mean=original.mean_.tolist(), scale=original.scale_.tolist(),
                 coef=coef.tolist(), intercept=intercept),
            dict(selected=choice, candidates=[item[0] for item in candidates], folds=5, seed=42))
