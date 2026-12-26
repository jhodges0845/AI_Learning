import numpy as np
import pytest
from sklearn.datasets import make_classification

from supervised.classification.random_forest import RandomForestModel


def data():
    return make_classification(n_samples=120, n_features=5, n_informative=3,
                               n_redundant=0, random_state=10)


def test_reproducible_forest_probabilities():
    X, y = data()
    a = RandomForestModel(n_estimators=30)
    b = RandomForestModel(n_estimators=30)
    with pytest.raises(RuntimeError):
        a.predict(X)
    a.train(X, y)
    b.train(X, y)
    np.testing.assert_allclose(a.predict_proba(X), b.predict_proba(X))
    np.testing.assert_allclose(a.predict_proba(X).sum(axis=1), 1.)
    assert len(a.model.estimators_) == 30


def test_oob_predictions_only_use_excluded_samples():
    X, y = data()
    forest = RandomForestModel(n_estimators=80, oob_score=True, max_features=1.0)
    forest.train(X, y)
    sums = np.zeros((len(y), 2))
    counts = np.zeros(len(y), dtype=int)
    for tree, samples in zip(forest.model.estimators_, forest.model.estimators_samples_):
        excluded = np.setdiff1d(np.arange(len(y)), samples)
        sums[excluded] += tree.predict_proba(X[excluded])
        counts[excluded] += 1
    assert (counts > 0).all()
    np.testing.assert_allclose(sums / counts[:, None], forest.model.oob_decision_function_)
