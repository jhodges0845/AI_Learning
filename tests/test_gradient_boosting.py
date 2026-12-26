import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.metrics import log_loss

from supervised.classification.gradient_boosting import GradientBoostingModel


def test_staged_probabilities_reproduce_frozen_prefix_and_final():
    X, y = make_classification(n_samples=120, n_features=5, n_informative=3,
                              n_redundant=0, random_state=10)
    model = GradientBoostingModel(n_estimators=20)
    with pytest.raises(RuntimeError):
        model.staged_predict_proba(X)
    model.train(X, y)
    stages = list(model.staged_predict_proba(X))
    assert len(stages) == 20
    np.testing.assert_allclose(stages[-1], model.predict_proba(X))
    np.testing.assert_allclose(stages[-1].sum(axis=1), 1.)
    prefix = GradientBoostingModel(n_estimators=5)
    prefix.train(X, y)
    np.testing.assert_allclose(stages[4], prefix.predict_proba(X))
    assert log_loss(y, stages[-1]) < log_loss(y, stages[0])


def test_negative_log_loss_gradient_matches_finite_difference():
    y = np.array([0., 1., 0., 1.])
    logits = np.array([-1.2, 0.3, 1.1, -0.4])
    def loss(f):
        return np.logaddexp(0., f) - y*f
    step = 1e-5
    numerical = (loss(logits+step) - loss(logits-step))/(2*step)
    p = 1/(1+np.exp(-logits))
    np.testing.assert_allclose(-numerical, y-p, atol=1e-9)
