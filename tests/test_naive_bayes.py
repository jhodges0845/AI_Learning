import numpy as np
import pytest
from sklearn.naive_bayes import GaussianNB

from supervised.classification.naive_bayes import GaussianNaiveBayesModel


def test_predictions_match_gaussian_log_likelihood():
    X = np.array([[-2., 0.], [-1., 2.], [2., 1.], [3., 3.], [4., 2.]])
    y = np.array([0, 0, 1, 1, 1])
    queries = np.array([[-1., 1.], [3., 2.]])
    model = GaussianNaiveBayesModel()
    with pytest.raises(RuntimeError):
        model.predict_proba(queries)
    model.train(X, y)
    means = model.model.theta_
    var = model.model.var_
    scores = np.log(model.model.class_prior_) - 0.5 * (
        np.log(2 * np.pi * var) + (queries[:, None, :] - means) ** 2 / var
    ).sum(axis=2)
    exp = np.exp(scores - scores.max(axis=1, keepdims=True))
    expected = exp / exp.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(model.predict_proba(queries), expected)
    np.testing.assert_array_equal(model.predict(queries), [0, 1])
    np.testing.assert_allclose(model.predict_proba(queries),
                               GaussianNB().fit(X, y).predict_proba(queries))


def test_variance_smoothing_for_constant_feature():
    X = [[1., 0.], [1., 2.], [1., 5.], [1., 7.]]
    model = GaussianNaiveBayesModel(var_smoothing=0.01)
    model.train(X, [0, 0, 1, 1])
    assert (model.model.var_ > 0).all()
    probabilities = model.predict_proba([[1., 1.], [1., 6.]])
    assert np.isfinite(probabilities).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.)
