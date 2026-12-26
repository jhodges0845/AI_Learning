import numpy as np
import pytest

from neural_networks.backprop import (
    BackpropModel, binary_loss, loss_and_gradients, numerical_gradients,
)


def tiny():
    X = np.array([[0.2, -0.1], [1.1, 0.4], [-0.6, 0.8]])
    y = np.array([0, 1, 1])
    params = BackpropModel(hidden_units=3).initialize(2)
    return X, y, params


def test_all_gradients_match_central_differences():
    X, y, params = tiny()
    _, analytic = loss_and_gradients(X, y, params)
    numerical = numerical_gradients(X, y, params)
    for key in params:
        assert analytic[key].shape == params[key].shape
        np.testing.assert_allclose(analytic[key], numerical[key], atol=1e-7)


def test_single_step_matches_analytic_update_and_reduction():
    X, y, params = tiny()
    loss, grads = loss_and_gradients(X, y, params)
    lr = 0.05
    model = BackpropModel(hidden_units=3, learning_rate=lr, epochs=1)
    with pytest.raises(RuntimeError):
        model.predict(X)
    model.train(X, y)
    for k in params:
        np.testing.assert_allclose(model.params_[k], params[k]-lr*grads[k])
    assert len(model.loss_history_) == 2
    assert model.loss_history_[0] == pytest.approx(loss)
    assert model.loss_history_[-1] < loss
    doubled_loss, doubled_grads = loss_and_gradients(np.vstack([X, X]), np.r_[y, y], params)
    assert doubled_loss == pytest.approx(loss)
    for k in params:
        np.testing.assert_allclose(doubled_grads[k], grads[k])


def test_stable_loss_and_seeded_training():
    assert np.isfinite(binary_loss(np.array([-1000., 1000.]), np.array([1., 0.])))
    assert binary_loss(np.array([-1000., 1000.]), np.array([0., 1.])) == 0
    X, y, _ = tiny()
    a = BackpropModel(epochs=40)
    b = BackpropModel(epochs=40)
    a.train(X, y)
    b.train(X, y)
    np.testing.assert_allclose(a.loss_history_, b.loss_history_)
    np.testing.assert_allclose(a.predict_proba(X).sum(axis=1), 1.)
    np.testing.assert_allclose(a.predict_proba(X), b.predict_proba(X))
