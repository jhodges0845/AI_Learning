import numpy as np
from importlib.metadata import version

from neural_networks.autodiff_mlp import autodiff_loss_and_gradients, train_comparison
from neural_networks.backprop import BackpropModel, loss_and_gradients


def worked_batch():
    X = np.array([[0.2, -0.1], [1.1, 0.4], [-0.6, 0.8]], dtype=np.float64)
    y = np.array([0, 1, 1], dtype=np.float64)
    return X, y, BackpropModel(hidden_units=3).initialize(2)


def test_framework_version_and_all_gradients():
    assert version("autograd") == "1.9.1"
    X, y, params = worked_batch()
    manual, manual_grads = loss_and_gradients(X, y, params)
    actual, actual_grads = autodiff_loss_and_gradients(X, y, params)
    np.testing.assert_allclose(actual, manual, rtol=1e-12, atol=1e-12)
    for key in params:
        assert actual_grads[key].dtype == np.float64
        assert actual_grads[key].shape == params[key].shape
        np.testing.assert_allclose(actual_grads[key], manual_grads[key], rtol=1e-10, atol=1e-12)


def test_one_and_many_updates_identical():
    X, y, initial = worked_batch()
    before = {k: v.copy() for k, v in initial.items()}
    for steps in [1, 50]:
        manual, trace_m = train_comparison(X, y, initial, "manual", steps=steps)
        automatic, trace_a = train_comparison(X, y, initial, "autodiff", steps=steps)
        np.testing.assert_allclose(trace_a, trace_m, rtol=1e-10, atol=1e-12)
        for key in initial:
            np.testing.assert_allclose(automatic[key], manual[key], rtol=1e-10, atol=1e-12)
            np.testing.assert_array_equal(initial[key], before[key])


def test_large_logits_and_mean_reduction():
    X, y, params = worked_batch()
    params["b2"][:] = 1000
    loss, grads = autodiff_loss_and_gradients(X, y, params)
    manual, manual_grads = loss_and_gradients(X, y, params)
    assert np.isfinite(loss)
    np.testing.assert_allclose(loss, manual)
    doubled, doubled_grads = autodiff_loss_and_gradients(np.vstack([X, X]), np.r_[y, y], params)
    np.testing.assert_allclose(doubled, loss)
    for key in params:
        np.testing.assert_allclose(grads[key], manual_grads[key], atol=1e-12)
        np.testing.assert_allclose(doubled_grads[key], grads[key], atol=1e-12)
