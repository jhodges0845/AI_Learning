import numpy as np
import pytest

from neural_networks.backprop import loss_and_gradients
from neural_networks.regularization import initialize_dense, initialize_mlp, regularized_loss_and_gradients


def test_l2_gradients_match_central_differences():
    X = np.array([[0.2, -0.1], [1.1, 0.4], [-0.6, 0.8]])
    y = np.array([0, 1, 1])
    params = initialize_mlp(2, 3)
    params["b1"] += 0.2
    params["b2"] += 0.3
    strength = 0.14
    loss, grads = regularized_loss_and_gradients(X, y, params, strength)
    plain, plain_grads = loss_and_gradients(X, y, params)
    expected = plain + 0.5*strength*sum(np.sum(params[k]**2) for k in ["W1", "W2"])
    assert loss == pytest.approx(expected)
    for k in ("b1", "b2"):
        np.testing.assert_allclose(grads[k], plain_grads[k])
    epsilon = 1e-5
    for k, values in params.items():
        for idx in np.ndindex(values.shape):
            plus = {name: v.copy() for name, v in params.items()}
            minus = {name: v.copy() for name, v in params.items()}
            plus[k][idx] += epsilon
            minus[k][idx] -= epsilon
            high = regularized_loss_and_gradients(X, y, plus, strength)[0]
            low = regularized_loss_and_gradients(X, y, minus, strength)[0]
            assert grads[k][idx] == pytest.approx((high-low)/(2*epsilon), abs=1e-7)


def test_initialization_scales_seeded_draws():
    raw = initialize_dense(4, 8, "unit", np.random.default_rng(42))
    xavier = initialize_dense(4, 8, "xavier", np.random.default_rng(42))
    he = initialize_dense(4, 8, "he", np.random.default_rng(42))
    np.testing.assert_allclose(xavier, raw*np.sqrt(2./12))
    np.testing.assert_allclose(he, raw*np.sqrt(2./4))
    np.testing.assert_allclose(initialize_mlp(4, 8)["W1"], xavier)
    assert not np.allclose(xavier[:, 0], xavier[:, 1])


def test_zero_init_blocks_hidden_gradients_and_rejects_negative_strength():
    X = [[1., 2.], [-1., 1.], [2., 0.]]
    y = [0, 1, 1]
    params = initialize_mlp(2, 4, "zeros")
    _, grad = regularized_loss_and_gradients(X, y, params, 0.1)
    for k in ("W1", "b1", "W2"):
        np.testing.assert_array_equal(grad[k], np.zeros_like(params[k]))
    assert grad["b2"][0] != 0
    with pytest.raises(ValueError):
        regularized_loss_and_gradients(X, y, params, -1)
