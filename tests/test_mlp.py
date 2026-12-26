import numpy as np
import pytest

from neural_networks.mlp import activate, dense_forward, mlp_forward


def test_linear_layers_collapse_to_one_affine_map():
    X = np.array([[1., 2.], [3., 4.]])
    W1 = np.array([[1., 2., 3.], [0., -1., 2.]])
    b1 = np.array([0., 1., 2.])
    W2 = np.array([[1.], [-1.], [2.]])
    b2 = np.array([0.5])
    actual = mlp_forward(X, [(W1, b1, "identity"), (W2, b2, "identity")])
    expected = X @ (W1 @ W2) + (b1 @ W2 + b2)
    np.testing.assert_allclose(actual, expected)


def test_fixed_relu_xor():
    X = [[0., 0.], [0., 1.], [1., 0.], [1., 1.]]
    layers = [(np.array([[1., -1.], [-1., 1.]]), [0., 0.], "relu"),
              (np.array([[1.], [1.]]), [0.], "identity")]
    np.testing.assert_allclose(mlp_forward(X, layers).ravel(), [0., 1., 1., 0.])


def test_activations_and_shapes():
    z = np.array([-1000., 0., 1000.])
    np.testing.assert_allclose(activate(z, "sigmoid"), [0., 0.5, 1.])
    np.testing.assert_allclose(activate(z, "tanh"), [-1., 0., 1.])
    np.testing.assert_allclose(activate(z, "relu"), [0., 0., 1000.])
    assert dense_forward(np.ones((3, 2)), np.ones((2, 4)), np.zeros(4)).shape == (3, 4)
    with pytest.raises(ValueError):
        dense_forward(np.ones((3, 2)), np.ones((4, 2)), np.zeros(2))
    with pytest.raises(ValueError):
        dense_forward(np.ones((3, 2)), np.ones((2, 4)), np.zeros(2))
    with pytest.raises(ValueError):
        activate(z, "unknown")
