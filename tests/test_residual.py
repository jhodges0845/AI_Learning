import numpy as np
import pytest

from neural_networks.residual import (
    residual_block, initialize_stack, stack_loss_and_gradients, train_stack,
)


def test_zero_branch_identity_and_shape_guard():
    X = np.array([[1., -2.], [3., 4.]])
    np.testing.assert_array_equal(residual_block(X, np.zeros((2, 2)), np.zeros(2)), X)
    np.testing.assert_array_equal(residual_block(X, np.zeros((2, 2)), np.zeros(2), False),
                                  np.zeros_like(X))
    with pytest.raises(ValueError):
        residual_block(X, np.zeros((2, 3)), np.zeros(3))


@pytest.mark.parametrize("residual", [False, True])
def test_all_gradients_match_central_differences(residual):
    X = np.array([[0.2, -0.1], [1.1, 0.4], [-0.6, 0.8]])
    y = [0, 1, 1]
    params = initialize_stack(2, width=3, depth=2)
    _, analytic = stack_loss_and_gradients(X, y, params, 2, residual)
    eps = 1e-5
    for key, value in params.items():
        assert analytic[key].shape == value.shape
        for index in np.ndindex(value.shape):
            plus = {k: v.copy() for k, v in params.items()}
            minus = {k: v.copy() for k, v in params.items()}
            plus[key][index] += eps
            minus[key][index] -= eps
            high = stack_loss_and_gradients(X, y, plus, 2, residual)[0]
            low = stack_loss_and_gradients(X, y, minus, 2, residual)[0]
            assert analytic[key][index] == pytest.approx((high-low)/(2*eps), abs=1e-7)


def test_training_reduces_loss_and_replays():
    X = np.array([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]])
    y = [0, 1, 1, 0]
    initial = initialize_stack(2, width=6, depth=3)
    a, first = train_stack(X, y, initial, 3, True, epochs=40)
    b, second = train_stack(X, y, initial, 3, True, epochs=40)
    assert first[-1] < first[0]
    np.testing.assert_allclose(first, second)
    for k in a:
        np.testing.assert_allclose(a[k], b[k])
