import numpy as np
import pytest

from neural_networks.cnn import (
    conv2d, global_average_pool, initialize_cnn, cnn_loss_and_gradients, train_cnn,
)


def test_correlation_not_flipped_and_stride_padding_channels():
    X = np.arange(1., 10.).reshape(1, 3, 3, 1)
    K = np.array([[1., 0.], [0., -1.]]).reshape(2, 2, 1, 1)
    np.testing.assert_allclose(conv2d(X, K, [0.]), -4*np.ones((1, 2, 2, 1)))
    padded = conv2d(X, K, [1.], stride=2, padding=1)
    assert padded.shape == (1, 2, 2, 1)
    assert padded[0, 0, 0, 0] == 0
    X2 = np.concatenate([X, X*2], axis=-1)
    K2 = np.ones((1, 1, 2, 2))
    output = conv2d(X2, K2, [0., 1.])
    np.testing.assert_allclose(output[..., 0], X[..., 0]*3)
    np.testing.assert_allclose(global_average_pool(output), [[15., 16.]])
    with pytest.raises(ValueError):
        conv2d(X2, K, [0.])
    with pytest.raises(ValueError):
        conv2d(X, np.zeros((4, 4, 1, 1)), [0.])


def test_all_trainable_gradients_match_central_differences():
    X = np.random.default_rng(7).normal(size=(2, 4, 4, 2))
    y = [0, 1]
    params = initialize_cnn(channels=2, filters=2)
    _, analytic = cnn_loss_and_gradients(X, y, params)
    epsilon = 1e-5
    for key, values in params.items():
        assert analytic[key].shape == values.shape
        for index in np.ndindex(values.shape):
            plus = {k: v.copy() for k, v in params.items()}
            minus = {k: v.copy() for k, v in params.items()}
            plus[key][index] += epsilon
            minus[key][index] -= epsilon
            high = cnn_loss_and_gradients(X, y, plus)[0]
            low = cnn_loss_and_gradients(X, y, minus)[0]
            assert analytic[key][index] == pytest.approx((high-low)/(2*epsilon), abs=1e-7)


def test_training_reduces_loss_and_replays():
    X = np.zeros((8, 5, 5, 1))
    X[:4, 2, :, 0] = 1
    X[4:, :, 2, 0] = 1
    y = np.repeat([0, 1], 4)
    initial = initialize_cnn()
    a, loss_a = train_cnn(X, y, initial, epochs=20)
    b, loss_b = train_cnn(X, y, initial, epochs=20)
    assert loss_a[-1] < loss_a[0]
    np.testing.assert_allclose(loss_a, loss_b)
    for k in a:
        np.testing.assert_allclose(a[k], b[k])
