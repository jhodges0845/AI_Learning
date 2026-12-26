import numpy as np
import pytest

from neural_networks.rnn import (
    initialize_rnn, recurrent_states, sequence_logits, rnn_loss_and_gradients, train_rnn,
)


def test_recurrence_and_sequence_order():
    p = {"Wx": np.array([[1.]]), "Wh": np.array([[0.5]]), "b": np.zeros(1),
         "Wo": np.array([[1.]]), "bo": np.zeros(1)}
    X = np.array([[[1.], [0.]]])
    states = recurrent_states(X, p)
    np.testing.assert_array_equal(states[0], [[0.]])
    np.testing.assert_allclose(states[1], [[np.tanh(1.)]])
    np.testing.assert_allclose(states[2], [[np.tanh(0.5*np.tanh(1.))]])
    assert not np.allclose(sequence_logits(X, p), sequence_logits(X[:, ::-1], p))
    with pytest.raises(ValueError):
        recurrent_states(np.zeros((1, 0, 1)), p)


def test_all_shared_parameter_gradients_match_central_differences():
    X = np.random.default_rng(7).normal(size=(2, 3, 2))
    y = [0, 1]
    p = initialize_rnn(2, hidden_units=3)
    _, analytic = rnn_loss_and_gradients(X, y, p)
    eps = 1e-5
    for key, values in p.items():
        assert analytic[key].shape == values.shape
        for index in np.ndindex(values.shape):
            plus = {k: v.copy() for k, v in p.items()}
            minus = {k: v.copy() for k, v in p.items()}
            plus[key][index] += eps
            minus[key][index] -= eps
            high = rnn_loss_and_gradients(X, y, plus)[0]
            low = rnn_loss_and_gradients(X, y, minus)[0]
            assert analytic[key][index] == pytest.approx((high-low)/(2*eps), abs=1e-7)


def test_training_reduces_loss_and_replays():
    X = np.array([[[-1.], [0.]], [[1.], [0.]], [[-1.], [0.1]], [[1.], [-0.1]]])
    y = [0, 1, 0, 1]
    initial = initialize_rnn(1, hidden_units=4)
    a, first = train_rnn(X, y, initial, epochs=20)
    b, second = train_rnn(X, y, initial, epochs=20)
    assert first[-1] < first[0]
    np.testing.assert_allclose(first, second)
    for k in a:
        np.testing.assert_allclose(a[k], b[k])
