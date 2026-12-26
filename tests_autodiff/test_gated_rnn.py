import numpy as np
import pytest

from neural_networks.gated_rnn import (
    initialize_gated, lstm_step, gru_step, gated_forward, gated_loss_and_gradients, train_gated,
)


def test_exact_zero_weight_gates_and_state_shapes():
    X = np.zeros((2, 1))
    h = np.array([[2.], [-1.]])
    c = np.array([[0.4], [-0.2]])
    lstm = {k: np.zeros_like(v) for k, v in initialize_gated(1, 1, "lstm").items()}
    new_h, new_c, gates = lstm_step(X, h, c, lstm)
    np.testing.assert_allclose(new_c, 0.5*c)
    np.testing.assert_allclose(new_h, 0.5*np.tanh(0.5*c))
    for gate in gates:
        np.testing.assert_allclose(gate, np.full(h.shape, 0.5))
    gru = {k: np.zeros_like(v) for k, v in initialize_gated(1, 1, "gru").items()}
    new_h, gates = gru_step(X, h, gru)
    np.testing.assert_allclose(new_h, 0.5*h)
    for gate in gates:
        np.testing.assert_allclose(gate, np.full(h.shape, 0.5))


@pytest.mark.parametrize("kind", ["lstm", "gru"])
def test_all_gate_gradients_match_central_differences(kind):
    X = np.random.default_rng(7).normal(size=(2, 3, 1))
    y = [0, 1]
    params = initialize_gated(1, 2, kind)
    _, gradients = gated_loss_and_gradients(X, y, params, kind)
    eps = 1e-5
    for key, values in params.items():
        assert gradients[key].shape == values.shape
        for index in np.ndindex(values.shape):
            plus = {k: v.copy() for k, v in params.items()}
            minus = {k: v.copy() for k, v in params.items()}
            plus[key][index] += eps
            minus[key][index] -= eps
            high = gated_loss_and_gradients(X, y, plus, kind)[0]
            low = gated_loss_and_gradients(X, y, minus, kind)[0]
            assert gradients[key][index] == pytest.approx((high-low)/(2*eps), abs=1e-7)
    logits, gates = gated_forward(X, params, kind)
    assert logits.shape == (2, 1)
    assert len(gates) == 3


@pytest.mark.parametrize("kind", ["lstm", "gru"])
def test_actual_training_replays(kind):
    X = np.array([[[-1.], [0.]], [[1.], [0.]], [[-1.], [0.1]], [[1.], [-0.1]]])
    y = [0, 1, 0, 1]
    initial = initialize_gated(1, 4, kind)
    a, first = train_gated(X, y, initial, kind, epochs=20)
    b, second = train_gated(X, y, initial, kind, epochs=20)
    assert first[-1] < first[0]
    np.testing.assert_allclose(first, second)
    for k in a:
        np.testing.assert_allclose(a[k], b[k])
