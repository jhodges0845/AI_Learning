import numpy as np
import pytest

from neural_networks.gnn import (
    normalize_adjacency, messages, initialize_gnn, node_embeddings, graph_logits,
    gnn_loss_and_gradients, train_gnn,
)


def test_self_loops_isolated_node_and_relabel_equivariance():
    A = np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., 0.]])
    X = np.array([[1.], [3.], [7.]])
    np.testing.assert_allclose(normalize_adjacency(A).sum(axis=1), 1.)
    np.testing.assert_allclose(messages(X, A), [[2.], [2.], [7.]])
    params = initialize_gnn(1)
    order = [2, 0, 1]
    A2, X2 = A[np.ix_(order, order)], X[order]
    np.testing.assert_allclose(node_embeddings(X2, A2, params),
                               node_embeddings(X, A, params)[order])
    np.testing.assert_allclose(graph_logits(X2, A2, params), graph_logits(X, A, params))
    with pytest.raises(ValueError):
        normalize_adjacency([[-1.]])


def test_all_gradients_match_central_differences_away_from_relu_kink():
    X = np.random.default_rng(7).normal(size=(2, 3, 2))
    A = np.broadcast_to(np.ones((3, 3))-np.eye(3), (2, 3, 3))
    y = [0, 1]
    p = initialize_gnn(2, hidden=3)
    assert np.min(np.abs(messages(X, A) @ p["W"]+p["b"])) > 1e-4
    _, grads = gnn_loss_and_gradients(X, A, y, p)
    eps = 1e-5
    for key, values in p.items():
        assert grads[key].shape == values.shape
        for idx in np.ndindex(values.shape):
            plus = {k: v.copy() for k, v in p.items()}
            minus = {k: v.copy() for k, v in p.items()}
            plus[key][idx] += eps
            minus[key][idx] -= eps
            high = gnn_loss_and_gradients(X, A, y, plus)[0]
            low = gnn_loss_and_gradients(X, A, y, minus)[0]
            assert grads[key][idx] == pytest.approx((high-low)/(2*eps), abs=1e-7)


def test_training_reduces_loss_and_replays():
    X = np.array([[[1.], [1.], [-1.], [-1.]], [[1.], [-1.], [1.], [-1.]]])
    A = np.zeros((4, 4))
    for i in range(4):
        A[i, (i+1)%4] = A[(i+1)%4, i] = 1.
    A = np.broadcast_to(A, (2, 4, 4))
    p = initialize_gnn(1)
    a, first = train_gnn(X, A, [0, 1], p, epochs=40)
    b, second = train_gnn(X, A, [0, 1], p, epochs=40)
    assert first[-1] < first[0]
    np.testing.assert_allclose(first, second)
    for k in a:
        np.testing.assert_allclose(a[k], b[k])
