import numpy as np
import pytest

from language_models.attention import (
    masked_softmax, scaled_dot_product_attention, causal_mask, key_padding_mask,
)


def test_hand_calculated_rectangular_attention():
    Q = [[1., 0.]]
    K = [[1., 0.], [0., 1.]]
    V = [[3., 1., 0.], [0., 2., 1.]]
    output, weights = scaled_dot_product_attention(Q, K, V)
    p = np.exp(1/np.sqrt(2))/(np.exp(1/np.sqrt(2))+1)
    np.testing.assert_allclose(weights, [[p, 1-p]])
    np.testing.assert_allclose(output, np.array([[p, 1-p]]) @ V)


def test_stable_mask_all_invalid_and_broadcasted_padding():
    logits = np.array([[1000., 1001.], [999., -1000.]])
    weights = masked_softmax(logits, [[True, True], [False, False]])
    np.testing.assert_allclose(weights[0].sum(), 1.)
    np.testing.assert_array_equal(weights[1], [0., 0.])
    Q = np.ones((2, 3, 2))
    K = np.ones((2, 2, 2))
    V = np.array([[[2.], [90.]], [[4.], [5.]]])
    out, w = scaled_dot_product_attention(Q, K, V, key_padding_mask([[True, False], [False, False]]))
    np.testing.assert_array_equal(out[0], [[2.], [2.], [2.]])
    np.testing.assert_array_equal(w[1], np.zeros((3, 2)))
    np.testing.assert_array_equal(out[1], np.zeros((3, 1)))


def test_causal_future_mask_and_prefix_invariance():
    rng = np.random.default_rng(42)
    Q, K, V = [rng.normal(size=(4, 3)) for _ in range(3)]
    whole, weights = scaled_dot_product_attention(Q, K, V, causal_mask(4))
    np.testing.assert_array_equal(np.triu(weights, 1), np.zeros((4, 4)))
    np.testing.assert_allclose(weights.sum(axis=-1), 1.)
    prefix, _ = scaled_dot_product_attention(Q[:2], K[:2], V[:2], causal_mask(2))
    np.testing.assert_allclose(whole[:2], prefix)
    K[2:] += 100
    V[2:] -= 100
    changed, _ = scaled_dot_product_attention(Q, K, V, causal_mask(4))
    np.testing.assert_allclose(changed[:2], prefix)
    with pytest.raises(ValueError):
        scaled_dot_product_attention(Q, K[:, :2], V)


def test_noncausal_permutation_equivariance_without_positions():
    X = np.array([[1., 0.], [0., 2.], [1., 1.]])
    order = [2, 0, 1]
    original, _ = scaled_dot_product_attention(X, X, X)
    permuted, _ = scaled_dot_product_attention(X[order], X[order], X[order])
    np.testing.assert_allclose(permuted, original[order])
