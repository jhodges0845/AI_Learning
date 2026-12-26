import numpy as np
import pytest

from language_models.transformer import (
    sinusoidal_positions, layer_norm, split_heads, merge_heads, initialize_block,
    transformer_block, multihead_attention,
)


def test_head_split_merge_and_norm():
    x = np.arange(24.).reshape(2, 3, 4)
    h = split_heads(x, 2)
    assert h.shape == (2, 2, 3, 2)
    np.testing.assert_array_equal(merge_heads(h), x)
    norm = layer_norm(x, np.ones(4), np.zeros(4))
    np.testing.assert_allclose(norm.mean(axis=-1), 0., atol=1e-12)
    np.testing.assert_allclose(norm.var(axis=-1), 1., atol=1e-5)
    with pytest.raises(ValueError):
        split_heads(x, 3)
    pos = sinusoidal_positions(5, 3)
    np.testing.assert_allclose(pos[2:], sinusoidal_positions(3, 3, offset=2))


def test_block_causal_prefix_future_and_padding_invariance():
    x = np.random.default_rng(7).normal(size=(2, 5, 4))
    params = initialize_block(4, 8)
    out, weights = transformer_block(x, params)
    assert out.shape == x.shape
    assert weights.shape == (2, 2, 5, 5)
    np.testing.assert_array_equal(np.triu(weights, 1), 0.)
    np.testing.assert_allclose(weights.sum(axis=-1), 1.)
    prefix, _ = transformer_block(x[:, :3], params)
    np.testing.assert_allclose(prefix, out[:, :3])
    changed = x.copy()
    changed[:, 3:] += 50*np.arange(4)
    out_changed, _ = transformer_block(changed, params)
    np.testing.assert_allclose(out_changed[:, :3], prefix)
    valid = np.array([[True, False, True, True, True], [False]*5])
    padded, weights = transformer_block(x, params, valid_keys=valid)
    np.testing.assert_array_equal(weights[0, :, :, 1], 0.)
    np.testing.assert_array_equal(weights[1], 0.)
    assert np.isfinite(padded).all()
    changed = x.copy()
    changed[0, 1] += 100*np.arange(4)
    padded_changed, _ = transformer_block(changed, params, valid_keys=valid)
    np.testing.assert_allclose(padded_changed[0, [0, 2, 3, 4]], padded[0, [0, 2, 3, 4]])


def test_multihead_identity_projection_matches_independent_heads():
    x = np.array([[[1., 0., 0., 2.], [0., 1., 2., 0.]]])
    params = {k: np.eye(4) for k in ("Wq", "Wk", "Wv", "Wo")}
    out, w = multihead_attention(x, params, 2)
    from language_models.attention import scaled_dot_product_attention
    first, a = scaled_dot_product_attention(x[..., :2], x[..., :2], x[..., :2])
    second, b = scaled_dot_product_attention(x[..., 2:], x[..., 2:], x[..., 2:])
    np.testing.assert_allclose(out, np.concatenate([first, second], axis=-1))
    np.testing.assert_allclose(w[:, 0], a)
    np.testing.assert_allclose(w[:, 1], b)
