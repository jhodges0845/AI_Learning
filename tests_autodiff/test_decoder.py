import numpy as np
import autograd.numpy as anp

from language_models.decoder import (
    initialize_decoder, decoder_logits, decoder_log_probs, decoder_loss,
    decoder_loss_and_gradients, train_decoder,
)
from language_models.lm_data import shifted_batch


def tiny():
    X, y, valid = shifted_batch([[1, 3, 4, 2], [1, 4, 2]], pad_id=2)
    return X, y, valid, initialize_decoder(5, width=4, ff_width=5)


def test_causal_prefix_padding_and_target_leakage():
    X, y, valid, p = tiny()
    plain = decoder_logits(p, X, valid, heads=2)
    traced = decoder_logits(p, X, valid, heads=2, xp=anp)
    np.testing.assert_allclose(plain, traced, atol=1e-12)
    np.testing.assert_allclose(plain[:, :2], decoder_logits(p, X[:, :2], valid[:, :2], heads=2))
    changed = X.copy()
    changed[:, 2] = 0
    np.testing.assert_allclose(decoder_logits(p, changed, valid, heads=2)[:, :2], plain[:, :2])
    y2 = y.copy()
    y2[~valid] = 0
    assert decoder_loss(p, X, y, valid, 2) == decoder_loss(p, X, y2, valid, 2)
    np.testing.assert_allclose(np.exp(decoder_log_probs(p, X, valid, heads=2)).sum(axis=-1), 1.)


def test_embedding_block_readout_gradients_match_numerical():
    X, y, valid, p = tiny()
    loss, gradients = decoder_loss_and_gradients(p, X, y, valid, heads=2)
    assert np.isfinite(loss)
    eps = 1e-5
    for k, v in p.items():
        assert gradients[k].shape == v.shape
        assert np.isfinite(gradients[k]).all()
        # Check the largest gradient in each array to exercise nonzero paths.
        index = np.unravel_index(np.argmax(np.abs(gradients[k])), v.shape)
        plus = {name: a.copy() for name, a in p.items()}
        minus = {name: a.copy() for name, a in p.items()}
        plus[k][index] += eps
        minus[k][index] -= eps
        numerical = (decoder_loss(plus, X, y, valid, 2)-decoder_loss(minus, X, y, valid, 2))/(2*eps)
        np.testing.assert_allclose(gradients[k][index], numerical, atol=1e-6)
    for key in ["E", "block_Wq", "block_W1", "Wread"]:
        assert np.linalg.norm(gradients[key]) > 0


def test_actual_training_reduces_loss_and_replays():
    X, y, valid, initial = tiny()
    a, first = train_decoder(X, y, valid, initial, heads=2, steps=30, batch_size=2)
    b, second = train_decoder(X, y, valid, initial, heads=2, steps=30, batch_size=2)
    assert first[-1, 1] < first[0, 1]
    np.testing.assert_allclose(first, second)
    for key in a:
        np.testing.assert_allclose(a[key], b[key])
