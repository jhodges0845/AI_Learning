import numpy as np
import pytest

from neural_networks.autoencoder import (
    initialize_autoencoder, encode, decode, reconstruct,
    reconstruction_loss_and_gradients, train_autoencoder,
)


def test_shapes_and_denoising_target_orientation():
    X = np.array([[1., 2., 3.], [-1., 0., 2.]])
    clean = X-0.2
    p = initialize_autoencoder(3, hidden=4, latent=2)
    assert encode(X, p).shape == (2, 2)
    assert decode(encode(X, p), p).shape == X.shape
    rec = reconstruct(X, p)
    loss, grads = reconstruction_loss_and_gradients(X, clean, p)
    assert loss == pytest.approx(np.mean((rec-clean)**2))
    np.testing.assert_allclose(grads["b3"], 2*(rec-clean).sum(axis=0)/clean.size)
    with pytest.raises(ValueError):
        reconstruction_loss_and_gradients(X, clean[:, :2], p)


def test_all_gradients_match_central_differences():
    X = np.random.default_rng(7).normal(size=(3, 2))
    target = X+0.1
    p = initialize_autoencoder(2, hidden=3, latent=1)
    _, grads = reconstruction_loss_and_gradients(X, target, p)
    eps = 1e-5
    for key, values in p.items():
        assert grads[key].shape == values.shape
        for index in np.ndindex(values.shape):
            plus = {k: v.copy() for k, v in p.items()}
            minus = {k: v.copy() for k, v in p.items()}
            plus[key][index] += eps
            minus[key][index] -= eps
            high = reconstruction_loss_and_gradients(X, target, plus)[0]
            low = reconstruction_loss_and_gradients(X, target, minus)[0]
            assert grads[key][index] == pytest.approx((high-low)/(2*eps), abs=1e-7)


def test_real_training_reduces_clean_target_error_and_replays():
    clean = np.array([[0., 0.], [1., 1.], [-1., -1.], [0.5, 0.5]])
    noisy = clean + [0.1, -0.1]
    initial = initialize_autoencoder(2, hidden=4, latent=1)
    a, first = train_autoencoder(noisy, clean, initial, epochs=30)
    b, second = train_autoencoder(noisy, clean, initial, epochs=30)
    assert first[-1] < first[0]
    np.testing.assert_allclose(first, second)
    for k in a:
        np.testing.assert_allclose(a[k], b[k])
