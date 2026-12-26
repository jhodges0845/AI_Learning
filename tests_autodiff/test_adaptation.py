import numpy as np

from language_models.decoder import initialize_decoder, decoder_logits
from language_models.lm_data import shifted_batch
from language_models.adaptation import (
    initialize_adapter, effective_parameters, merge_adapter,
    adapter_loss, adapter_loss_and_gradients, train_adapter,
)


def tiny():
    X, y, valid = shifted_batch([[1, 3, 2], [1, 4, 2]], pad_id=2)
    base = initialize_decoder(5, width=4, ff_width=6)
    adapter = initialize_adapter(base, rank=2)
    return X, y, valid, base, adapter


def test_zero_delta_prior_parity_and_merge_algebra():
    X, y, valid, base, adapter = tiny()
    np.testing.assert_array_equal(effective_parameters(base, adapter)["Wread"], base["Wread"])
    np.testing.assert_allclose(decoder_logits(base, X, valid, heads=2),
                               decoder_logits(merge_adapter(base, adapter), X, valid, heads=2))
    adapter["B"][:] = 0.1
    merged = merge_adapter(base, adapter, alpha=3.)
    np.testing.assert_allclose(merged["Wread"], base["Wread"]+1.5*adapter["A"]@adapter["B"])
    np.testing.assert_allclose(decoder_logits(merged, X, valid, heads=2),
                               decoder_logits(effective_parameters(base, adapter, alpha=3.), X, valid, heads=2))
    merged["E"][0, 0] += 1
    assert merged["E"][0, 0] != base["E"][0, 0]


def test_both_adapter_gradients_match_central_differences():
    X, y, valid, base, adapter = tiny()
    _, initial_grad = adapter_loss_and_gradients(adapter, base, X, y, valid, heads=2)
    np.testing.assert_array_equal(initial_grad["A"], 0.)
    assert np.linalg.norm(initial_grad["B"]) > 0
    adapter["B"][:] = np.random.default_rng(7).normal(0, 0.1, adapter["B"].shape)
    _, grads = adapter_loss_and_gradients(adapter, base, X, y, valid, heads=2)
    eps = 1e-5
    for k, value in adapter.items():
        assert grads[k].shape == value.shape
        for index in np.ndindex(value.shape):
            plus = {key: v.copy() for key, v in adapter.items()}
            minus = {key: v.copy() for key, v in adapter.items()}
            plus[k][index] += eps
            minus[k][index] -= eps
            high = adapter_loss(plus, base, X, y, valid, 2, 2.)
            low = adapter_loss(minus, base, X, y, valid, 2, 2.)
            np.testing.assert_allclose(grads[k][index], (high-low)/(2*eps), atol=1e-7)


def test_training_freezes_base_learns_both_factors_and_replays():
    X, y, valid, base, initial = tiny()
    original = {k: v.copy() for k, v in base.items()}
    a, first = train_adapter(base, initial, X, y, valid, heads=2, steps=40, batch_size=2)
    b, second = train_adapter(base, initial, X, y, valid, heads=2, steps=40, batch_size=2)
    assert first[-1, 1] < first[0, 1]
    assert np.linalg.norm(a["A"]-initial["A"]) > 0
    assert np.linalg.norm(a["B"]-initial["B"]) > 0
    np.testing.assert_allclose(first, second)
    for k in a:
        np.testing.assert_allclose(a[k], b[k])
    for k in base:
        np.testing.assert_array_equal(base[k], original[k])
