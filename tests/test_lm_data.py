import numpy as np

from language_models.lm_data import shifted_batch, count_baselines, token_metrics


def test_shift_padding_and_counts_do_not_cross_documents():
    X, y, mask = shifted_batch([[1, 3, 2], [1, 4, 5, 2]], pad_id=2)
    np.testing.assert_array_equal(X, [[1, 3, 2], [1, 4, 5]])
    np.testing.assert_array_equal(y, [[3, 2, 2], [4, 5, 2]])
    np.testing.assert_array_equal(mask, [[True, True, False], [True, True, True]])
    u, b = count_baselines(X, y, mask, 6, alpha=1.)
    assert b[2, 1] == 1/6  # no EOS-to-BOS or artificial pad transition
    assert u[2] == 3/11  # two real EOS targets; no padded target
    np.testing.assert_allclose(b.sum(axis=-1), 1.)
    logs = np.broadcast_to(np.log(u), (*X.shape, 6))
    metrics = token_metrics(logs, y, mask)
    assert metrics["NLL"] == -np.log(u[y[mask]]).mean()
