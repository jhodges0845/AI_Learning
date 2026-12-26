import numpy as np
import pytest

from language_models.generation import sampling_distribution, generate_tokens


def test_greedy_ties_forbidden_top_k_and_temperature():
    logits = [2., 3., 3., 1.]
    np.testing.assert_array_equal(sampling_distribution(logits, temperature=0), [0., 1., 0., 0.])
    np.testing.assert_array_equal(sampling_distribution(logits, temperature=0, forbidden=[1]),
                                  [0., 0., 1., 0.])
    p = sampling_distribution(logits, top_k=2)
    np.testing.assert_allclose(p, [0., 0.5, 0.5, 0.])
    assert sampling_distribution(logits, temperature=0.5)[0] < sampling_distribution(logits, temperature=2.)[0]


def test_nucleus_includes_threshold_crossing_and_filters_in_declared_order():
    logits = np.log([0.5, 0.3, 0.15, 0.05])
    p = sampling_distribution(logits, top_p=0.7)
    np.testing.assert_allclose(p, [0.5/0.8, 0.3/0.8, 0., 0.])
    # Top-k is applied first; top-p uses the resulting normalized probabilities.
    p = sampling_distribution(logits, top_k=2, top_p=0.6)
    np.testing.assert_array_equal(p, [1., 0., 0., 0.])
    tied = sampling_distribution([0., 0., 0.], top_p=0.4)
    np.testing.assert_array_equal(tied, [0.5, 0.5, 0.])


def test_sampling_replay_prefix_callback_eos_and_cap():
    calls = []
    def callback(prefix):
        calls.append(prefix)
        return [0., 0., 5.] if len(prefix) == 3 else [0., 5., 0.]
    generated = generate_tokens(callback, [0], 2, 10, np.random.default_rng(42), temperature=0)
    assert generated == [0, 1, 1, 2]
    assert calls == [(0,), (0, 1), (0, 1, 1)]
    assert generate_tokens(callback, [0, 2], 2, 5, np.random.default_rng(42)) == [0, 2]
    def flat(prefix):
        return [0., 0., 0.]
    a = generate_tokens(flat, [0], 2, 4, np.random.default_rng(42), forbidden=[2])
    b = generate_tokens(flat, [0], 2, 4, np.random.default_rng(42), forbidden=[2])
    assert a == b and len(a) == 5 and 2 not in a
    assert generate_tokens(flat, [0], 2, 0, np.random.default_rng(42)) == [0]


@pytest.mark.parametrize("kwargs", [{"temperature": -1}, {"temperature": np.nan},
                                     {"top_k": 0}, {"top_p": 0}, {"top_p": 1.1},
                                     {"forbidden": [0, 1]}, {"forbidden": [4]}])
def test_invalid_sampling_settings(kwargs):
    with pytest.raises(ValueError):
        sampling_distribution([1., 2.], **kwargs)
