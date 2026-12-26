import autograd.numpy as anp
from autograd import grad
import numpy as np

from language_models.transformer import initialize_block, transformer_block


def test_trace_forward_parity_and_gradient():
    x = np.random.default_rng(7).normal(size=(1, 3, 4))
    params = initialize_block(4, 5)
    valid = np.array([[True, False, True]])
    plain, weights = transformer_block(x, params, valid_keys=valid)
    traced, trace_weights = transformer_block(x, params, valid_keys=valid, xp=anp)
    np.testing.assert_allclose(traced, plain, atol=1e-12)
    np.testing.assert_allclose(trace_weights, weights, atol=1e-12)

    def loss(p):
        out, _ = transformer_block(x, p, valid_keys=valid, xp=anp)
        return anp.mean(out**2)

    analytic = grad(loss)(params)
    eps = 1e-5
    for key, values in params.items():
        assert analytic[key].shape == values.shape
        assert np.isfinite(analytic[key]).all()
        for index in np.ndindex(values.shape):
            plus = {k: v.copy() for k, v in params.items()}
            minus = {k: v.copy() for k, v in params.items()}
            plus[key][index] += eps
            minus[key][index] -= eps
            numerical = (loss(plus)-loss(minus))/(2*eps)
            np.testing.assert_allclose(analytic[key][index], numerical, atol=1e-6)

def test_trace_fully_masked_rows_are_finite():
    x = np.random.default_rng(12).normal(size=(1, 2, 4))
    params = initialize_block(4, 5)
    valid = np.zeros((1, 2), dtype=bool)
    out, weights = transformer_block(x, params, valid_keys=valid, xp=anp)
    plain, _ = transformer_block(x, params, valid_keys=valid)
    np.testing.assert_array_equal(weights, 0.)
    np.testing.assert_allclose(out, plain)
    gradients = grad(lambda p: anp.mean(transformer_block(
        x, p, valid_keys=valid, xp=anp)[0]**2))(params)
    assert all(np.isfinite(v).all() for v in gradients.values())
