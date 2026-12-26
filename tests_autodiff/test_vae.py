import numpy as np
from neural_networks.vae import (
    initialize_vae, encode, decode, reparameterize, kl_standard_normal, gaussian_nll,
    negative_elbo, vae_gradients, train_vae, evaluate_vae, prior_samples, mixture_data)


def test_closed_form_kl_and_likelihood():
    mu = np.array([[0., 0.], [1., -2.]])
    lv = np.array([[0., 0.], [np.log(4.), np.log(.25)]])
    assert np.allclose(kl_standard_normal(mu, lv), [0., .5*(4.+.25+5.-2.)])
    assert np.allclose(reparameterize(mu, lv, np.ones_like(mu)), mu+[[1,1],[2,.5]])
    x = np.array([[1., 2.]])
    assert np.allclose(gaussian_nll(x, x, .3), np.log(2*np.pi*.3**2))


def test_all_parameter_gradients_finite_difference():
    p = initialize_vae(hidden=3, latent=2)
    X, _ = mixture_data(3, 1)
    noise = np.array([[.4,-.3], [.2,.7], [-.2,.9]])
    grads = vae_gradients(p, X, noise)
    assert p.keys() == grads.keys()
    for k, v in p.items():
        for idx in np.ndindex(v.shape):
            plus, minus = ({name: arr.copy() for name, arr in p.items()} for _ in range(2))
            plus[k][idx] += 1e-5
            minus[k][idx] -= 1e-5
            expected = (negative_elbo(plus, X, noise)-negative_elbo(minus, X, noise))/2e-5
            assert np.isclose(grads[k][idx], expected, rtol=2e-4, atol=1e-5)


def test_training_replay_and_sampling():
    X, _ = mixture_data(32, 11)
    p = initialize_vae()
    a, curve = train_vae(X, p, steps=40)
    b, other = train_vae(X, p, steps=40)
    assert np.array_equal(curve, other) and curve[-1,1] < curve[0,1]
    assert all(np.array_equal(a[k], b[k]) for k in a)
    assert not np.array_equal(a["W_mu"], p["W_mu"])
    assert not np.array_equal(a["W_lv"], p["W_lv"])
    assert np.isfinite(list(evaluate_vae(X, a).values())).all()
    mu, lv = encode(X, a)
    assert mu.shape == lv.shape == (len(X), 1)
    assert decode(mu, a).shape == X.shape
    mean, observation = prior_samples(a, 9)
    assert mean.shape == observation.shape == (9, 2)
    assert not np.array_equal(mean, observation)
    assert np.array_equal(prior_samples(a, 9)[1], observation)
