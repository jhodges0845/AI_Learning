"""Small CPU variational autoencoder (optional HIPS Autograd)."""

import autograd.numpy as anp
from autograd import grad
import numpy as np

from .optimizers import Optimizer


def initialize_vae(features=2, hidden=12, latent=1, seed=42):
    rng = np.random.default_rng(seed)
    params = {}
    for name, a, b in (("enc", features, hidden), ("mu", hidden, latent),
                       ("lv", hidden, latent), ("dec", latent, hidden),
                       ("out", hidden, features)):
        params["W_"+name] = rng.normal(0, np.sqrt(2/(a+b)), (a, b))
        params["b_"+name] = np.zeros(b)
    return params


def encode(X, p, xp=np):
    h = xp.tanh(xp.matmul(X, p["W_enc"])+p["b_enc"])
    mu = xp.matmul(h, p["W_mu"])+p["b_mu"]
    # Smooth bounded log variance prevents numerical overflow in the toy model.
    logvar = 6.*xp.tanh((xp.matmul(h, p["W_lv"])+p["b_lv"])/6.)
    return mu, logvar


def reparameterize(mu, logvar, noise, xp=np):
    return mu + xp.exp(.5*logvar)*noise


def decode(z, p, xp=np):
    h = xp.tanh(xp.matmul(z, p["W_dec"])+p["b_dec"])
    return xp.matmul(h, p["W_out"])+p["b_out"]


def kl_standard_normal(mu, logvar, xp=np):
    """KL(q(z|x) || N(0,I)), one sum over latent dimensions per record."""
    return .5*xp.sum(xp.exp(logvar)+mu**2-1.-logvar, axis=-1)


def gaussian_nll(X, mean, sigma=.3, xp=np):
    """Per-record observation NLL under fixed isotropic Gaussian likelihood."""
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Observation sigma must be positive.")
    return .5*xp.sum(((X-mean)/sigma)**2+np.log(2*np.pi*sigma**2), axis=-1)


def negative_elbo(p, X, noise, sigma=.3):
    mu, lv = encode(X, p, anp)
    reconstruction = decode(reparameterize(mu, lv, noise, anp), p, anp)
    return anp.mean(gaussian_nll(X, reconstruction, sigma, anp)+kl_standard_normal(mu, lv, anp))


_loss_grad = grad(negative_elbo)


def vae_gradients(p, X, noise, sigma=.3):
    return _loss_grad(p, X, noise, sigma)


def train_vae(X, initial, rate=.01, steps=300, batch_size=32, seed=27, sigma=.3):
    if X.ndim != 2 or not len(X) or not np.isfinite(X).all() or steps < 1 or batch_size < 1:
        raise ValueError("Require finite nonempty matrix and positive training budget.")
    rng = np.random.default_rng(seed)
    p = {k: v.copy() for k, v in initial.items()}
    optimizer = Optimizer("adam", rate)
    latent = p["b_mu"].size
    diagnostic_noise = np.random.default_rng(seed+1).normal(size=(len(X), latent))
    history = [(0, float(negative_elbo(p, X, diagnostic_noise, sigma)))]
    for step in range(1, steps+1):
        ids = rng.choice(len(X), min(len(X), batch_size), replace=False)
        noise = rng.normal(size=(len(ids), latent))
        p = optimizer.step(p, vae_gradients(p, X[ids], noise, sigma))
        if step % 25 == 0 or step == steps:
            history.append((step, float(negative_elbo(p, X, diagnostic_noise, sigma))))
    return p, np.asarray(history)


def evaluate_vae(X, p, draws=32, seed=83, sigma=.3):
    """Monte Carlo posterior reconstruction expectation and analytical KL."""
    if draws < 1:
        raise ValueError("Require positive posterior draws.")
    mu, lv = encode(X, p)
    rng = np.random.default_rng(seed)
    errors, nll = [], []
    for _ in range(draws):
        z = reparameterize(mu, lv, rng.normal(size=mu.shape))
        estimate = decode(z, p)
        errors.append(np.mean((estimate-X)**2))
        nll.append(np.mean(gaussian_nll(X, estimate, sigma)))
    kl = float(kl_standard_normal(mu, lv).mean())
    return {"posterior_mse": float(np.mean(errors)),
            "mean_code_mse": float(np.mean((decode(mu, p)-X)**2)),
            "reconstruction_nll": float(np.mean(nll)), "kl": kl,
            "elbo": -float(np.mean(nll))-kl}


def prior_samples(p, count, seed=90, sigma=.3):
    """Draw latent from N(0,I), then draw actual observations from p(x|z)."""
    if count < 1 or not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Require positive count and observation sigma.")
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(count, p["b_mu"].size))
    mean = decode(z, p)
    return mean, mean+rng.normal(0., sigma, mean.shape)


CENTERS = np.array([[-1.4, -.8], [0., .9], [1.4, -.8]])


def mixture_data(count, seed):
    rng = np.random.default_rng(seed)
    modes = rng.integers(len(CENTERS), size=count)
    X = CENTERS[modes]+rng.normal(0., .22, size=(count, 2))
    return X, modes
