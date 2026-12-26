"""Small learned nonlinear autoencoder and denoising training objective."""

import numpy as np

from .mlp import dense_forward
from .optimizers import Optimizer
from .regularization import initialize_dense


def initialize_autoencoder(features, hidden=10, latent=2, seed=42):
    rng = np.random.default_rng(seed)
    sizes = [features, hidden, latent, hidden, features]
    params = {}
    for i, (fan_in, fan_out) in enumerate(zip(sizes, sizes[1:])):
        params[f"W{i}"] = initialize_dense(fan_in, fan_out, "xavier", rng)
        params[f"b{i}"] = np.zeros(fan_out)
    return params


def encode(X, params):
    hidden = dense_forward(X, params["W0"], params["b0"], "tanh")
    return dense_forward(hidden, params["W1"], params["b1"])


def decode(Z, params):
    hidden = dense_forward(Z, params["W2"], params["b2"], "tanh")
    return dense_forward(hidden, params["W3"], params["b3"])


def reconstruct(X, params):
    return decode(encode(X, params), params)


def reconstruction_loss_and_gradients(X, target, params):
    """Mean squared error across all records and reconstructed features."""
    X, target = np.asarray(X, dtype=float), np.asarray(target, dtype=float)
    layers = [X]
    for i, name in enumerate(["tanh", "identity", "tanh", "identity"]):
        layers.append(dense_forward(layers[-1], params[f"W{i}"], params[f"b{i}"], name))
    if layers[-1].shape != target.shape or not target.size:
        raise ValueError("Target must match the nonempty reconstructed matrix.")
    error = layers[-1]-target
    loss = float(np.mean(error**2))
    upstream = 2*error/target.size
    grads = {}
    for i in reversed(range(4)):
        da = upstream*(1.-layers[i+1]**2) if i in (0, 2) else upstream
        grads[f"W{i}"] = layers[i].T @ da
        grads[f"b{i}"] = da.sum(axis=0)
        upstream = da @ params[f"W{i}"].T
    return loss, grads


def train_autoencoder(X, target, initial, learning_rate=0.02, epochs=150):
    params = {k: v.copy() for k, v in initial.items()}
    optimizer = Optimizer("adam", learning_rate)
    history = []
    for _ in range(epochs):
        loss, grads = reconstruction_loss_and_gradients(X, target, params)
        history.append(loss)
        params = optimizer.step(params, grads)
    history.append(reconstruction_loss_and_gradients(X, target, params)[0])
    return params, np.asarray(history)
