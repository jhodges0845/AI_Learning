"""Optional HIPS Autograd comparison with the explicit NumPy MLP."""

import autograd.numpy as anp
from autograd import value_and_grad
import numpy as np

from .backprop import loss_and_gradients
from .optimizers import Optimizer


def autodiff_loss(params, X, y):
    """Same one-hidden-layer tanh/mean logits BCE objective; traced by Autograd."""
    h = anp.tanh(anp.dot(X, params["W1"])+params["b1"])
    logits = anp.dot(h, params["W2"])+params["b2"]
    return anp.mean(anp.logaddexp(0., (1.-2.*y)*logits))


_autodiff_value_and_grad = value_and_grad(autodiff_loss)


def autodiff_loss_and_gradients(X, y, params):
    """Differentiate the scalar forward expression through every parameter."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).reshape(-1, 1)
    if X.ndim != 2 or not len(X) or y.shape != (len(X), 1) or not np.isin(y, [0, 1]).all():
        raise ValueError("Require a batch matrix and one binary target per record.")
    loss, grads = _autodiff_value_and_grad(params, X, y)
    return float(loss), dict(grads)


def train_comparison(X, y, initial, method, learning_rate=0.1, steps=100):
    """Use identical full-batch SGD for manual or framework-derived gradients."""
    if method not in {"manual", "autodiff"}:
        raise ValueError("Unknown gradient implementation.")
    if not isinstance(steps, int) or steps < 1:
        raise ValueError("steps must be a positive integer.")
    objective = loss_and_gradients if method == "manual" else autodiff_loss_and_gradients
    params = {k: np.array(v, dtype=np.float64, copy=True) for k, v in initial.items()}
    optimizer = Optimizer("sgd", learning_rate)
    history = []
    for _ in range(steps):
        loss, grads = objective(X, y, params)
        history.append(loss)
        params = optimizer.step(params, grads)
    history.append(objective(X, y, params)[0])
    return params, np.asarray(history)
