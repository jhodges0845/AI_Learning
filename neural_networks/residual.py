"""Small equal-width dense residual stacks with explicit gradients."""

import numpy as np

from .backprop import binary_loss
from .mlp import activate, dense_forward
from .optimizers import Optimizer


def residual_block(x, W, b, residual=True):
    """One tanh branch; identity skip requires matching input/output shape."""
    branch = dense_forward(x, W, b, "tanh")
    if residual:
        if branch.shape != np.shape(x):
            raise ValueError("Identity residual addition requires equal shapes.")
        return x+branch
    return branch


def initialize_stack(input_features, width=8, depth=4, seed=42):
    """Identical arrays for both plain and residual networks."""
    rng = np.random.default_rng(seed)
    params = {
        "Win": rng.normal(0, np.sqrt(2/(input_features+width)), (input_features, width)),
        "bin": np.zeros(width),
        "Wout": rng.normal(0, np.sqrt(2/(width+1)), (width, 1)),
        "bout": np.zeros(1),
    }
    for i in range(depth):
        params[f"W{i}"] = rng.normal(0, 0.5/np.sqrt(width), (width, width))
        params[f"b{i}"] = np.zeros(width)
    return params


def _forward(X, params, depth, residual):
    h = dense_forward(X, params["Win"], params["bin"], "tanh")
    first = h
    cache = []
    for i in range(depth):
        branch = dense_forward(h, params[f"W{i}"], params[f"b{i}"], "tanh")
        cache.append((h, branch))
        h = h+branch if residual else branch
    logits = dense_forward(h, params["Wout"], params["bout"])
    return logits, h, first, cache


def stack_logits(X, params, depth, residual):
    return _forward(X, params, depth, residual)[0]


def stack_loss_and_gradients(X, y, params, depth, residual):
    """Differentiate BCE through equal-width blocks and input/output layers."""
    X = np.asarray(X, dtype=float)
    logits, last, first, cache = _forward(X, params, depth, residual)
    y = np.asarray(y, dtype=float).reshape(-1, 1)
    loss = binary_loss(logits, y)
    dz = (activate(logits, "sigmoid")-y)/len(y)
    grads = {"Wout": last.T @ dz, "bout": dz.sum(axis=0)}
    dh = dz @ params["Wout"].T
    for i in reversed(range(depth)):
        previous, branch = cache[i]
        df = dh*(1.-branch**2)
        grads[f"W{i}"] = previous.T @ df
        grads[f"b{i}"] = df.sum(axis=0)
        before = df @ params[f"W{i}"].T
        dh = before+dh if residual else before
    dz_in = dh*(1.-first**2)
    grads["Win"] = X.T @ dz_in
    grads["bin"] = dz_in.sum(axis=0)
    return loss, grads


def train_stack(X, y, initial, depth, residual, learning_rate=0.03, epochs=150):
    params = {k: v.copy() for k, v in initial.items()}
    opt = Optimizer("adam", learning_rate)
    history = []
    for _ in range(epochs):
        loss, grads = stack_loss_and_gradients(X, y, params, depth, residual)
        history.append(loss)
        params = opt.step(params, grads)
    history.append(stack_loss_and_gradients(X, y, params, depth, residual)[0])
    return params, np.asarray(history)
