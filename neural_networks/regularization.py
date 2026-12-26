"""Initialization and L2-regularized objectives for the teaching MLP."""

import numpy as np

from .backprop import loss_and_gradients


def initialize_dense(fan_in, fan_out, scheme, rng):
    """Draw a dense weight matrix using a declared variance convention."""
    if fan_in < 1 or fan_out < 1:
        raise ValueError("Layer widths must be positive.")
    if scheme == "zeros":
        return np.zeros((fan_in, fan_out))
    if scheme == "xavier":
        std = np.sqrt(2./(fan_in+fan_out))
    elif scheme == "he":
        std = np.sqrt(2./fan_in)
    elif scheme == "unit":
        std = 1.
    else:
        raise ValueError("Unknown initialization scheme.")
    return rng.normal(0., std, (fan_in, fan_out))


def initialize_mlp(input_features, hidden_units, scheme="xavier", seed=42):
    """Initialize one hidden layer with zero biases and seeded weights."""
    rng = np.random.default_rng(seed)
    return {
        "W1": initialize_dense(input_features, hidden_units, scheme, rng),
        "b1": np.zeros(hidden_units),
        "W2": initialize_dense(hidden_units, 1, scheme, rng),
        "b2": np.zeros(1),
    }


def regularized_loss_and_gradients(X, y, params, strength):
    """Mean BCE + strength/2 times squared weights; do not penalize biases."""
    if not np.isfinite(strength) or strength < 0:
        raise ValueError("strength must be finite and nonnegative.")
    loss, grads = loss_and_gradients(X, y, params)
    for name in ("W1", "W2"):
        loss += 0.5*strength*np.sum(params[name]**2)
        grads[name] += strength*params[name]
    return loss, grads
