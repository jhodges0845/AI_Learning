"""Explicit dense forward layers and activation functions for learning."""

import numpy as np


def activate(z, name):
    """Elementwise activations, with an overflow-safe logistic sigmoid."""
    z = np.asarray(z, dtype=float)
    if name == "identity":
        return z
    if name == "relu":
        return np.maximum(0., z)
    if name == "tanh":
        return np.tanh(z)
    if name == "sigmoid":
        return np.exp(-np.logaddexp(0., -z))
    raise ValueError(f"Unknown activation: {name}")


def dense_forward(X, weights, bias, activation="identity"):
    """Apply a dense layer to a batch: (batch,in) @ (in,out) + (out,)."""
    X = np.asarray(X, dtype=float)
    weights = np.asarray(weights, dtype=float)
    bias = np.asarray(bias, dtype=float)
    if X.ndim != 2 or weights.ndim != 2 or X.shape[1] != weights.shape[0]:
        raise ValueError("Input and weight matrices have incompatible dimensions.")
    if bias.shape != (weights.shape[1],):
        raise ValueError("Bias must have one entry per output unit.")
    return activate(X @ weights + bias, activation)


def mlp_forward(X, layers):
    """Apply (weights, bias, activation) tuples in order, with no fitting."""
    output = np.asarray(X, dtype=float)
    if output.ndim != 2:
        raise ValueError("X must be a batch feature matrix.")
    for weights, bias, activation in layers:
        output = dense_forward(output, weights, bias, activation)
    return output
