"""Tiny NHWC convolutional classifier with explicit NumPy filter gradients."""

import numpy as np

from .backprop import binary_loss
from .mlp import activate
from .optimizers import Optimizer


def image_patches(X, kernel_size, stride=1, padding=0):
    """Extract NHWC patches as (N, Hout, Wout, Kh, Kw, Cin)."""
    X = np.asarray(X, dtype=float)
    kh, kw = kernel_size
    if X.ndim != 4 or any(n < 1 for n in X.shape):
        raise ValueError("X must have nonempty NHWC dimensions.")
    if kh < 1 or kw < 1 or stride < 1 or padding < 0:
        raise ValueError("Invalid kernel size, stride or padding.")
    padded = np.pad(X, ((0, 0), (padding, padding), (padding, padding), (0, 0)))
    if kh > padded.shape[1] or kw > padded.shape[2]:
        raise ValueError("Kernel does not fit padded image.")
    windows = np.lib.stride_tricks.sliding_window_view(
        padded, (kh, kw), axis=(1, 2)
    )
    return windows[:, ::stride, ::stride].transpose(0, 1, 2, 4, 5, 3)


def conv2d(X, filters, bias, stride=1, padding=0):
    """Cross-correlate spatial filters (Kh, Kw, Cin, Cout)."""
    filters, bias = np.asarray(filters, dtype=float), np.asarray(bias, dtype=float)
    if filters.ndim != 4 or bias.shape != (filters.shape[-1],):
        raise ValueError("Filters must be Kh,Kw,Cin,Cout with one bias per output.")
    patches = image_patches(X, filters.shape[:2], stride, padding)
    if patches.shape[-1] != filters.shape[2]:
        raise ValueError("Input and filter channel counts differ.")
    return np.einsum("nhwklc,klcf->nhwf", patches, filters) + bias


def global_average_pool(features):
    """Average independently over spatial axes, retaining channels."""
    if np.ndim(features) != 4:
        raise ValueError("Require NHWC feature maps.")
    return np.mean(features, axis=(1, 2))


def initialize_cnn(channels=1, filters=4, seed=42):
    rng = np.random.default_rng(seed)
    return {
        "K": rng.normal(0., np.sqrt(2./(9*channels+9*filters)), (3, 3, channels, filters)),
        "b": np.zeros(filters),
        "W": rng.normal(0., 1./np.sqrt(filters), (filters, 1)),
        "c": np.zeros(1),
    }


def cnn_logits(X, params):
    """Valid convolution, tanh, global average pool, one binary logit."""
    maps = activate(conv2d(X, params["K"], params["b"]), "tanh")
    pooled = global_average_pool(maps)
    return pooled @ params["W"] + params["c"]


def cnn_loss_and_gradients(X, y, params):
    """Differentiate all trainable arrays for the one-convolution model."""
    patches = image_patches(X, params["K"].shape[:2])
    z = np.einsum("nhwklc,klcf->nhwf", patches, params["K"]) + params["b"]
    h = activate(z, "tanh")
    pooled = global_average_pool(h)
    logits = pooled @ params["W"] + params["c"]
    y = np.asarray(y, dtype=float).reshape(-1, 1)
    loss = binary_loss(logits, y)
    dz = (activate(logits, "sigmoid") - y)/len(y)
    dp = dz @ params["W"].T
    # The same channel gradient is shared uniformly across spatial positions.
    dh = dp[:, None, None, :]/(h.shape[1]*h.shape[2])
    dconv = dh*(1.-h**2)
    return loss, {
        "K": np.einsum("nhwklc,nhwf->klcf", patches, dconv),
        "b": dconv.sum(axis=(0, 1, 2)),
        "W": pooled.T @ dz,
        "c": dz.sum(axis=0),
    }


def train_cnn(X, y, initial, learning_rate=0.05, epochs=100):
    """Full-batch Adam on a tiny classifier, with deterministic initialization."""
    params = {k: v.copy() for k, v in initial.items()}
    optimizer = Optimizer("adam", learning_rate)
    history = []
    for _ in range(epochs):
        loss, grads = cnn_loss_and_gradients(X, y, params)
        history.append(loss)
        params = optimizer.step(params, grads)
    history.append(cnn_loss_and_gradients(X, y, params)[0])
    return params, np.array(history)
