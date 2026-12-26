"""Tiny graph classifier with row-normalized neighbor message passing."""

import numpy as np

from .backprop import binary_loss
from .mlp import activate
from .optimizers import Optimizer


def normalize_adjacency(A):
    """Add unit self-loops, then row-normalize nonnegative adjacency."""
    A = np.asarray(A, dtype=float)
    if A.ndim not in (2, 3) or A.shape[-1] != A.shape[-2] or not A.shape[-1]:
        raise ValueError("Expected square adjacency or a batch of square matrices.")
    if not np.isfinite(A).all() or (A < 0).any():
        raise ValueError("Adjacency must be finite and nonnegative.")
    with_self = A+np.eye(A.shape[-1])
    return with_self/with_self.sum(axis=-1, keepdims=True)


def messages(X, A):
    """Mean aggregation of own and adjacent node features."""
    X, A = np.asarray(X, dtype=float), np.asarray(A, dtype=float)
    if X.ndim != A.ndim or X.shape[:-1] != A.shape[:-1]:
        raise ValueError("Node count and graph batch must align.")
    return normalize_adjacency(A) @ X


def initialize_gnn(features, hidden=8, seed=42):
    rng = np.random.default_rng(seed)
    return {
        "W": rng.normal(0., np.sqrt(2./features), (features, hidden)),
        "b": np.full(hidden, 0.1),
        "V": rng.normal(0., 1./np.sqrt(hidden), (hidden, 1)),
        "c": np.zeros(1),
    }


def node_embeddings(X, A, params):
    """Equivariant shared node transform after neighborhood aggregation."""
    return activate(messages(X, A) @ params["W"] + params["b"], "relu")


def graph_logits(X, A, params):
    """Permutation-invariant global mean readout."""
    h = node_embeddings(X, A, params)
    return h.mean(axis=-2) @ params["V"] + params["c"]


def gnn_loss_and_gradients(X, A, y, params):
    """Mean binary graph BCE; gradient through readout and shared transform."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 3:
        raise ValueError("Training requires batched equal-node-count graphs.")
    m = messages(X, A)
    z = m @ params["W"] + params["b"]
    h = activate(z, "relu")
    pooled = h.mean(axis=1)
    logits = pooled @ params["V"] + params["c"]
    y = np.asarray(y, dtype=float).reshape(-1, 1)
    loss = binary_loss(logits, y)
    dlogits = (activate(logits, "sigmoid")-y)/len(y)
    dpool = dlogits @ params["V"].T
    dz = dpool[:, None, :]*(z > 0)/h.shape[1]
    return loss, {
        "W": np.einsum("gnf,gnh->fh", m, dz),
        "b": dz.sum(axis=(0, 1)),
        "V": pooled.T @ dlogits,
        "c": dlogits.sum(axis=0),
    }


def train_gnn(X, A, y, initial, learning_rate=0.03, epochs=150):
    params = {k: v.copy() for k, v in initial.items()}
    optimizer = Optimizer("adam", learning_rate)
    history = []
    for _ in range(epochs):
        loss, grads = gnn_loss_and_gradients(X, A, y, params)
        history.append(loss)
        params = optimizer.step(params, grads)
    history.append(gnn_loss_and_gradients(X, A, y, params)[0])
    return params, np.asarray(history)
