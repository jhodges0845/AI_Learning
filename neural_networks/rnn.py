"""Small recurrent sequence classifier with explicit BPTT."""

import numpy as np

from .backprop import binary_loss
from .mlp import activate
from .optimizers import Optimizer


def initialize_rnn(input_features, hidden_units=8, seed=42):
    rng = np.random.default_rng(seed)
    return {
        "Wx": rng.normal(0., 1./np.sqrt(input_features), (input_features, hidden_units)),
        "Wh": rng.normal(0., 1./np.sqrt(hidden_units), (hidden_units, hidden_units)),
        "b": np.zeros(hidden_units),
        "Wo": rng.normal(0., 1./np.sqrt(hidden_units), (hidden_units, 1)),
        "bo": np.zeros(1),
    }


def recurrent_states(X, params):
    """Return initial zero state and one updated hidden state per time step."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 3 or not all(X.shape) or X.shape[2] != params["Wx"].shape[0]:
        raise ValueError("Expected nonempty (batch,time,features) input of fitted width.")
    states = [np.zeros((len(X), params["Wh"].shape[0]))]
    for t in range(X.shape[1]):
        states.append(np.tanh(X[:, t] @ params["Wx"] +
                              states[-1] @ params["Wh"] + params["b"]))
    return states


def sequence_logits(X, params):
    return recurrent_states(X, params)[-1] @ params["Wo"] + params["bo"]


def rnn_loss_and_gradients(X, y, params):
    """One binary target per sequence, loss averaged across sequences."""
    X = np.asarray(X, dtype=float)
    h = recurrent_states(X, params)
    logits = h[-1] @ params["Wo"] + params["bo"]
    y = np.asarray(y, dtype=float).reshape(-1, 1)
    loss = binary_loss(logits, y)
    dz = (activate(logits, "sigmoid")-y)/len(y)
    grads = {"Wo": h[-1].T @ dz, "bo": dz.sum(axis=0),
             "Wx": np.zeros_like(params["Wx"]), "Wh": np.zeros_like(params["Wh"]),
             "b": np.zeros_like(params["b"])}
    dh = dz @ params["Wo"].T
    for t in reversed(range(X.shape[1])):
        da = dh*(1.-h[t+1]**2)
        grads["Wx"] += X[:, t].T @ da
        grads["Wh"] += h[t].T @ da
        grads["b"] += da.sum(axis=0)
        dh = da @ params["Wh"].T
    return loss, grads


def train_rnn(X, y, initial, learning_rate=0.03, epochs=180):
    params = {k: v.copy() for k, v in initial.items()}
    optimizer = Optimizer("adam", learning_rate)
    history = []
    for _ in range(epochs):
        loss, grads = rnn_loss_and_gradients(X, y, params)
        history.append(loss)
        params = optimizer.step(params, grads)
    history.append(rnn_loss_and_gradients(X, y, params)[0])
    return params, np.array(history)
