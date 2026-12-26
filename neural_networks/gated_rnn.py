"""Optional Autograd LSTM and GRU cells, with actual learned parameters."""

import autograd.numpy as anp
from autograd import value_and_grad
import numpy as np

from .optimizers import Optimizer


def sigmoid(z):
    return anp.exp(-anp.logaddexp(0., -z))


def initialize_gated(input_features, hidden_units, kind, seed=42):
    if kind not in {"lstm", "gru"}:
        raise ValueError("Unknown gated architecture.")
    rng = np.random.default_rng(seed)
    joint = input_features+hidden_units
    names = ("i", "f", "o", "g") if kind == "lstm" else ("z", "r", "g")
    params = {}
    for name in names:
        params["W"+name] = rng.normal(0., 1./np.sqrt(joint), (joint, hidden_units))
        params["b"+name] = np.ones(hidden_units) if name in {"f", "z"} else np.zeros(hidden_units)
    params["Wo_read"] = rng.normal(0., 1./np.sqrt(hidden_units), (hidden_units, 1))
    params["bo_read"] = np.zeros(1)
    return params


def lstm_step(x, h, c, p):
    """Input/forget/output gates and candidate, then additive cell update."""
    joined = anp.concatenate([x, h], axis=1)
    i = sigmoid(anp.dot(joined, p["Wi"])+p["bi"])
    f = sigmoid(anp.dot(joined, p["Wf"])+p["bf"])
    o = sigmoid(anp.dot(joined, p["Wo"])+p["bo"])
    g = anp.tanh(anp.dot(joined, p["Wg"])+p["bg"])
    new_c = f*c+i*g
    new_h = o*anp.tanh(new_c)
    return new_h, new_c, (i, f, o)


def gru_step(x, h, p):
    """Update gate z retains old state; reset gate masks candidate's old state."""
    joined = anp.concatenate([x, h], axis=1)
    z = sigmoid(anp.dot(joined, p["Wz"])+p["bz"])
    r = sigmoid(anp.dot(joined, p["Wr"])+p["br"])
    candidate = anp.tanh(anp.dot(anp.concatenate([x, r*h], axis=1), p["Wg"])+p["bg"])
    new_h = z*h+(1.-z)*candidate
    return new_h, (z, r)


def gated_forward(X, params, kind):
    """Unroll one complete cohort with independent zero initial states."""
    if kind not in {"lstm", "gru"}:
        raise ValueError("Unknown gated architecture.")
    h = anp.zeros((X.shape[0], params["Wo_read"].shape[0]))
    c = anp.zeros_like(h)
    gates = []
    for t in range(X.shape[1]):
        if kind == "lstm":
            h, c, record = lstm_step(X[:, t], h, c, params)
        else:
            h, record = gru_step(X[:, t], h, params)
        gates.append(record)
    return anp.dot(h, params["Wo_read"])+params["bo_read"], gates


def gated_loss(params, X, y, kind):
    logits, _ = gated_forward(X, params, kind)
    return anp.mean(anp.logaddexp(0., (1.-2.*y)*logits))


_value_grad = value_and_grad(gated_loss)


def gated_loss_and_gradients(X, y, params, kind):
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).reshape(-1, 1)
    if X.ndim != 3 or not all(X.shape) or y.shape != (len(X), 1) or not np.isin(y, [0, 1]).all():
        raise ValueError("Require nonempty sequence batch and one binary target per sequence.")
    value, grads = _value_grad(params, X, y, kind)
    return float(value), dict(grads)


def train_gated(X, y, initial, kind, learning_rate=0.03, epochs=100):
    params = {k: v.copy() for k, v in initial.items()}
    optimizer = Optimizer("adam", learning_rate)
    history = []
    for _ in range(epochs):
        loss, gradients = gated_loss_and_gradients(X, y, params, kind)
        history.append(loss)
        params = optimizer.step(params, gradients)
    history.append(gated_loss_and_gradients(X, y, params, kind)[0])
    return params, np.array(history)
