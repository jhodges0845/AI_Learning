"""A small tanh MLP with explicit binary cross-entropy backpropagation."""

import numpy as np

from .mlp import activate, dense_forward


def binary_loss(logits, y):
    """Mean binary cross-entropy from logits, with no probability clipping."""
    logits = np.asarray(logits, dtype=float)
    y = np.asarray(y, dtype=float)
    if logits.shape != y.shape or not logits.size or not np.isin(y, [0, 1]).all():
        raise ValueError("Logits and binary labels must have equal nonempty shapes.")
    return float(np.logaddexp(0., (1.-2.*y)*logits).mean())


def loss_and_gradients(X, y, params):
    """Return mean BCE and all parameter gradients for one hidden tanh layer."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1, 1)
    W1, b1, W2, b2 = (params[name] for name in ("W1", "b1", "W2", "b2"))
    h = dense_forward(X, W1, b1, "tanh")
    logits = dense_forward(h, W2, b2)
    loss = binary_loss(logits, y)
    dz2 = (activate(logits, "sigmoid") - y) / len(X)
    dh = dz2 @ W2.T
    dz1 = dh * (1.-h**2)
    return loss, {
        "W1": X.T @ dz1,
        "b1": dz1.sum(axis=0),
        "W2": h.T @ dz2,
        "b2": dz2.sum(axis=0),
    }


def numerical_gradients(X, y, params, epsilon=1e-5):
    """Central differences for tiny smooth examples; not used for training."""
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive.")
    out = {}
    for name, values in params.items():
        gradient = np.zeros_like(values, dtype=float)
        for index in np.ndindex(values.shape):
            plus = {k: v.copy() for k, v in params.items()}
            minus = {k: v.copy() for k, v in params.items()}
            plus[name][index] += epsilon
            minus[name][index] -= epsilon
            high = loss_and_gradients(X, y, plus)[0]
            low = loss_and_gradients(X, y, minus)[0]
            gradient[index] = (high-low)/(2*epsilon)
        out[name] = gradient
    return out


class BackpropModel:
    """One hidden layer, binary logits, full-batch gradient descent."""

    def __init__(self, hidden_units=8, learning_rate=0.1, epochs=500, random_state=42):
        if not isinstance(hidden_units, int) or hidden_units < 1:
            raise ValueError("hidden_units must be positive.")
        if not isinstance(epochs, int) or epochs < 1:
            raise ValueError("epochs must be positive.")
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive.")
        self.hidden_units = hidden_units
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.random_state = random_state
        self.is_trained = False

    def initialize(self, input_features):
        """Seeded small nonzero weights break hidden-unit symmetry."""
        rng = np.random.default_rng(self.random_state)
        return {
            "W1": rng.normal(0., 1./np.sqrt(input_features),
                             (input_features, self.hidden_units)),
            "b1": np.zeros(self.hidden_units),
            "W2": rng.normal(0., 1./np.sqrt(self.hidden_units),
                             (self.hidden_units, 1)),
            "b2": np.zeros(1),
        }

    def train(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2 or not len(X) or not X.shape[1] or not np.isfinite(X).all():
            raise ValueError("X must be a nonempty finite matrix.")
        if y.shape != (len(X),) or not np.isin(y, [0, 1]).all():
            raise ValueError("y must have one binary label per record.")
        self.params_ = self.initialize(X.shape[1])
        self.loss_history_ = []
        for _ in range(self.epochs):
            loss, grads = loss_and_gradients(X, y, self.params_)
            self.loss_history_.append(loss)
            self.params_ = {k: value-self.learning_rate*grads[k]
                            for k, value in self.params_.items()}
        self.loss_history_.append(loss_and_gradients(X, y, self.params_)[0])
        self.is_trained = True

    def decision_function(self, X):
        if not self.is_trained:
            raise RuntimeError("Model has not been trained yet. Call train() first.")
        h = dense_forward(X, self.params_["W1"], self.params_["b1"], "tanh")
        return dense_forward(h, self.params_["W2"], self.params_["b2"]).ravel()

    def predict_proba(self, X):
        p = activate(self.decision_function(X), "sigmoid")
        return np.column_stack([1.-p, p])

    def predict(self, X):
        return (self.decision_function(X) >= 0).astype(int)
