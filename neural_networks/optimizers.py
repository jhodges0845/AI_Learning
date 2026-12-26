"""Small explicit SGD, momentum and Adam updates."""

import numpy as np

from .backprop import loss_and_gradients


class Optimizer:
    """Stateful update rule; reset before starting an independent fit."""

    def __init__(self, method, learning_rate, beta1=0.9, beta2=0.999, epsilon=1e-8):
        if method not in {"sgd", "momentum", "adam"}:
            raise ValueError("Unknown optimizer.")
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be positive and finite.")
        if not 0 <= beta1 < 1 or not 0 <= beta2 < 1:
            raise ValueError("betas must belong to [0, 1).")
        if not np.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("epsilon must be positive and finite.")
        self.method, self.learning_rate = method, learning_rate
        self.beta1, self.beta2, self.epsilon = beta1, beta2, epsilon
        self.reset()

    def reset(self):
        self.t = 0
        self.m = {}
        self.v = {}

    def step(self, params, grads):
        """Return new arrays; gradients must match the current parameters."""
        if params.keys() != grads.keys() or any(
            params[k].shape != grads[k].shape for k in params
        ):
            raise ValueError("Parameter and gradient keys/shapes must agree.")
        self.t += 1
        updated = {}
        for key, value in params.items():
            g = grads[key]
            if self.method == "sgd":
                direction = g
            elif self.method == "momentum":
                self.m[key] = self.beta1*self.m.get(key, np.zeros_like(g)) + g
                direction = self.m[key]
            else:
                self.m[key] = self.beta1*self.m.get(key, np.zeros_like(g)) + (1-self.beta1)*g
                self.v[key] = self.beta2*self.v.get(key, np.zeros_like(g)) + (1-self.beta2)*g**2
                m_hat = self.m[key]/(1-self.beta1**self.t)
                v_hat = self.v[key]/(1-self.beta2**self.t)
                direction = m_hat/(np.sqrt(v_hat)+self.epsilon)
            updated[key] = value-self.learning_rate*direction
        return updated


def train_minibatches(X, y, initial, optimizer, epochs, batch_size, seed=42):
    """Use a fixed epoch budget and seeded permutations shared across runs."""
    X, y = np.asarray(X, dtype=float), np.asarray(y)
    if not len(X) or y.shape != (len(X),):
        raise ValueError("Require nonempty data and one label per record.")
    if not isinstance(epochs, int) or epochs < 1:
        raise ValueError("epochs must be a positive integer.")
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    params = {k: v.copy() for k, v in initial.items()}
    optimizer.reset()
    rng = np.random.default_rng(seed)
    history = [loss_and_gradients(X, y, params)[0]]
    for _ in range(epochs):
        order = rng.permutation(len(X))
        for i in range(0, len(X), batch_size):
            batch = order[i:i+batch_size]
            _, grads = loss_and_gradients(X[batch], y[batch], params)
            params = optimizer.step(params, grads)
        history.append(loss_and_gradients(X, y, params)[0])
    return params, np.asarray(history)
