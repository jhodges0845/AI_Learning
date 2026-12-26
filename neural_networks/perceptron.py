"""Binary perceptron implemented with NumPy, not backpropagation."""

import numpy as np


class PerceptronModel:
    """Single linear threshold unit; labels must be 0 or 1."""

    def __init__(self, learning_rate=1.0, max_epochs=100, random_state=42,
                 shuffle=True):
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive.")
        if not isinstance(max_epochs, int) or max_epochs < 1:
            raise ValueError("max_epochs must be a positive integer.")
        self.learning_rate = learning_rate
        self.max_epochs = max_epochs
        self.random_state = random_state
        self.shuffle = shuffle
        self.is_trained = False

    def train(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2 or not len(X) or not X.shape[1] or not np.isfinite(X).all():
            raise ValueError("X must be a nonempty finite feature matrix.")
        if y.shape != (len(X),) or not np.isin(y, [0, 1]).all():
            raise ValueError("y must contain one binary label per record.")
        y = y.astype(int)
        self.weights_ = np.zeros(X.shape[1])
        self.bias_ = 0.0
        self.mistakes_ = []
        rng = np.random.default_rng(self.random_state)
        self.converged_ = False
        for _ in range(self.max_epochs):
            count = 0
            order = rng.permutation(len(X)) if self.shuffle else np.arange(len(X))
            for i in order:
                prediction = int(X[i] @ self.weights_ + self.bias_ >= 0)
                error = y[i] - prediction
                if error:
                    self.weights_ += self.learning_rate * error * X[i]
                    self.bias_ += self.learning_rate * error
                    count += 1
            self.mistakes_.append(count)
            if count == 0:
                self.converged_ = True
                break
        self.is_trained = True

    def decision_function(self, X):
        if not self.is_trained:
            raise RuntimeError("Model has not been trained yet. Call train() first.")
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != len(self.weights_) or not np.isfinite(X).all():
            raise ValueError("X must be a finite feature matrix with the fitted width.")
        return X @ self.weights_ + self.bias_

    def predict(self, X):
        return (self.decision_function(X) >= 0).astype(int)
