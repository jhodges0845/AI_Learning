"""K-means clustering and an explicit educational Lloyd iteration."""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def lloyd_step(X, centers):
    """Assign points, update means, and report objective before and after.

    Keep empty-cluster centers in place. This is a single teaching step,
    not a replacement for robust initialization or production KMeans.
    """
    X = np.asarray(X, dtype=float)
    centers = np.asarray(centers, dtype=float)
    distances = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    labels = distances.argmin(axis=1)
    before = distances[np.arange(len(X)), labels].sum()
    updated = centers.copy()
    for i in range(len(centers)):
        assigned = X[labels == i]
        if len(assigned):
            updated[i] = assigned.mean(axis=0)
    after = ((X - updated[labels]) ** 2).sum()
    return updated, labels, float(before), float(after)


class KMeansModel:
    """Label-free fit and assignment of new samples with optional scaling."""

    def __init__(self, n_clusters=3, scale=True, init="k-means++",
                 n_init=10, random_state=42):
        self.model = Pipeline([
            ("scale", StandardScaler() if scale else "passthrough"),
            ("cluster", KMeans(n_clusters=n_clusters, init=init, n_init=n_init,
                               random_state=random_state)),
        ])
        self.is_trained = False

    def train(self, X_train):
        self.model.fit(X_train)
        self.is_trained = True

    def _check_trained(self):
        if not self.is_trained:
            raise RuntimeError("Model has not been trained yet. Call train() first.")

    def predict(self, X):
        self._check_trained()
        return self.model.predict(X)

    @property
    def centers_(self):
        """Return fitted centers in the original input units."""
        self._check_trained()
        centers = self.model.named_steps["cluster"].cluster_centers_
        scaler = self.model.named_steps["scale"]
        return centers.copy() if scaler == "passthrough" else scaler.inverse_transform(centers)

    @property
    def inertia_(self):
        """Return training inertia in the fitted feature space."""
        self._check_trained()
        return self.model.named_steps["cluster"].inertia_
