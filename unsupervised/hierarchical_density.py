"""Transductive clustering: fitted labels, not future point predictions."""

import numpy as np
from sklearn.cluster import AgglomerativeClustering, DBSCAN
from sklearn.preprocessing import StandardScaler


class FittedClustering:
    """Fit a cohort and expose the assignments of those exact records."""

    def __init__(self, estimator, scale):
        self.model = estimator
        self.scaler = StandardScaler() if scale else None
        self.is_trained = False

    def train(self, X):
        geometry = self.scaler.fit_transform(X) if self.scaler is not None else X
        self.model.fit(geometry)
        self.is_trained = True

    def _check_trained(self):
        if not self.is_trained:
            raise RuntimeError("Model has not been trained yet. Call train() first.")

    @property
    def labels_(self):
        self._check_trained()
        return self.model.labels_.copy()

    def transform(self, X):
        """Express records in fitted geometry; does not assign clusters."""
        self._check_trained()
        return self.scaler.transform(X) if self.scaler is not None else np.asarray(X)


class HierarchicalModel(FittedClustering):
    """Agglomerative clustering with a full tree available for inspection."""

    def __init__(self, n_clusters=2, linkage="ward", scale=True):
        super().__init__(AgglomerativeClustering(
            n_clusters=n_clusters, linkage=linkage,
            compute_distances=True, compute_full_tree=True,
        ), scale)


class DBSCANModel(FittedClustering):
    """Density-connected clusters; a fitted label of -1 denotes noise."""

    def __init__(self, eps=0.5, min_samples=5, scale=True):
        super().__init__(DBSCAN(eps=eps, min_samples=min_samples), scale)
