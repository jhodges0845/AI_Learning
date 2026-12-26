"""Principal component projections with train-only optional scaling."""

from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class PCAModel:
    """Fit centered principal components and reconstruct in original units."""

    def __init__(self, n_components=None, scale=False):
        self.model = Pipeline([
            ("scale", StandardScaler() if scale else "passthrough"),
            ("pca", PCA(n_components=n_components, svd_solver="full")),
        ])
        self.is_trained = False

    def train(self, X):
        self.model.fit(X)
        self.is_trained = True

    def _check_trained(self):
        if not self.is_trained:
            raise RuntimeError("Model has not been trained yet. Call train() first.")

    def transform(self, X):
        self._check_trained()
        return self.model.transform(X)

    def inverse_transform(self, Z):
        self._check_trained()
        return self.model.inverse_transform(Z)

    @property
    def components_(self):
        """Orthonormal rows in the fitted (scaled, if enabled) feature space."""
        self._check_trained()
        return self.model.named_steps["pca"].components_.copy()

    @property
    def explained_variance_ratio_(self):
        self._check_trained()
        return self.model.named_steps["pca"].explained_variance_ratio_.copy()
