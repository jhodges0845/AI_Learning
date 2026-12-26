"""Distance-based classification with fold-local scaling when used in CV."""

from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .base import ClassificationModel


class NearestNeighborsModel(ClassificationModel):
    """Uniform neighbor votes after optional feature standardization."""

    def __init__(self, n_neighbors=5, scale=True):
        super().__init__(Pipeline([
            ("scale", StandardScaler() if scale else "passthrough"),
            ("neighbors", KNeighborsClassifier(n_neighbors=n_neighbors, metric="euclidean")),
        ]))
