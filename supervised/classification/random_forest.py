"""Bootstrap aggregation and random forests with the shared lifecycle."""

from sklearn.ensemble import RandomForestClassifier

from .base import ClassificationModel


class RandomForestModel(ClassificationModel):
    """An ensemble of bootstrap trees with optional feature subsampling."""

    def __init__(self, n_estimators=100, max_features="sqrt", max_depth=None,
                 oob_score=False, random_state=42):
        super().__init__(RandomForestClassifier(
            n_estimators=n_estimators, max_features=max_features,
            max_depth=max_depth, bootstrap=True, oob_score=oob_score,
            random_state=random_state, n_jobs=1,
        ))
