"""Shared lifecycle for supervised classifiers used in the learning lab."""

from sklearn.datasets import make_classification
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split


class ClassificationModel:
    """Provide the same train/predict/evaluate workflow for each classifier."""

    def __init__(self, estimator):
        self.model = estimator
        self.is_trained = False

    def generate_data(self, n_samples=200, random_state=42):
        return make_classification(
            n_samples=n_samples,
            n_features=2,
            n_informative=2,
            n_redundant=0,
            n_clusters_per_class=1,
            random_state=random_state,
        )

    def split(self, X, y, test_size=0.2, random_state=42):
        return train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

    def train(self, X_train, y_train):
        self.model.fit(X_train, y_train)
        self.is_trained = True

    def _check_trained(self):
        if not self.is_trained:
            raise RuntimeError("Model has not been trained yet. Call train() first.")

    def predict(self, X):
        self._check_trained()
        return self.model.predict(X)

    def predict_proba(self, X):
        self._check_trained()
        return self.model.predict_proba(X)

    @property
    def classes_(self):
        self._check_trained()
        return self.model.classes_

    def evaluate(self, X_test, y_test):
        predictions = self.predict(X_test)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, predictions, average="macro", zero_division=0
        )
        return {
            "accuracy": accuracy_score(y_test, predictions),
            "precision_macro": precision,
            "recall_macro": recall,
            "f1_macro": f1,
        }
