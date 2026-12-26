"""Gaussian naive Bayes with the shared classifier lifecycle."""

from sklearn.naive_bayes import GaussianNB

from .base import ClassificationModel


class GaussianNaiveBayesModel(ClassificationModel):
    """Classify continuous features using class-conditional Gaussian densities."""

    def __init__(self, var_smoothing=1e-9):
        super().__init__(GaussianNB(var_smoothing=var_smoothing))
