import numpy as np
import pytest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold, cross_validate

from supervised.classification.support_vector_machine import SupportVectorMachineModel


def test_linear_scores_and_support_vectors():
    X = np.array([[-3.], [-2.], [2.], [3.]])
    y = np.array([0, 0, 1, 1])
    model = SupportVectorMachineModel(kernel="linear", C=10)
    with pytest.raises(RuntimeError):
        model.decision_function(X)
    model.train(X, y)
    np.testing.assert_array_equal(model.predict(X), y)
    scores = model.decision_function(X)
    np.testing.assert_array_equal(scores > 0, y == 1)
    assert set(model.model.named_steps["svm"].support_) == {1, 2}
    with pytest.raises(RuntimeError, match="calibrated estimator"):
        model.predict_proba(X)


def test_separate_calibration():
    X = np.arange(20.).reshape(-1, 1)
    y = (X[:, 0] >= 10).astype(int)
    model = CalibratedClassifierCV(SupportVectorMachineModel().model,
                                   cv=3, ensemble=False).fit(X, y)
    probabilities = model.predict_proba(X)
    assert probabilities.shape == (20, 2)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.)


def test_scaling_uses_training_fold_only():
    X = np.arange(40.).reshape(20, 2)
    y = np.tile([0, 1], 10)
    splits = list(StratifiedKFold(4, shuffle=True, random_state=10).split(X, y))
    result = cross_validate(SupportVectorMachineModel().model, X, y,
                            cv=splits, return_estimator=True)
    for (train, _), model in zip(splits, result["estimator"]):
        np.testing.assert_allclose(model.named_steps["scale"].mean_,
                                   X[train].mean(axis=0))
