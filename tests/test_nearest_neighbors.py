import numpy as np
import pytest
from sklearn.model_selection import StratifiedKFold, cross_validate

from supervised.classification.nearest_neighbors import NearestNeighborsModel


def test_vote_and_class_tie():
    X = [[0.0], [2.0], [4.0], [9.0]]
    y = ["B", "A", "A", "B"]
    model = NearestNeighborsModel(n_neighbors=2, scale=False)
    with pytest.raises(RuntimeError):
        model.predict([[0.7]])
    model.train(X, y)
    # No distance tie at the cutoff. A and B have one vote each.
    assert model.predict([[0.7]]).tolist() == ["A"]
    np.testing.assert_allclose(model.predict_proba([[0.7]]), [[0.5, 0.5]])
    assert model.predict([[3.0]]).tolist() == ["A"]


def test_scaler_is_fit_inside_each_fold():
    X = np.arange(40.).reshape(20, 2)
    y = np.tile([0, 1], 10)
    splits = list(StratifiedKFold(4, shuffle=True, random_state=10).split(X, y))
    fitted = cross_validate(NearestNeighborsModel(3).model, X, y,
                            cv=splits, return_estimator=True)
    for (train, _), est in zip(splits, fitted["estimator"]):
        np.testing.assert_allclose(est.named_steps["scale"].mean_, X[train].mean(axis=0))
