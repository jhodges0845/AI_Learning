import numpy as np
import pytest

from unsupervised.kmeans import KMeansModel, lloyd_step


def test_lloyd_objective_nonincreasing_and_empty_cluster():
    X = np.array([[0.], [1.], [9.], [10.]])
    centers = np.array([[0.], [8.], [100.]])
    previous = float("inf")
    for _ in range(4):
        centers, labels, before, after = lloyd_step(X, centers)
        assert after <= before <= previous
        previous = after
    np.testing.assert_allclose(centers, [[0.5], [9.5], [100.]])
    np.testing.assert_array_equal(labels, [0, 0, 1, 1])


def test_scaled_centers_predictions_and_seed():
    X = np.array([[0., 0.], [0., 10.], [10., 100.], [10., 110.]])
    a = KMeansModel(n_clusters=2)
    b = KMeansModel(n_clusters=2)
    with pytest.raises(RuntimeError):
        a.predict(X)
    a.train(X)
    b.train(X)
    np.testing.assert_array_equal(a.predict(X), b.predict(X))
    np.testing.assert_allclose(a.centers_, b.centers_)
    np.testing.assert_allclose(a.centers_[np.argsort(a.centers_[:, 0])],
                               [[0., 5.], [10., 105.]])
    np.testing.assert_allclose(a.model.named_steps["scale"].mean_, X.mean(axis=0))
    predicted = a.predict(X)
    np.testing.assert_allclose(a.inertia_,
        ((a.model.named_steps["scale"].transform(X) -
          a.model.named_steps["cluster"].cluster_centers_[predicted]) ** 2).sum())


def test_unscaled_centers():
    model = KMeansModel(n_clusters=2, scale=False)
    model.train([[0.], [1.], [9.], [10.]])
    np.testing.assert_allclose(np.sort(model.centers_.ravel()), [0.5, 9.5])
