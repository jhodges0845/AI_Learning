import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score

from unsupervised.hierarchical_density import HierarchicalModel, DBSCANModel


def test_hierarchical_labels_and_merge_tree():
    X = [[0.], [0.2], [5.], [5.2]]
    model = HierarchicalModel(n_clusters=2, scale=False)
    with pytest.raises(RuntimeError):
        _ = model.labels_
    model.train(X)
    assert adjusted_rand_score([0, 0, 1, 1], model.labels_) == 1
    assert model.model.children_.shape == (3, 2)
    assert (np.diff(model.model.distances_) >= 0).all()
    assert not hasattr(model, "predict")


def test_dbscan_core_and_noise_labels():
    X = [[0.], [0.1], [0.2], [4.], [4.1], [4.2], [10.]]
    model = DBSCANModel(eps=0.25, min_samples=3, scale=False)
    model.train(X)
    labels = model.labels_
    assert adjusted_rand_score([0, 0, 0, 1, 1, 1], labels[:-1]) == 1
    assert labels[-1] == -1
    assert set(model.model.core_sample_indices_) == set(range(6))
    assert not hasattr(model, "predict")


def test_scaled_geometry_and_refit_labels():
    X = np.array([[0., 0.], [0., 10.], [10., 100.], [10., 110.]])
    model = HierarchicalModel(n_clusters=2)
    model.train(X)
    np.testing.assert_allclose(model.transform(X).mean(axis=0), 0., atol=1e-12)
    model.train(X[:3])
    assert len(model.labels_) == 3
    np.testing.assert_allclose(model.scaler.mean_, X[:3].mean(axis=0))
