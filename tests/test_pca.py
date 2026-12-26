import numpy as np
import pytest

from unsupervised.pca import PCAModel


def test_projection_matches_centered_covariance_and_is_orthonormal():
    X = np.array([[1., 2.], [2., 4.], [3., 4.], [4., 7.]])
    model = PCAModel(n_components=1)
    with pytest.raises(RuntimeError):
        model.transform(X)
    model.train(X)
    centered = X - X.mean(axis=0)
    covariance = centered.T @ centered / (len(X)-1)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    np.testing.assert_allclose(model.components_ @ model.components_.T, [[1.]])
    # Compare projectors rather than eigenvector signs.
    v = eigenvectors[:, -1:]
    np.testing.assert_allclose(model.components_.T @ model.components_, v @ v.T)
    np.testing.assert_allclose(model.transform(X), centered @ model.components_.T)
    np.testing.assert_allclose(model.explained_variance_ratio_,
                               [eigenvalues[-1]/eigenvalues.sum()])


def test_full_scaled_reconstruction_and_training_only_mean():
    X = np.array([[1., 20.], [2., 40.], [3., 40.], [4., 70.]])
    held = np.array([[100., 300.]])
    model = PCAModel(n_components=2, scale=True)
    model.train(X)
    np.testing.assert_allclose(model.inverse_transform(model.transform(held)), held)
    np.testing.assert_allclose(model.model.named_steps["scale"].mean_, X.mean(axis=0))
    np.testing.assert_allclose(model.explained_variance_ratio_.sum(), 1.)


def test_training_reconstruction_error_matches_discarded_variance():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(40, 4)) * [4., 2., 1., 0.5]
    full = PCAModel()
    full.train(X)
    variance = full.model.named_steps["pca"].explained_variance_
    previous = float("inf")
    for k in range(1, 5):
        reduced = PCAModel(n_components=k)
        reduced.train(X)
        sse = ((X - reduced.inverse_transform(reduced.transform(X))) ** 2).sum()
        np.testing.assert_allclose(sse, (len(X)-1)*variance[k:].sum(), atol=1e-10)
        assert sse <= previous
        previous = sse
