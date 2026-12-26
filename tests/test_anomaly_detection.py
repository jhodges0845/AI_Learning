import numpy as np
import pytest

from unsupervised.anomaly_detection import (
    IsolationForestScorer, PCAReconstructionScorer,
    normal_threshold, classify_scores,
)


def normals():
    rng = np.random.default_rng(42)
    latent = rng.normal(size=200)
    return np.column_stack([latent, latent + rng.normal(0, 0.02, size=200)])


def test_isolation_score_orientation_and_reproducibility():
    X = normals()
    a = IsolationForestScorer(n_estimators=40)
    b = IsolationForestScorer(n_estimators=40)
    with pytest.raises(RuntimeError):
        a.score(X)
    a.train(X)
    b.train(X)
    query = np.array([[0., 0.], [15., -15.]])
    scores = a.score(query)
    np.testing.assert_allclose(scores, -a.model.score_samples(query))
    np.testing.assert_allclose(scores, b.score(query))
    assert scores[1] > scores[0]


def test_pca_scores_orthogonal_not_all_extremes():
    X = normals()
    scorer = PCAReconstructionScorer(n_components=1)
    with pytest.raises(RuntimeError):
        scorer.score(X)
    scorer.train(X)
    scores = scorer.score([[0., 0.], [5., -5.], [5., 5.]])
    assert (scores >= 0).all()
    assert scores[1] > 100*scores[2]


def test_calibration_threshold_and_ties():
    normal = np.arange(20.)
    threshold = normal_threshold(normal, 0.1)
    assert classify_scores(normal, threshold).mean() <= 0.1
    np.testing.assert_array_equal(classify_scores([threshold, threshold+1], threshold),
                                  [False, True])
    for invalid in ([], [np.nan], [[1., 2.]]):
        with pytest.raises(ValueError):
            normal_threshold(invalid)
    with pytest.raises(ValueError):
        normal_threshold(normal, 0)
