import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score

from supervised.regression.regularized_regression import (
    RegularizedRegressionModel, ridge_closed_form,
)


@pytest.fixture
def data():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(100, 8)) * np.arange(1, 9) + 5
    y = 7 + 3 * X[:, 0] - 2 * X[:, 1] + rng.normal(0, .1, len(X))
    return X, y


@pytest.mark.parametrize("penalty", ["ridge", "lasso", "elastic_net"])
def test_lifecycle_scaling_and_original_units(data, penalty):
    X, y = data
    model = RegularizedRegressionModel(penalty, alpha=.1)
    for accessor in (lambda: model.predict(X), lambda: model.coef_,
                     lambda: model.intercept_, lambda: model.standardized_coef_):
        with pytest.raises(RuntimeError, match="not been trained"):
            accessor()
    model.train(X[:80], y[:80])
    scaler = model.model.named_steps["standardscaler"]
    np.testing.assert_allclose(scaler.mean_, X[:80].mean(axis=0))
    np.testing.assert_allclose(model.predict(X[80:]),
                              X[80:] @ model.coef_ + model.intercept_)
    assert model.evaluate(X[80:], y[80:])["r2"] > .95


def test_cv_pipeline_clones_and_does_not_fit_original(data):
    X, y = data
    model = RegularizedRegressionModel("ridge")
    scores = cross_val_score(model.model, X, y, cv=5)
    assert (scores > .95).all()
    assert not hasattr(model.model.named_steps["standardscaler"], "mean_")
    assert not model.is_trained


def test_closed_form_matches_sklearn_on_collinear_data(data):
    X, y = data
    X = np.column_stack([X, X[:, 0], np.ones(len(X))])
    w, b = ridge_closed_form(X, y, 2.5)
    baseline = Ridge(alpha=2.5).fit(X, y)
    np.testing.assert_allclose(w, baseline.coef_, atol=1e-10)
    assert b == pytest.approx(baseline.intercept_)


def test_ridge_shrinkage_and_lasso_sparsity(data):
    X, y = data
    weak, strong = (RegularizedRegressionModel("ridge", a) for a in (.1, 1000))
    sparse = RegularizedRegressionModel("lasso", alpha=.5)
    for model in (weak, strong, sparse):
        model.train(X, y)
    assert np.linalg.norm(strong.standardized_coef_) < np.linalg.norm(weak.standardized_coef_)
    assert np.count_nonzero(sparse.standardized_coef_) == 2


@pytest.mark.parametrize("alpha", [0, -1, np.inf, np.nan, True, "1"])
def test_invalid_alpha(alpha):
    with pytest.raises(ValueError, match="alpha"):
        RegularizedRegressionModel(alpha=alpha)
    with pytest.raises(ValueError, match="alpha"):
        ridge_closed_form([[1], [2]], [1, 2], alpha)


@pytest.mark.parametrize("ratio", [0, 1, -1, np.nan, True])
def test_invalid_elastic_net_ratio(ratio):
    with pytest.raises(ValueError, match="l1_ratio"):
        RegularizedRegressionModel("elastic_net", l1_ratio=ratio)


def test_invalid_penalty_and_shape():
    with pytest.raises(ValueError, match="penalty"):
        RegularizedRegressionModel("other")
    with pytest.raises(ValueError, match="aligned"):
        ridge_closed_form([[1], [2]], [1], 1)
