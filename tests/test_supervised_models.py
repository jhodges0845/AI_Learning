"""Regression and classification lifecycle and behavior checks."""

import unittest

import numpy as np
from sklearn.datasets import make_moons

from supervised.regression.linear_regression import LinearRegressionModel
from supervised.regression.polynomial_regression import PolynomialRegressionModel
from supervised.classification.logistic_regression import LogisticRegressionModel
from supervised.classification.decision_tree import DecisionTreeModel


class PolynomialTests(unittest.TestCase):
    def test_reproducible_data(self):
        model = PolynomialRegressionModel()
        a, b = model.generate_data()
        c, d = model.generate_data()
        np.testing.assert_array_equal(a, c)
        np.testing.assert_array_equal(b, d)

    def test_exact_quadratic_and_coefficients(self):
        model = PolynomialRegressionModel()
        X, y = model.generate_data(noise=0)
        model.train(X, y)
        np.testing.assert_allclose(model.predict(X), y, atol=1e-10)
        np.testing.assert_allclose(model.coef_, [2, 3], atol=1e-10)
        self.assertAlmostEqual(model.intercept_, 1)

    def test_beats_linear_on_held_out_curved_data(self):
        model = PolynomialRegressionModel()
        X, y = model.generate_data(n_samples=300)
        X_train, X_test, y_train, y_test = model.split(X, y)
        linear = LinearRegressionModel()
        for candidate in (model, linear):
            candidate.train(X_train, y_train)
        self.assertLess(model.evaluate(X_test, y_test)["rmse"],
                        linear.evaluate(X_test, y_test)["rmse"])

    def test_untrained_and_invalid_degree(self):
        with self.assertRaises(ValueError):
            PolynomialRegressionModel(0)
        with self.assertRaises(RuntimeError):
            PolynomialRegressionModel().predict(np.array([[1]]))


class ClassificationTests(unittest.TestCase):
    def test_lifecycle_and_probabilities(self):
        for model in (LogisticRegressionModel(), DecisionTreeModel(max_depth=4)):
            with self.subTest(model=type(model).__name__):
                X, y = model.generate_data(n_samples=300)
                X_train, X_test, y_train, y_test = model.split(X, y)
                with self.assertRaises(RuntimeError):
                    model.predict_proba(X_test)
                with self.assertRaises(RuntimeError):
                    model.evaluate(X_test, y_test)
                self.assertAlmostEqual(y_train.mean(), y_test.mean(), delta=0.03)
                model.train(X_train, y_train)
                p = model.predict_proba(X_test)
                self.assertEqual(p.shape, (len(X_test), 2))
                np.testing.assert_allclose(p.sum(axis=1), 1)
                np.testing.assert_array_equal(
                    model.classes_[p.argmax(axis=1)], model.predict(X_test)
                )
                results = model.evaluate(X_test, y_test)
                self.assertEqual(set(results), {
                    "accuracy", "precision_macro", "recall_macro", "f1_macro"
                })
                self.assertGreater(results["accuracy"], 0.75)
                self.assertTrue(all(0 <= value <= 1 for value in results.values()))

    def test_logistic_scaler_uses_training_data_only(self):
        model = LogisticRegressionModel()
        X, y = model.generate_data()
        X_train, X_test, y_train, _ = model.split(X, y)
        model.train(X_train, y_train)
        scaler = model.model.named_steps["standardscaler"]
        np.testing.assert_allclose(scaler.mean_, X_train.mean(axis=0))
        self.assertFalse(np.allclose(scaler.mean_, X_test.mean(axis=0)))

    def test_tree_depth_and_nonlinear_data(self):
        X, y = make_moons(n_samples=400, noise=0.15, random_state=42)
        deep = DecisionTreeModel(max_depth=5)
        shallow = DecisionTreeModel(max_depth=1)
        X_train, X_test, y_train, y_test = deep.split(X, y)
        for model in (deep, shallow):
            model.train(X_train, y_train)
        self.assertLessEqual(deep.model.get_depth(), 5)
        self.assertGreater(deep.evaluate(X_test, y_test)["accuracy"],
                           shallow.evaluate(X_test, y_test)["accuracy"])


if __name__ == "__main__":
    unittest.main()
