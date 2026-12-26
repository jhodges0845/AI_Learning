import numpy as np
import pytest

from neural_networks.perceptron import PerceptronModel


def test_one_update_from_zero_and_tie_rule():
    model = PerceptronModel(learning_rate=0.5, max_epochs=1, shuffle=False)
    with pytest.raises(RuntimeError):
        model.predict([[2., -1.]])
    model.train([[2., -1.]], [0])
    np.testing.assert_allclose(model.weights_, [-1., 0.5])
    assert model.bias_ == -0.5
    assert model.mistakes_ == [1]
    assert model.decision_function([[0., 1.]])[0] == 0
    assert model.predict([[0., 1.]])[0] == 1


@pytest.mark.parametrize("y", [[0, 0, 0, 1], [0, 1, 1, 1]])
def test_separable_truth_tables(y):
    X = [[0., 0.], [0., 1.], [1., 0.], [1., 1.]]
    model = PerceptronModel(max_epochs=100, random_state=42)
    model.train(X, y)
    assert model.converged_
    assert model.mistakes_[-1] == 0
    np.testing.assert_array_equal(model.predict(X), y)


def test_xor_bounded_and_seeded():
    X = [[0., 0.], [0., 1.], [1., 0.], [1., 1.]]
    y = [0, 1, 1, 0]
    a = PerceptronModel(max_epochs=30)
    b = PerceptronModel(max_epochs=30)
    a.train(X, y)
    b.train(X, y)
    assert not a.converged_
    assert len(a.mistakes_) == 30
    assert a.mistakes_ == b.mistakes_
    np.testing.assert_allclose(a.weights_, b.weights_)
    assert a.bias_ == b.bias_
    assert not np.array_equal(a.predict(X), y)
