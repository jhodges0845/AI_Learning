import numpy as np

from neural_networks.backprop import BackpropModel
from neural_networks.optimizers import Optimizer, train_minibatches


def test_sgd_and_momentum_two_steps():
    p = {"w": np.array([1.])}
    g1, g2 = {"w": np.array([2.])}, {"w": np.array([-1.])}
    sgd = Optimizer("sgd", 0.1)
    first = sgd.step(p, g1)
    np.testing.assert_allclose(first["w"], [0.8])
    np.testing.assert_allclose(sgd.step(first, g2)["w"], [0.9])
    momentum = Optimizer("momentum", 0.1, beta1=0.5)
    first = momentum.step(p, g1)
    np.testing.assert_allclose(first["w"], [0.8])
    np.testing.assert_allclose(momentum.step(first, g2)["w"], [0.8])
    np.testing.assert_allclose(p["w"], [1.])


def test_adam_bias_correction_epsilon_and_reset():
    p = {"w": np.array([1.])}
    g1, g2 = {"w": np.array([2.])}, {"w": np.array([1.])}
    optimizer = Optimizer("adam", 0.1, beta1=0.5, beta2=0.5, epsilon=0.01)
    first = optimizer.step(p, g1)
    expected1 = 1-0.1*2/(2+0.01)
    np.testing.assert_allclose(first["w"], [expected1])
    # Raw moments at t=2: m=1, v=1.5. Bias correction denominator 0.75.
    expected2 = expected1-0.1*(1/0.75)/(np.sqrt(1.5/0.75)+0.01)
    np.testing.assert_allclose(optimizer.step(first, g2)["w"], [expected2])
    optimizer.reset()
    assert optimizer.t == 0
    np.testing.assert_allclose(optimizer.step(p, g1)["w"], first["w"])


def test_minibatch_replay_and_partial_batch():
    X = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.], [2., 2.]])
    y = np.array([0, 1, 1, 0, 0])
    initial = BackpropModel(hidden_units=3).initialize(2)
    original = {k: v.copy() for k, v in initial.items()}
    optimizer = Optimizer("adam", 0.05)
    a, first = train_minibatches(X, y, initial, optimizer, epochs=4, batch_size=2)
    assert optimizer.t == 12
    b, second = train_minibatches(X, y, initial, optimizer, epochs=4, batch_size=2)
    assert optimizer.t == 12
    np.testing.assert_allclose(first, second)
    for key in initial:
        np.testing.assert_allclose(a[key], b[key])
        np.testing.assert_allclose(initial[key], original[key])
