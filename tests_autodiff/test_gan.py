import numpy as np
from autograd import grad
from neural_networks.gan import (
    initialize_gan, discriminator_loss, generator_loss, discriminator_step,
    generator_step, train_gan, generate, rbf_mmd2, mode_diagnostics, forward)
from neural_networks.optimizers import Optimizer


def test_stable_logistic_losses_and_gradient_checks():
    G,D = initialize_gan(hidden=3)
    real=np.array([[-1.,.5],[.7,.8]])
    z=np.array([[.4,-.2],[-.5,.7]])
    fake=forward(z,G)
    for params, loss in [(G,lambda p:generator_loss(p,D,z)),
                         (D,lambda p:discriminator_loss(p,real,fake))]:
        gradients=grad(loss)(params)
        for k,v in params.items():
            for idx in np.ndindex(v.shape):
                plus,minus=({k:a.copy() for k,a in params.items()} for _ in range(2))
                plus[k][idx]+=1e-5
                minus[k][idx]-=1e-5
                numerical=(loss(plus)-loss(minus))/2e-5
                assert np.isclose(gradients[k][idx], numerical, atol=1e-6, rtol=1e-4)
    D["b1"][:]=1000.
    assert np.isfinite(discriminator_loss(D,real,fake))
    D["b1"][:]=-1000.
    assert np.isfinite(generator_loss(G,D,z))


def test_alternating_steps_and_replay():
    G,D=initialize_gan()
    G0,D0=({k:v.copy() for k,v in p.items()} for p in (G,D))
    X=np.random.default_rng(5).normal(size=(32,2))
    z=X[:8]
    D1=discriminator_step(G,D,X[:8],z,Optimizer("adam",.01))
    assert all(np.array_equal(G[k],G0[k]) for k in G)
    assert any(not np.array_equal(D1[k],D[k]) for k in D)
    D1_copy={k:v.copy() for k,v in D1.items()}
    G1=generator_step(G,D1,z,Optimizer("adam",.01))
    assert all(np.array_equal(D1[k],D1_copy[k]) for k in D1)
    assert any(not np.array_equal(G1[k],G[k]) for k in G)
    assert all(np.array_equal(D[k],D0[k]) for k in D)
    a,b,h=train_gan(X,(G,D),steps=30)
    c,d,h2=train_gan(X,(G,D),steps=30)
    assert np.array_equal(h,h2) and np.isfinite(h).all()
    assert all(np.array_equal(a[k],c[k]) for k in a)
    assert all(np.array_equal(b[k],d[k]) for k in b)
    assert np.array_equal(generate(a,10),generate(a,10))


def test_mmd_and_mode_diagnostics():
    X=np.array([[0.,0.],[1.,1.]])
    Y=X+5
    assert abs(rbf_mmd2(X,X))<1e-12
    assert rbf_mmd2(X,Y)>.5
    assert np.isclose(rbf_mmd2(X,Y),rbf_mmd2(Y,X))
    assert mode_diagnostics(np.zeros((10,2)),X)=={
        "fractions":[1.,0.],"covered":1,"mean_distance":0.}
