import numpy as np
import pytest
from autograd import grad
from neural_networks.diffusion import (
    Schedule, forward_noisy, reverse_mean, reverse_step, time_features,
    initialize_denoiser, epsilon_loss, train_denoiser, sample_ddpm, noise_batch,
    linear_noise_fit, linear_features)


def test_forward_schedule_and_moments():
    schedule=Schedule(10,.001,.1)
    assert schedule.alpha_bar[0]==1. and schedule.posterior_variance[1]==0.
    assert np.all(np.diff(schedule.alpha_bar)<0)
    X=np.full((20000,2),2.)
    eps=np.random.default_rng(2).normal(size=X.shape)
    assert np.array_equal(forward_noisy(X,0,eps,schedule),X)
    for t in (1,10):
        result=forward_noisy(X,t,eps,schedule)
        a=schedule.alpha_bar[t]
        assert np.allclose(result.mean(axis=0),2*np.sqrt(a),atol=.02)
        assert np.allclose(result.var(axis=0),1-a,atol=.015)
    with pytest.raises(ValueError): forward_noisy(X,11,eps,schedule)


def test_reverse_mean_matches_true_posterior_and_endpoint():
    s=Schedule(10,.001,.1)
    X0=np.array([[.2,1.],[-.1,.8]])
    eps=np.array([[.5,-.3],[.7,1.]])
    for t in (1,5,10):
        Xt=forward_noisy(X0,t,eps,s)
        a,ab,prev,b=s.alpha[t],s.alpha_bar[t],s.alpha_bar[t-1],s.beta[t]
        true_mean=np.sqrt(prev)*b/(1-ab)*X0+np.sqrt(a)*(1-prev)/(1-ab)*Xt
        assert np.allclose(reverse_mean(Xt,t,eps,s),true_mean)
        actual=reverse_step(Xt,t,eps,np.ones_like(eps),s)
        assert np.allclose(actual,true_mean+np.sqrt(b*(1-prev)/(1-ab)))
        if t==1:
            assert np.allclose(actual,X0)
            assert np.allclose(reverse_step(Xt,t,eps,-np.ones_like(eps),s),X0)


def test_gradient_training_and_replay():
    s=Schedule(10)
    X=np.random.default_rng(3).normal(size=(32,2))
    p=initialize_denoiser(hidden=4)
    noisy,t,eps=noise_batch(X,s,np.random.default_rng(4))
    F=time_features(noisy,t,s)
    g=grad(epsilon_loss)(p,F,eps)
    for k,v in p.items():
        for idx in np.ndindex(v.shape):
            plus,minus=({name:a.copy() for name,a in p.items()} for _ in range(2))
            plus[k][idx]+=1e-5
            minus[k][idx]-=1e-5
            expected=(epsilon_loss(plus,F,eps)-epsilon_loss(minus,F,eps))/2e-5
            assert np.isclose(g[k][idx],expected,atol=1e-6,rtol=1e-4)
    a,h=train_denoiser(X,s,p,steps=50)
    b,h2=train_denoiser(X,s,p,steps=50)
    assert h[-1,1]<h[0,1] and np.array_equal(h,h2)
    assert any(not np.array_equal(a[k],p[k]) for k in p)
    assert np.array_equal(sample_ddpm(a,s,10),sample_ddpm(b,s,10))
    assert np.isfinite(sample_ddpm(a,s,10)).all()
    coef=linear_noise_fit(X,s)
    assert (linear_features(noisy,t,s)@coef).shape==eps.shape
