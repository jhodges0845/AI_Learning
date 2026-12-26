"""Small Gaussian forward diffusion and learned epsilon reverse DDPM (CPU Autograd)."""

import numpy as np
import autograd.numpy as anp
from autograd import grad
from .optimizers import Optimizer
from .gan import initialize_mlp, forward


class Schedule:
    """Arrays indexed by t=0..T. t=0 is exactly clean, alpha_bar[0]=1."""
    def __init__(self, steps=50, beta_start=.0005, beta_end=.18):
        if not isinstance(steps,int) or steps<2 or not 0<beta_start<=beta_end<1:
            raise ValueError("Require at least two steps and 0<beta_start<=beta_end<1.")
        self.steps=steps
        self.beta=np.r_[0.,np.linspace(beta_start,beta_end,steps)]
        self.alpha=1-self.beta
        self.alpha_bar=np.cumprod(self.alpha)
        self.posterior_variance=np.r_[0.,self.beta[1:]*(1-self.alpha_bar[:-1])/(1-self.alpha_bar[1:])]


def _timesteps(t, schedule, count, clean_allowed=False):
    a=np.asarray(t)
    if not np.issubdtype(a.dtype,np.integer):
        raise ValueError("Timesteps must be integers.")
    if a.ndim==0:
        a=np.full(count,a,dtype=int)
    if a.shape!=(count,) or (a<(0 if clean_allowed else 1)).any() or (a>schedule.steps).any():
        raise ValueError("Timesteps outside schedule.")
    return a


def forward_noisy(X,t,noise,schedule):
    if X.ndim!=2 or X.shape!=noise.shape:
        raise ValueError("Require matching clean and noise matrices.")
    t=_timesteps(t,schedule,len(X),clean_allowed=True)
    abar=schedule.alpha_bar[t,None]
    return np.sqrt(abar)*X+np.sqrt(1-abar)*noise


def time_features(X,t,schedule):
    """Separate scalar time conditioning from noisy positions."""
    t=_timesteps(t,schedule,len(X))
    u=t/schedule.steps
    return np.column_stack([X,u,np.sin(np.pi*u),np.cos(np.pi*u)])


def initialize_denoiser(seed=42,hidden=32,features=2):
    return initialize_mlp(features+3,hidden,features,np.random.default_rng(seed))


def epsilon_loss(params,features,noise):
    return anp.mean((forward(features,params,anp)-noise)**2)


_loss_grad=grad(epsilon_loss)


def noise_batch(X,schedule,rng):
    t=rng.integers(1,schedule.steps+1,size=len(X))
    noise=rng.normal(size=X.shape)
    noisy=forward_noisy(X,t,noise,schedule)
    return noisy,t,noise


def train_denoiser(X,schedule,initial,rate=.01,steps=1000,batch=64,seed=26):
    if X.ndim!=2 or not len(X) or not np.isfinite(X).all() or steps<1 or batch<1:
        raise ValueError("Require finite nonempty data and positive budget.")
    rng=np.random.default_rng(seed)
    p={k:v.copy() for k,v in initial.items()}
    opt=Optimizer("adam",rate)
    noisy,t,target=noise_batch(X,schedule,np.random.default_rng(seed+1))
    monitor=time_features(noisy,t,schedule)
    history=[(0,float(epsilon_loss(p,monitor,target)))]
    for step in range(1,steps+1):
        inputs=X[rng.choice(len(X),min(len(X),batch),replace=False)]
        noisy,t,eps=noise_batch(inputs,schedule,rng)
        p=opt.step(p,_loss_grad(p,time_features(noisy,t,schedule),eps))
        if step%50==0 or step==steps:
            history.append((step,float(epsilon_loss(p,monitor,target))))
    return p,np.array(history)


def reverse_mean(X,t,epsilon,schedule):
    """DDPM p_theta(x_{t-1}|x_t) mean using predicted standard noise."""
    t=_timesteps(t,schedule,len(X))
    if X.ndim!=2 or X.shape!=epsilon.shape:
        raise ValueError("Require matching observation and epsilon matrices.")
    return (X-schedule.beta[t,None]/np.sqrt(1-schedule.alpha_bar[t,None])*epsilon)/np.sqrt(schedule.alpha[t,None])


def reverse_step(X,t,epsilon,noise,schedule):
    t=_timesteps(t,schedule,len(X))
    if X.shape!=noise.shape:
        raise ValueError("Reverse noise shape must match.")
    # Posterior variance is zero at t=1, so no noise in final step.
    return reverse_mean(X,t,epsilon,schedule)+np.sqrt(schedule.posterior_variance[t,None])*noise


def sample_ddpm(params,schedule,count,seed=82):
    """Start at approximate N(0,I); learn mean, use fixed posterior variance."""
    if count<1:
        raise ValueError("Require positive sample count.")
    rng=np.random.default_rng(seed)
    X=rng.normal(size=(count,params["b1"].size))
    for t in range(schedule.steps,0,-1):
        eps=forward(time_features(X,t,schedule),params)
        noise=rng.normal(size=X.shape) if t>1 else np.zeros_like(X)
        X=reverse_step(X,t,eps,noise,schedule)
    return X


def linear_noise_fit(X,schedule,seed=33,repeats=8):
    """Least-squares fixed linear predictor with time interaction, train only."""
    clean=np.tile(X,(repeats,1))
    noisy,t,noise=noise_batch(clean,schedule,np.random.default_rng(seed))
    return np.linalg.lstsq(linear_features(noisy,t,schedule),noise,rcond=None)[0]


def linear_features(X,t,schedule):
    t=_timesteps(t,schedule,len(X))
    u=t[:,None]/schedule.steps
    return np.column_stack([np.ones(len(X)),X,u,X*u])
