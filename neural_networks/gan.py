"""Tiny alternating logistic GAN; optional CPU HIPS Autograd."""

import numpy as np
import autograd.numpy as anp
from autograd import grad

from .optimizers import Optimizer


def initialize_mlp(inputs, hidden, outputs, rng):
    return {"W0":rng.normal(0., np.sqrt(2/(inputs+hidden)), (inputs,hidden)),
            "b0":np.zeros(hidden),
            "W1":rng.normal(0., np.sqrt(2/(hidden+outputs)), (hidden,outputs)),
            "b1":np.zeros(outputs)}


def initialize_gan(seed=42, latent=2, hidden=16, features=2):
    rng = np.random.default_rng(seed)
    return (initialize_mlp(latent, hidden, features, rng),
            initialize_mlp(features, hidden, 1, rng))


def forward(X, params, xp=np):
    h = xp.tanh(xp.matmul(X, params["W0"])+params["b0"])
    return xp.matmul(h, params["W1"])+params["b1"]


def discriminator_loss(D, real, fake):
    """Stable BCE from logits: real=1, fake=0; equal cohort weight."""
    real_logits = forward(real, D, anp)
    fake_logits = forward(fake, D, anp)
    return .5*(anp.mean(anp.logaddexp(0., -real_logits))+
               anp.mean(anp.logaddexp(0., fake_logits)))


def generator_loss(G, D, z):
    """Non-saturating G objective: fake should look real to fixed D."""
    fake = forward(z, G, anp)
    return anp.mean(anp.logaddexp(0., -forward(fake, D, anp)))


_d_grad = grad(discriminator_loss)
_g_grad = grad(generator_loss)


def discriminator_step(G, D, real, z, optimizer):
    # Fake is materialized with ordinary NumPy, independent of D gradients.
    fake = forward(z, G)
    return optimizer.step(D, _d_grad(D, real, fake))


def generator_step(G, D, z, optimizer):
    # Autograd differentiates only argument 0, preserving derivative through D
    # with respect to its inputs, not updating any D parameter.
    return optimizer.step(G, _g_grad(G, D, z))


def train_gan(X, initial, rate=.01, steps=600, batch=32, seed=27):
    if X.ndim != 2 or not len(X) or not np.isfinite(X).all() or steps < 1 or batch < 1:
        raise ValueError("Require finite nonempty matrix and positive budget.")
    G, D = ({k:v.copy() for k,v in p.items()} for p in initial)
    go, do = Optimizer("adam", rate), Optimizer("adam", rate)
    rng = np.random.default_rng(seed)
    latent = G["W0"].shape[0]
    monitor_z = np.random.default_rng(seed+1).normal(size=(len(X),latent))
    history = []
    for step in range(1,steps+1):
        real = X[rng.choice(len(X), min(len(X),batch), replace=False)]
        D = discriminator_step(G,D,real,rng.normal(size=(len(real),latent)),do)
        G = generator_step(G,D,rng.normal(size=(len(real),latent)),go)
        if step%25 == 0 or step==steps:
            fake = forward(monitor_z,G)
            history.append((step,float(discriminator_loss(D,X,fake)),
                            float(generator_loss(G,D,monitor_z))))
    return G,D,np.asarray(history)


def generate(G, count, seed=82):
    if count<1:
        raise ValueError("Positive sample count required.")
    z = np.random.default_rng(seed).normal(size=(count,G["W0"].shape[0]))
    return forward(z,G)


def rbf_mmd2(X,Y,bandwidth=.5):
    """Biased squared MMD (includes diagonal); same fixed kernel for comparisons."""
    if X.ndim != 2 or Y.ndim != 2 or X.shape[1]!=Y.shape[1] or not len(X) or not len(Y):
        raise ValueError("Nonempty matrices with matched feature counts required.")
    if not np.isfinite(bandwidth) or bandwidth<=0:
        raise ValueError("Bandwidth must be positive.")
    def kernel(A,B):
        d = np.sum((A[:,None,:]-B[None,:,:])**2,axis=-1)
        return np.exp(-d/(2*bandwidth**2))
    return float(kernel(X,X).mean()+kernel(Y,Y).mean()-2*kernel(X,Y).mean())


def mode_diagnostics(points, centers, minimum_fraction=.05):
    """Nearest-mode assignments plus distance; assignments alone hide off-mode points."""
    d = np.linalg.norm(points[:,None,:]-centers[None,:,:],axis=-1)
    fractions = np.bincount(d.argmin(axis=1),minlength=len(centers))/len(points)
    return {"fractions":fractions.tolist(),"covered":int(np.sum(fractions>=minimum_fraction)),
            "mean_distance":float(d.min(axis=1).mean())}
