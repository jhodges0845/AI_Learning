"""Original geometric image-caption pairs and learned shared contrastive embeddings."""

import itertools
import numpy as np
import autograd.numpy as anp
from autograd import grad
from .optimizers import Optimizer

COLORS={"red":(1.,.10,.10),"blue":(.10,.20,1.),"green":(.10,1.,.15),"yellow":(1.,.90,.10)}
SHAPES=("square","circle","diamond","cross")
POSITIONS=("left","center","right")


def semantic_splits(seed=71):
    """Whole color-shape-position combinations, disjoint before rendering."""
    rng=np.random.default_rng(seed)
    c,s,p=(rng.permutation(n) for n in (len(COLORS),len(SHAPES),len(POSITIONS)))
    split=[[],[],[]]
    for i,j,k in itertools.product(range(4),range(4),range(3)):
        fold=(i+j+k)%4
        group=1 if fold==0 else 2 if fold==1 else 0
        split[group].append((list(COLORS)[c[i]],SHAPES[s[j]],POSITIONS[p[k]]))
    return tuple(split)


def caption(semantic):
    color,shape,position=semantic
    return f"a {color} {shape} at {position}"


def render(semantic,seed,size=32):
    """Original geometric fixture; no label text or metadata embedded in pixels."""
    color,shape,position=semantic
    rng=np.random.default_rng(seed)
    gy,gx=np.mgrid[:size,:size]
    cx=(.23+.27*POSITIONS.index(position))*size+rng.uniform(-.8,.8)
    cy=.5*size+rng.uniform(-1.6,1.6)
    r=rng.uniform(4.8,6.2)*size/32
    x,y=np.abs(gx-cx)/r,np.abs(gy-cy)/r
    if shape=="square": mask=(x<=1)&(y<=1)
    elif shape=="circle": mask=x*x+y*y<=1
    elif shape=="diamond": mask=x+y<=1
    elif shape=="cross": mask=((x<=.38)&(y<=1))|((y<=.38)&(x<=1))
    else: raise ValueError("Unknown shape.")
    image=rng.uniform(0,.025,(size,size,3))
    image[mask]=np.asarray(COLORS[color])*rng.uniform(.7,.98)
    return image


def render_cohort(semantics,per_group,seed):
    rng=np.random.default_rng(seed)
    images=[]; ids=[]
    for i,group in enumerate(semantics):
        for _ in range(per_group):
            images.append(render(group,int(rng.integers(0,2**62))))
            ids.append(i)
    return np.array(images),np.array(ids),[caption(s) for s in semantics]


def image_features(image):
    """Fixed interpretable pixel descriptors; trainable encoder takes these, not labels."""
    mask=np.max(image,axis=-1)>.15
    if not mask.any():
        raise ValueError("Expected nonempty foreground.")
    ys,xs=np.where(mask)
    color=image[mask].mean(axis=0)
    color=color/color.sum()
    crop=mask[ys.min():ys.max()+1,xs.min():xs.max()+1]
    # Shape occupancy normalized to bounding box (scale/translation robustness).
    ix=np.minimum(((np.arange(8)+.5)*crop.shape[1]/8).astype(int),crop.shape[1]-1)
    iy=np.minimum(((np.arange(8)+.5)*crop.shape[0]/8).astype(int),crop.shape[0]-1)
    occupancy=crop[np.ix_(iy,ix)].ravel().astype(float)
    return np.r_[color,xs.mean()/image.shape[1],ys.mean()/image.shape[0],crop.mean(),occupancy]


class CaptionVocabulary:
    def __init__(self,train):
        self.tokens=sorted({w for text in train for w in text.split()})
        self.ids={w:i for i,w in enumerate(self.tokens)}

    def encode(self,texts):
        X=np.zeros((len(texts),len(self.tokens)))
        for i,text in enumerate(texts):
            for word in text.split():
                if word in self.ids: X[i,self.ids[word]]+=1
        return X


def normalize(X,xp=np):
    return X/xp.sqrt(xp.sum(X*X,axis=-1,keepdims=True)+1e-12)


def initialize_encoders(image_dim,text_dim,width=16,seed=42):
    rng=np.random.default_rng(seed)
    return {"Wi":rng.normal(0,1/np.sqrt(image_dim),(image_dim,width)),
            "Wt":rng.normal(0,1/np.sqrt(text_dim),(text_dim,width)),
            "bi":np.zeros(width),"bt":np.zeros(width)}


def shared_embeddings(p,X,T,xp=np):
    return normalize(xp.matmul(X,p["Wi"])+p["bi"],xp),normalize(xp.matmul(T,p["Wt"])+p["bt"],xp)


def contrastive_loss(p,X,T,temperature=.12):
    """Symmetric in-batch InfoNCE; diagonal positives, batch has unique semantics."""
    if len(X)!=len(T) or len(X)<2 or not np.isfinite(temperature) or temperature<=0:
        raise ValueError("Require paired equal batches and positive temperature.")
    I,C=shared_embeddings(p,X,T,anp)
    logits=anp.matmul(I,C.T)/temperature
    def cross_entropy(L):
        shifted=L-anp.max(L,axis=1,keepdims=True)
        return anp.mean(anp.log(anp.sum(anp.exp(shifted),axis=1))-anp.diag(shifted))
    return .5*(cross_entropy(logits)+cross_entropy(logits.T))


_grad=grad(contrastive_loss)


def train_encoders(X,groups,T,initial,rate=.01,steps=500,seed=23):
    """One render per semantic group in every batch; never treat same-caption images as negatives."""
    if len(X)!=len(groups) or set(groups)!=set(range(len(T))) or steps<1:
        raise ValueError("Require aligned renders and complete caption groups.")
    p={k:v.copy() for k,v in initial.items()}
    rng=np.random.default_rng(seed)
    opt=Optimizer("adam",rate)
    rows=[np.flatnonzero(groups==i) for i in range(len(T))]
    history=[]
    for step in range(1,steps+1):
        batch=np.array([rng.choice(r) for r in rows])
        p=opt.step(p,_grad(p,X[batch],T))
        if step%25==0 or step==steps:
            history.append((step,float(contrastive_loss(p,X[batch],T))))
    return p,np.asarray(history)


def retrieval_metrics(scores,groups,k=3):
    """Image->text one positive; text->image all renders of that semantic group positive."""
    scores,groups=np.asarray(scores),np.asarray(groups)
    n,m=scores.shape
    if n!=len(groups) or set(groups)!=set(range(m)) or not 1<=k<=m or k>n:
        raise ValueError("Require aligned nonempty group scores and valid k.")
    image_order=np.argsort(-scores,axis=1,kind="stable")
    text_order=np.argsort(-scores.T,axis=1,kind="stable")
    image_hits=image_order==groups[:,None]
    text_hits=groups[text_order]==np.arange(m)[:,None]
    # Macro over source semantics so additional copies never increase group weight.
    def macro(hits,limit):
        return float(np.mean([hits[groups==g,:limit].any(axis=1).mean() for g in range(m)]))
    return {"i2t_r1":macro(image_hits,1),"i2t_rk":macro(image_hits,k),
            "t2i_r1":float(text_hits[:,:1].any(axis=1).mean()),
            "t2i_rk":float(text_hits[:,:k].any(axis=1).mean())}


def ridge_text_fit(X,groups,T,penalty=1.):
    """Train-only image-to-caption token regression and normalized cosine baseline."""
    A=np.column_stack([X,np.ones(len(X))])
    reg=penalty*np.eye(A.shape[1]);reg[-1,-1]=0
    return np.linalg.solve(A.T@A+reg,A.T@T[groups])


def ridge_scores(X,T,coef):
    A=np.column_stack([X,np.ones(len(X))])
    return normalize(A@coef)@normalize(T).T
