import numpy as np
from autograd import grad
from neural_networks.vision_language import (
    semantic_splits, render_cohort, image_features, CaptionVocabulary,
    initialize_encoders, shared_embeddings, contrastive_loss, train_encoders,
    retrieval_metrics, ridge_text_fit, ridge_scores)


def test_semantic_split_and_train_vocab():
    train,dev,test=semantic_splits()
    assert tuple(map(len,(train,dev,test)))==(24,12,12)
    assert not (set(train)&set(dev) or set(train)&set(test) or set(dev)&set(test))
    images,ids,text=render_cohort(train,2,10)
    assert images.shape==(48,32,32,3) and np.array_equal(ids,np.repeat(np.arange(24),2))
    assert np.array_equal(images,render_cohort(train,2,10)[0])
    vocab=CaptionVocabulary(text)
    assert vocab.encode(["unseenword"]).sum()==0
    X=np.array([image_features(im) for im in images])
    assert np.isfinite(X).all()
    assert np.allclose(X[:,:3].sum(axis=1),1.)


def test_contrastive_gradient_permutation_and_alignment():
    rng=np.random.default_rng(2)
    X,T=rng.normal(size=(3,3)),rng.normal(size=(3,4))
    p=initialize_encoders(3,4,width=2)
    g=grad(contrastive_loss)(p,X,T)
    assert np.isclose(contrastive_loss(p,X,T),contrastive_loss(p,X[[2,0,1]],T[[2,0,1]]))
    for k,v in p.items():
        for idx in np.ndindex(v.shape):
            plus,minus=({name:a.copy() for name,a in p.items()} for _ in range(2))
            plus[k][idx]+=1e-5
            minus[k][idx]-=1e-5
            num=(contrastive_loss(plus,X,T)-contrastive_loss(minus,X,T))/2e-5
            assert np.isclose(g[k][idx],num,atol=1e-5,rtol=1e-4)
    I,C=shared_embeddings(p,X,T)
    assert np.allclose(np.linalg.norm(I,axis=1),1.)
    assert np.allclose(np.linalg.norm(C,axis=1),1.)


def test_training_replay_multi_positive_recall_and_ridge():
    X=np.repeat(np.eye(3),2,axis=0)
    groups=np.repeat(np.arange(3),2)
    T=np.eye(3)
    initial=initialize_encoders(3,3)
    a,h=train_encoders(X,groups,T,initial,steps=50)
    b,h2=train_encoders(X,groups,T,initial,steps=50)
    assert np.array_equal(h,h2) and h[-1,1]<h[0,1]
    assert all(np.array_equal(a[k],b[k]) for k in a)
    assert all(not np.array_equal(a[k],initial[k]) for k in ("Wi","Wt"))
    result=retrieval_metrics(np.repeat(np.eye(3),2,axis=0),groups,k=2)
    assert all(x==1. for x in result.values())
    assert retrieval_metrics(ridge_scores(X,T,ridge_text_fit(X,groups,T)),groups)["i2t_r1"]==1.
