import numpy as np
from reinforcement_learning.q_learning import GridMDP
from reinforcement_learning.policy_gradient import (
    action_probs,log_policy_gradient,returns_to_go,episode_gradient,rollout,
    train_reinforce,evaluate_reinforce)


def test_stable_softmax_and_score_gradient():
    logits=np.array([2.,-1.,.5])
    p=action_probs(logits)
    assert np.allclose(p,action_probs(logits+1000))
    for action in range(3):
        numerical=[]
        for i in range(3):
            step=np.zeros(3);step[i]=1e-5
            numerical.append((np.log(action_probs(logits+step)[action])-
                              np.log(action_probs(logits-step)[action]))/2e-5)
        assert np.allclose(log_policy_gradient(logits,action),numerical,atol=1e-8)
    # A fixed action-independent baseline has zero conditional expected score term.
    assert np.allclose(sum(p[a]*3.7*log_policy_gradient(logits,a) for a in range(3)),0)


def test_discounted_episode_gradient_and_finite_cutoff():
    logits=np.zeros((2,4))
    s=[0,1];a=[1,2];r=[-.04,1.]
    g,G=episode_gradient(logits,s,a,r,np.array([.2,.4]),.9)
    assert np.allclose(G,[.86,1.])
    assert np.allclose(g[0],(.86-.2)*log_policy_gradient(logits[0],1))
    assert np.allclose(g[1],.9*(1.-.4)*log_policy_gradient(logits[1],2))
    assert np.allclose(returns_to_go([-.04],.9),[-.04])
    env=GridMDP()
    _,_,r,terminal=rollout(env,np.zeros((len(env.states),4)),
                           np.random.default_rng(1),np.random.default_rng(2),1)
    assert not terminal and len(r)==1 and returns_to_go(r,.95)[0]==-.04


def test_replay_and_frozen_eval():
    env=GridMDP()
    a,h=train_reinforce(env,episodes=60,seed=5)
    b,h2=train_reinforce(env,episodes=60,seed=5)
    assert np.array_equal(a,b) and np.array_equal(h,h2)
    assert len(h)==60 and np.any(a!=0) and np.isfinite(a).all()
    before=a.copy()
    for greedy in (False,True):
        x=evaluate_reinforce(env,a,seed=6,episodes=10,greedy=greedy)
        assert np.array_equal(x,evaluate_reinforce(env,a,seed=6,episodes=10,greedy=greedy))
        assert np.array_equal(a,before)
