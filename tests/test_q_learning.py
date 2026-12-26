import numpy as np
from reinforcement_learning.q_learning import GridMDP,bellman_q,value_iteration,q_update,train_q,evaluate_policy


def test_transition_slip_blocking_and_terminal():
    env=GridMDP(slip=.2)
    p={nxt:prob for prob,nxt,_,_ in env.transition((4,0),1)}
    assert np.isclose(sum(p.values()),1)
    assert np.isclose(p[(4,1)],.8) and np.isclose(p[(3,0)],.1) and np.isclose(p[(4,0)],.1)
    assert env.transition(env.goal,1)==[(1.,env.goal,0.,True)]
    terminal=[x for x in env.transition((0,4),1) if x[3]]
    assert terminal==[(.8,env.goal,1.,True)]


def test_bellman_convergence_and_update_semantics():
    env=GridMDP()
    V,Q=value_iteration(env)
    assert np.max(np.abs(bellman_q(env,V).max(axis=1)-V))<1e-10
    assert Q[env.ids[env.goal]].tolist()==[0.]*4
    assert np.isclose(q_update(0,1,7,True,.5,.9),.5)
    # A time limit reached on a nonterminal move still bootstraps.
    assert np.isclose(q_update(0,1,7,False,.5,.9),3.65)


def test_training_replay_and_frozen_policy():
    env=GridMDP()
    a,h=train_q(env,episodes=250,seed=7)
    b,h2=train_q(env,episodes=250,seed=7)
    assert np.array_equal(a,b) and np.array_equal(h,h2)
    before=a.copy()
    R=evaluate_policy(env,a,seed=8,episodes=30)
    assert np.array_equal(a,before)
    assert np.array_equal(R,evaluate_policy(env,a,seed=8,episodes=30))
    assert R[:,3].mean()>.8
    short=evaluate_policy(env,a,seed=8,episodes=5,limit=1)
    assert np.all(short[:,2]==1) and not short[:,3].any()
