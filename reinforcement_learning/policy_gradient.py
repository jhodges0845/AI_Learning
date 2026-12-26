"""Finite-horizon tabular softmax REINFORCE with an action-independent baseline."""

import numpy as np
from neural_networks.optimizers import Optimizer


def action_probs(logits):
    logits=np.asarray(logits,dtype=float)
    if logits.ndim!=1 or not len(logits) or not np.isfinite(logits).all():
        raise ValueError("Require finite nonempty logits.")
    x=logits-logits.max()
    p=np.exp(x)
    return p/p.sum()


def log_policy_gradient(logits,action):
    """Derivative of log pi(a|s) with respect to the state logits."""
    p=action_probs(logits)
    if action not in range(len(p)): raise ValueError("Invalid action.")
    result=-p
    result[action]+=1
    return result


def returns_to_go(rewards,gamma):
    """Finite-horizon undiscounted-to-time-t return, no tail beyond cutoff."""
    if not 0<=gamma<=1: raise ValueError("Invalid gamma.")
    result=np.zeros(len(rewards))
    running=0.
    for t in range(len(rewards)-1,-1,-1):
        running=rewards[t]+gamma*running
        result[t]=running
    return result


def episode_gradient(logits,states,actions,rewards,baseline,gamma):
    """Gradient of E[sum gamma^t r_t], using fixed previous-data state baseline."""
    if len(states)!=len(actions) or len(states)!=len(rewards) or len(baseline)!=len(logits):
        raise ValueError("Require aligned trajectory and baseline.")
    G=returns_to_go(rewards,gamma)
    gradient=np.zeros_like(logits)
    for t,(s,a) in enumerate(zip(states,actions)):
        gradient[s]+=gamma**t*(G[t]-baseline[s])*log_policy_gradient(logits[s],a)
    return gradient,G


def rollout(env,logits,world,actions,limit,greedy=False):
    if limit<1: raise ValueError("Positive limit required.")
    states=[];chosen=[];rewards=[]
    s=env.start
    for _ in range(limit):
        i=env.ids[s]
        p=action_probs(logits[i])
        a=int(p.argmax()) if greedy else int(actions.choice(len(p),p=p))
        nxt,r,terminal=env.step(s,a,world)
        states.append(i);chosen.append(a);rewards.append(r)
        s=nxt
        if terminal: break
    return np.array(states),np.array(chosen),np.array(rewards),terminal


def train_reinforce(env,episodes=1200,rate=.1,batch=6,seed=42,limit=60,use_baseline=True):
    """Batch gradients; baseline frozen before collecting each batch, updated afterward."""
    if episodes<1 or batch<1 or limit<1:
        raise ValueError("Positive episode/batch/step budgets required.")
    logits=np.zeros((len(env.states),4))
    total=np.zeros(len(env.states));counts=np.zeros(len(env.states))
    optimizer=Optimizer("adam",rate)
    rng=np.random.default_rng(seed)
    history=[]
    for start in range(0,episodes,batch):
        baseline=np.divide(total,counts,out=np.zeros_like(total),where=counts>0) if use_baseline else np.zeros_like(total)
        size=min(batch,episodes-start)
        gradient=np.zeros_like(logits)
        pending=[]
        for _ in range(size):
            world=np.random.default_rng(int(rng.integers(0,2**62)))
            actions=np.random.default_rng(int(rng.integers(0,2**62)))
            s,a,r,done=rollout(env,logits,world,actions,limit)
            g,G=episode_gradient(logits,s,a,r,baseline,env.gamma)
            gradient+=g
            pending.append((s,G))
            p=action_probs(logits[env.ids[env.start]])
            entropy=-np.sum(p*np.log(np.maximum(p,1e-300)))
            history.append((r.sum(),G[0],len(r),int(done),entropy))
        # Adam minimizes, so negate the policy objective gradient.
        logits=optimizer.step({"logits":logits},{"logits":-gradient/size})["logits"]
        for s,G in pending:
            np.add.at(total,s,G)
            np.add.at(counts,s,1)
    return logits,np.asarray(history)


def evaluate_reinforce(env,logits,seed,episodes=200,limit=60,greedy=False):
    """Same seed schedule as Q evaluation; no parameter or baseline updates."""
    if episodes<1: raise ValueError("Positive episode budget required.")
    rng=np.random.default_rng(seed)
    records=[]
    for _ in range(episodes):
        world=np.random.default_rng(int(rng.integers(0,2**62)))
        actions=np.random.default_rng(int(rng.integers(0,2**62)))
        _,_,r,terminal=rollout(env,logits,world,actions,limit,greedy)
        records.append((r.sum(),returns_to_go(r,env.gamma)[0],len(r),int(terminal)))
    return np.asarray(records)
