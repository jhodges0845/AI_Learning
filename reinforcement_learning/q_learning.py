"""Finite stochastic grid MDP, value iteration and tabular Q-learning."""

import numpy as np

# Row/column, north/east/south/west.
MOVES=((-1,0),(0,1),(1,0),(0,-1))


class GridMDP:
    """Original nonviolent route-planning task; no time limit in the MDP itself."""
    def __init__(self,slip=.20,gamma=.95):
        if not 0<=slip<=1 or not 0<=gamma<1:
            raise ValueError("Require probabilities and discounted gamma < 1.")
        self.rows,self.cols=5,6
        self.start=(4,0);self.goal=(0,5)
        self.walls={(1,1),(1,2),(2,2),(3,4),(1,4)}
        self.states=[(r,c) for r in range(self.rows) for c in range(self.cols)
                     if (r,c) not in self.walls]
        self.ids={s:i for i,s in enumerate(self.states)}
        self.slip,self.gamma=slip,gamma

    def transition(self,state,action):
        """List (probability,next state,reward,terminal), including blocked moves."""
        if state not in self.ids or action not in range(4):
            raise ValueError("Invalid state or action.")
        if state==self.goal:
            return [(1.,state,0.,True)]
        outcomes={}
        for a,p in [(action,1-self.slip),((action-1)%4,self.slip/2),((action+1)%4,self.slip/2)]:
            dr,dc=MOVES[a]
            nxt=(state[0]+dr,state[1]+dc)
            if nxt not in self.ids: nxt=state
            outcomes[nxt]=outcomes.get(nxt,0.)+p
        return [(p,nxt,1. if nxt==self.goal else -.04,nxt==self.goal)
                for nxt,p in outcomes.items() if p>0]

    def step(self,state,action,rng):
        transitions=self.transition(state,action)
        idx=rng.choice(len(transitions),p=[p for p,_,_,_ in transitions])
        _,nxt,reward,terminal=transitions[idx]
        return nxt,reward,terminal


def bellman_q(env,V):
    Q=np.zeros((len(env.states),4))
    for i,state in enumerate(env.states):
        for a in range(4):
            Q[i,a]=sum(p*(r+env.gamma*(0. if done else V[env.ids[nxt]]))
                       for p,nxt,r,done in env.transition(state,a))
    return Q


def value_iteration(env,tolerance=1e-11,max_iterations=10000):
    """Exact-model infinite-horizon discounted optimum to stated tolerance."""
    V=np.zeros(len(env.states))
    for _ in range(max_iterations):
        new=bellman_q(env,V).max(axis=1)
        if np.max(np.abs(new-V))<tolerance:
            return new,bellman_q(env,new)
        V=new
    raise RuntimeError("Value iteration did not converge.")


def q_update(old,reward,next_max,terminal,alpha,gamma):
    """Truncation is a sampling cutoff, not a terminal transition."""
    target=reward+(0. if terminal else gamma*next_max)
    return old+alpha*(target-old)


def greedy(Q,state,env):
    return int(np.argmax(Q[env.ids[state]]))


def train_q(env,episodes=1200,alpha=.2,seed=42,limit=60):
    if episodes<1 or limit<1 or not 0<alpha<=1:
        raise ValueError("Positive episode/step budget and 0<alpha<=1 required.")
    rng=np.random.default_rng(seed)
    Q=np.zeros((len(env.states),4))
    history=[]
    for episode in range(episodes):
        # Linear decay to 5% exploration; independent policy/environment RNGs.
        epsilon=max(.05,1.-episode/(.8*episodes))
        world=np.random.default_rng(int(rng.integers(0,2**62)))
        state=env.start
        total=0.;discounted=0.
        for t in range(limit):
            a=int(rng.integers(4)) if rng.random()<epsilon else greedy(Q,state,env)
            nxt,reward,terminal=env.step(state,a,world)
            i,j=env.ids[state],env.ids[nxt]
            Q[i,a]=q_update(Q[i,a],reward,Q[j].max(),terminal,alpha,env.gamma)
            total+=reward;discounted+=env.gamma**t*reward
            state=nxt
            if terminal: break
        history.append((total,discounted,t+1,int(terminal)))
    return Q,np.asarray(history)


def evaluate_policy(env,Q,seed,episodes=200,limit=60):
    """Frozen greedy Q or uniform random if Q is None; common world seed schedule."""
    if episodes<1 or limit<1:
        raise ValueError("Positive evaluation budget required.")
    rng=np.random.default_rng(seed)
    records=[]
    for _ in range(episodes):
        world=np.random.default_rng(int(rng.integers(0,2**62)))
        actions=np.random.default_rng(int(rng.integers(0,2**62)))
        state=env.start;total=0.;disc=0.
        for t in range(limit):
            a=int(actions.integers(4)) if Q is None else greedy(Q,state,env)
            state,reward,terminal=env.step(state,a,world)
            total+=reward;disc+=env.gamma**t*reward
            if terminal: break
        records.append((total,disc,t+1,int(terminal)))
    return np.asarray(records)


def summarize(records):
    return {"reward":float(records[:,0].mean()),"discounted":float(records[:,1].mean()),
            "steps":float(records[:,2].mean()),"success":float(records[:,3].mean()),
            "discounted_se":float(records[:,1].std(ddof=1)/np.sqrt(len(records))) if len(records)>1 else None,
            "successes":int(records[:,3].sum()),"episodes":len(records)}
