"""Non-musical synthetic diagnostic signals and fixed time-frequency embeddings."""

import numpy as np

LABELS=("rising sweep","falling sweep","stationary tone","noise burst")
SAMPLE_RATE=4096


def power_spectrogram(signal, sample_rate=SAMPLE_RATE, frame=256, hop=128):
    """One-sided Hann-windowed power; sum of bins = window-weighted mean square.

    Frames start at sample 0, and the last partial frame is zero-padded as needed.
    Frequencies are in Hz; frame times mark window centers, including padding.
    """
    signal=np.asarray(signal,dtype=float)
    if (signal.ndim!=1 or not len(signal) or not np.isfinite(signal).all()
            or not np.isfinite(sample_rate) or sample_rate<=0
            or not isinstance(frame,int) or frame<4
            or not isinstance(hop,int) or not 1<=hop<=frame):
        raise ValueError("Require finite 1-D signal, positive sample rate and valid frame/hop.")
    count=1+max(0,int(np.ceil((len(signal)-frame)/hop)))
    padded=np.pad(signal,(0,(count-1)*hop+frame-len(signal)))
    indices=hop*np.arange(count)[:,None]+np.arange(frame)
    window=np.hanning(frame)
    fft=np.fft.rfft(padded[indices]*window,axis=1)
    power=np.abs(fft)**2/(frame*np.sum(window**2))
    # Fold negative-frequency energy; DC and even-N Nyquist count once.
    power[:,1:-1 if frame%2==0 else None]*=2
    return np.fft.rfftfreq(frame,1/sample_rate), (hop*np.arange(count)+(frame-1)/2)/sample_rate, power.T


def generate_signal(label, seed, difficult=False, sample_rate=SAMPLE_RATE):
    """Exactly one original analytic signal, 1 second; no music or speech.

    Difficult cohort expands gain/noise/frequency ranges, fixed before training.
    """
    if label not in LABELS:
        raise ValueError("Unknown diagnostic class.")
    rng=np.random.default_rng(seed)
    t=np.arange(sample_rate)/sample_rate
    gain=rng.uniform(.2,1.4) if difficult else rng.uniform(.5,1.1)
    phase=rng.uniform(0,2*np.pi)
    low=rng.uniform(140,450) if difficult else rng.uniform(220,380)
    high=rng.uniform(900,1550) if difficult else rng.uniform(1000,1350)
    if label in LABELS[:2]:
        start,end=(low,high) if label==LABELS[0] else (high,low)
        clean=np.sin(2*np.pi*(start*t+.5*(end-start)*t*t)+phase)
    elif label==LABELS[2]:
        freq=rng.uniform(200,1500) if difficult else rng.uniform(350,1150)
        clean=np.sin(2*np.pi*freq*t+phase)
    else:
        center=rng.uniform(.36,.64)
        width=rng.uniform(.035,.14) if difficult else rng.uniform(.06,.11)
        clean=rng.normal(size=len(t))*np.exp(-.5*((t-center)/width)**2)
    noise=rng.uniform(.12,.42) if difficult else rng.uniform(.03,.18)
    return gain*(clean+noise*rng.normal(size=len(t)))


def signal_cohort(seed, per_class, difficult=False):
    """Independent recording IDs/seeds and labels; split before overlapping crops."""
    if per_class<1:
        raise ValueError("Require positive cohort size.")
    rng=np.random.default_rng(seed)
    ids=[]; labels=[]; signals=[]
    for label in LABELS:
        for _ in range(per_class):
            key=int(rng.integers(0,2**62))
            ids.append(key); labels.append(label)
            signals.append(generate_signal(label,key,difficult))
    if len(set(ids))!=len(ids):
        raise RuntimeError("Recording seed collision.")
    order=rng.permutation(len(ids))
    return np.array(ids)[order],np.array(labels)[order],np.array(signals)[order]


def embeddings(signal, sample_rate=SAMPLE_RATE):
    """Return time-only and time-frequency summaries (not learned embeddings)."""
    signal=np.asarray(signal)
    rms=np.sqrt(np.mean(signal**2))
    scale=max(float(rms),1e-12)
    x=signal/scale
    crossings=np.mean(x[1:]*x[:-1]<0)
    time=np.array([rms,np.mean(x),np.mean(np.abs(x)),np.mean(x**4),
                   np.max(np.abs(x)),crossings,np.mean(np.diff(x)**2)])
    f,t,p=power_spectrogram(signal,sample_rate)
    f=f/(sample_rate/2)
    energy=p.sum(axis=0)
    denom=np.maximum(energy,1e-20)
    weights=p/denom
    centroid=f@weights
    bandwidth=np.sqrt(np.sum((f[:,None]-centroid)**2*weights,axis=0))
    # Peak slope robustly captures direction of narrowband sweeps.
    peak=f[p.argmax(axis=0)]
    relative_energy=energy/max(float(energy.max()),1e-20)
    active=relative_energy>=.10
    if not active.any():
        active=np.ones_like(active)
    u=(t-t.mean())/max(float(t[-1]-t[0]),1e-12)
    def slope(v):
        uu=u[active]
        return float(np.dot(uu-uu.mean(),v[active]-v[active].mean())/
                     max(float(np.sum((uu-uu.mean())**2)),1e-20))
    spectral=np.array([centroid[active].mean(),centroid[active].std(),
                      bandwidth[active].mean(),peak[active].std(),slope(peak),
                      slope(centroid),active.mean(),np.mean(relative_energy),
                      np.max(weights[:,active],axis=0).mean()])
    return time,spectral


def crop_embeddings(ids, labels, signals):
    """Two overlapping .75 s crops per original 1 s recording."""
    if len(ids)!=len(labels) or len(ids)!=len(signals) or len(set(ids))!=len(ids):
        raise ValueError("Require unique aligned recording IDs.")
    time=[]; spectral=[]
    for signal in signals:
        for start in (0,SAMPLE_RATE//4):
            a,b=embeddings(signal[start:start+3*SAMPLE_RATE//4])
            time.append(a);spectral.append(b)
    return np.repeat(ids,2),np.repeat(labels,2),np.array(time),np.array(spectral)


def aggregate_probabilities(ids, labels, probabilities):
    """Mean crop probabilities by whole source recording, independent evaluation unit."""
    ids,labels,probabilities=np.asarray(ids),np.asarray(labels),np.asarray(probabilities)
    if len(ids)!=len(labels) or len(ids)!=len(probabilities) or probabilities.ndim!=2:
        raise ValueError("Require aligned IDs, labels and probability matrix.")
    unique=np.unique(ids)
    grouped=[]; truths=[]
    for key in unique:
        subset=ids==key
        if len(set(labels[subset]))!=1:
            raise ValueError("Recording labels disagree.")
        grouped.append(probabilities[subset].mean(axis=0))
        truths.append(labels[subset][0])
    return np.array(truths),np.array(grouped)
