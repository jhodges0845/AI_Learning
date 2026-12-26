import numpy as np
import pytest
from neural_networks.audio_features import (
    power_spectrogram, generate_signal, signal_cohort, crop_embeddings,
    aggregate_probabilities, embeddings, LABELS, SAMPLE_RATE)


def test_fft_bins_and_parseval_energy():
    n=256
    k=12
    x=np.sin(2*np.pi*k*np.arange(n)/n)
    f,t,P=power_spectrogram(x,sample_rate=4096,frame=n,hop=n//2)
    assert P.shape==(129,1)
    assert f[P[:,0].argmax()]==192.
    w=np.hanning(n)
    assert np.isclose(P.sum(),np.sum((x*w)**2)/np.sum(w*w))
    assert np.isclose(t[0],(n-1)/2/4096)
    for n in (31,32):
        x=np.random.default_rng(2).normal(size=n)
        w=np.hanning(n)
        _,_,P=power_spectrogram(x,frame=n,hop=n)
        assert np.isclose(P.sum(),np.sum((x*w)**2)/np.sum(w*w))


def test_padding_and_silence():
    _,_,p=power_spectrogram(np.ones(300),frame=256,hop=128)
    assert p.shape==(129,2)
    _,_,p=power_spectrogram(np.zeros(19))
    assert p.shape==(129,1) and not p.any()
    assert np.isfinite(np.concatenate(embeddings(np.zeros(200)))).all()
    with pytest.raises(ValueError): power_spectrogram(np.array([np.nan]))


def test_group_splits_replay_and_direction():
    train=signal_cohort(1,2); dev=signal_cohort(2,2); test=signal_cohort(3,2,True)
    assert not (set(train[0])&set(dev[0]) or set(train[0])&set(test[0]) or set(dev[0])&set(test[0]))
    assert all(np.array_equal(a,b) for a,b in zip(train,signal_cohort(1,2)))
    ids,labels,time,spectral=crop_embeddings(*train)
    assert len(ids)==2*len(train[0]) and time.shape==(16,7) and spectral.shape==(16,9)
    assert np.all(ids[::2]==ids[1::2])
    p=np.eye(len(LABELS))[[LABELS.index(x) for x in labels]]
    truth,avg=aggregate_probabilities(ids,labels,p)
    assert np.array_equal(np.asarray(LABELS)[avg.argmax(axis=1)],truth)
    assert embeddings(generate_signal(LABELS[0],4))[1][4]>0
    assert embeddings(generate_signal(LABELS[1],4))[1][4]<0
