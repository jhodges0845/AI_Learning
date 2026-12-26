"""Document-level shifted language-model batches and count baselines."""

import numpy as np


def shifted_batch(documents, pad_id):
    """Pack independent BOS...EOS documents as aligned inputs/next targets.

    Padding is a storage ID only; validity is defined by the returned mask.
    """
    documents = [list(doc) for doc in documents]
    if not documents or any(len(doc) < 2 for doc in documents):
        raise ValueError("Each document needs at least two token IDs.")
    length = max(len(doc)-1 for doc in documents)
    X = np.full((len(documents), length), pad_id, dtype=int)
    y = np.full_like(X, pad_id)
    valid = np.zeros_like(X, dtype=bool)
    for i, doc in enumerate(documents):
        n = len(doc)-1
        X[i, :n], y[i, :n], valid[i, :n] = doc[:-1], doc[1:], True
    return X, y, valid


def count_baselines(X, y, valid, vocabulary_size, alpha=0.1):
    """Smoothed unigram and conditional bigram probabilities on valid pairs."""
    if alpha <= 0:
        raise ValueError("alpha must be positive.")
    unigram = np.full(vocabulary_size, alpha, dtype=float)
    bigram = np.full((vocabulary_size, vocabulary_size), alpha, dtype=float)
    np.add.at(unigram, y[valid], 1)
    np.add.at(bigram, (X[valid], y[valid]), 1)
    return unigram/unigram.sum(), bigram/bigram.sum(axis=1, keepdims=True)


def token_metrics(log_probabilities, targets, valid):
    """Per-valid-token NLL/perplexity/accuracy under a common vocabulary."""
    selected = log_probabilities[valid]
    labels = targets[valid]
    if not len(labels):
        raise ValueError("At least one valid target is required.")
    nll = -np.mean(selected[np.arange(len(labels)), labels])
    accuracy = np.mean(selected.argmax(axis=-1) == labels)
    return {"NLL": float(nll), "perplexity": float(np.exp(nll)), "accuracy": float(accuracy)}
