"""Train-only co-occurrence counts and PPMI/SVD distributional embeddings."""

import numpy as np


def context_pairs(documents, window=2):
    """Yield directed center/context ID pairs, never crossing documents."""
    if window < 1:
        raise ValueError("window must be positive.")
    for doc in documents:
        for i, center in enumerate(doc):
            for j in range(max(0, i-window), min(len(doc), i+window+1)):
                if j != i:
                    yield center, doc[j]


def cooccurrence_matrix(documents, vocabulary_size, window=2):
    counts = np.zeros((vocabulary_size, vocabulary_size))
    for center, context in context_pairs(documents, window):
        counts[center, context] += 1
    return counts


def ppmi(counts):
    """Positive pointwise mutual information; zero-count cells stay zero."""
    counts = np.asarray(counts, dtype=float)
    total = counts.sum()
    if total <= 0:
        raise ValueError("At least one context pair is required.")
    expected = counts.sum(axis=1, keepdims=True) @ counts.sum(axis=0, keepdims=True)/total
    ratio = np.ones_like(counts)
    np.divide(counts, expected, out=ratio, where=counts > 0)
    return np.maximum(np.log(ratio), 0.)


def factor_embeddings(counts, width=6):
    """Low-rank PPMI factors; word/context vectors reconstruct PPMI by dot product."""
    matrix = ppmi(counts)
    if not 1 <= width <= min(matrix.shape):
        raise ValueError("Invalid embedding width.")
    U, s, Vt = np.linalg.svd(matrix, full_matrices=False)
    root = np.sqrt(s[:width])
    return U[:, :width]*root, Vt[:width].T*root


def cosine_similarity(vectors):
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    normalized = np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0)
    return normalized @ normalized.T
