import numpy as np

from language_models.tokenizer import BPETokenizer
from language_models.embeddings import (
    context_pairs, cooccurrence_matrix, ppmi, factor_embeddings, cosine_similarity,
)


def test_bpe_ties_roundtrip_unknown_and_no_cross_boundary_merges():
    a = BPETokenizer(max_merges=1, min_frequency=1)
    b = BPETokenizer(max_merges=1, min_frequency=1)
    docs = ["ab ac", "ab ac"]
    a.train(docs)
    b.train(docs[::-1])
    assert a.merges_ == b.merges_ == [("a", "b")]
    assert a.tokens_ == b.tokens_
    text = "ab  ac\n"
    # Unseen newline is not in this training corpus; known spaces roundtrip.
    assert a.decode(a.encode("ab  ac", boundaries=True)) == "ab  ac"
    ids = a.encode(text)
    assert ids[-1] == a.unk_id
    assert a.decode(ids) == "ab  ac\ufffd"
    assert "ab ac" not in a.token_to_id_


def test_context_boundaries_and_factorization():
    docs = [[0, 1, 0], [2, 3]]
    pairs = list(context_pairs(docs, window=1))
    assert (0, 2) not in pairs
    counts = cooccurrence_matrix(docs, 5, window=1)
    assert counts[0, 1] == counts[1, 0] == 2
    assert counts[4].sum() == 0
    matrix = ppmi(counts)
    assert np.isfinite(matrix).all()
    assert (matrix[4] == 0).all()
    word, context = factor_embeddings(counts, width=5)
    np.testing.assert_allclose(word @ context.T, matrix, atol=1e-12)
    low, low_context = factor_embeddings(counts, width=2)
    assert low.shape == low_context.shape == (5, 2)
    similarity = cosine_similarity(low)
    assert np.isfinite(similarity).all()
    np.testing.assert_allclose(similarity, similarity.T)
