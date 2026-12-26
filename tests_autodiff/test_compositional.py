import numpy as np
from language_models.compositional import (
    prefix_ceiling, command_documents, WordVocabulary, pack_commands,
    continuation_exact, fit_commands, weighted_loss)
from language_models.decoder import initialize_decoder


def test_prefix_population_ceiling():
    score = prefix_ceiling([[0, 1, 3], [0, 2, 3]])
    assert score == {"tokens": 4, "optimal_correct": 3, "accuracy": .75,
                     "deterministic_fraction": .5}


def test_balanced_group_splits_and_vocab():
    train, dev, test = command_documents()
    assert (len(train), len(dev), len(test)) == (120, 40, 40)
    groups = [{d[:2] for d in docs} for docs in (train, dev, test)]
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
    for docs in (train, dev, test):
        pairs = {d[:2] for d in docs}
        assert all({d[2] for d in docs if d[:2] == pair} == {"left", "right"} for pair in pairs)
        assert len({d[0] for d in docs}) == len({d[1] for d in docs}) == 10
    assert command_documents() == (train, dev, test)
    vocab = WordVocabulary(train)
    assert vocab.encode(["unknown"], False) == [vocab.unk_id]
    X, y, valid, focus = pack_commands(vocab, dev)
    assert not (X == vocab.unk_id).any() and not (y == vocab.unk_id).any()
    assert valid.all() and np.all(focus.sum(axis=1) == 2)
    assert np.all(y[:, -1] == vocab.eos_id)
    assert np.all(X[:, 1:] == y[:, :-1])


def test_exact_continuation_uses_generated_not_gold_prefix():
    vocab = WordVocabulary([("a", "b", "left", "q")])
    batch = pack_commands(vocab, [("a", "b", "left", "q")])
    seen = []
    def callback(prefix):
        seen.append(prefix)
        logits = np.zeros(len(vocab.tokens_))
        logits[vocab.ids["q"] if len(prefix) == 4 else vocab.eos_id] = 1
        return logits
    assert continuation_exact(callback, batch, vocab.eos_id).tolist() == [True]
    assert seen[-1][-1] == vocab.ids["q"]
    assert len(seen[0]) == 4
    assert continuation_exact(lambda _: np.eye(len(vocab.tokens_))[vocab.eos_id], batch,
                              vocab.eos_id).tolist() == [False]


def test_weighted_loss_and_real_training_updates():
    train, _, _ = command_documents()
    vocab = WordVocabulary(train)
    batch = pack_commands(vocab, train[:8])
    initial = initialize_decoder(len(vocab.tokens_), width=12)
    start = weighted_loss(initial, *batch, 5., 3)
    model, hist = fit_commands(batch, len(vocab.tokens_), 12, 15, .03, 5.)
    assert hist[-1, 1] < start
    assert not np.array_equal(model["E"], initial["E"])
    assert not np.array_equal(model["Wread"], initial["Wread"])
