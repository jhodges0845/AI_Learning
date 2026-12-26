"""Controlled compositional completion: distinguish conditional and all-token accuracy."""

from collections import Counter, defaultdict
import itertools
import numpy as np
import autograd.numpy as anp
from autograd import value_and_grad

from .toy_corpus import ACTORS, ACTIONS, COLORS, ENDINGS
from .decoder import decoder_log_probs, decoder_logits, initialize_decoder
from .generation import generate_tokens
from .lm_data import shifted_batch, token_metrics
from neural_networks.optimizers import Optimizer


def prefix_ceiling(encoded_docs):
    """Exact optimal prefix-only top-1 accuracy under uniform document sampling.

    Token weighting matches the aggregate valid-token metric, not a document mean.
    Distinct prefixes are counted separately even if they share a final token.
    """
    counts = defaultdict(Counter)
    for doc in encoded_docs:
        for i in range(1, len(doc)):
            counts[tuple(doc[:i])][doc[i]] += 1
    total = sum(sum(c.values()) for c in counts.values())
    if not total:
        raise ValueError("At least one shifted token required.")
    correct = sum(max(c.values()) for c in counts.values())
    deterministic = sum(sum(c.values()) for c in counts.values() if len(c) == 1)
    return {"tokens": total, "optimal_correct": correct, "accuracy": correct/total,
            "deterministic_fraction": deterministic/total}


def original_grammar_ceiling(tokenizer):
    # This is the declared population, not the realized train/dev/test sample.
    docs = [f"The {actor} {action} the {color} {noun}{ending}"
            for (actor, noun), action, color, ending in
            itertools.product(ACTORS, ACTIONS, COLORS, ENDINGS)]
    return prefix_ceiling([tokenizer.encode(d, boundaries=True) for d in docs])


ITEMS = tuple("abcdefghij")
# Arbitrary one-to-one substitution, not the input token copied into output.
CODES = tuple("qzvnywurts")
COMMANDS = ("left", "right")


def command_documents(seed=61):
    """Generate disjoint ordered pairs, with both commands in the same cohort.

    Each item appears in both slots in every cohort. A seeded cyclic balancing
    scheme reserves two offsets each for dev and test, six for training.
    """
    rng = np.random.default_rng(seed)
    rows, columns, offsets = (rng.permutation(10) for _ in range(3))
    dev, test = set(offsets[:2]), set(offsets[2:4])
    groups = [[], [], []]
    for i, j in itertools.product(range(10), repeat=2):
        offset = (j-i) % 10
        group = 1 if offset in dev else 2 if offset in test else 0
        a, b = int(rows[i]), int(columns[j])
        for op in COMMANDS:
            groups[group].append((ITEMS[a], ITEMS[b], op, CODES[a if op == "left" else b]))
    for group in groups:
        rng.shuffle(group)
    return tuple(groups)


class WordVocabulary:
    """Whitespace tokens, no BPE/structural padding; fit from training only."""

    SPECIAL = ("<UNK>", "<BOS>", "<EOS>")
    unk_id, bos_id, eos_id = 0, 1, 2

    def __init__(self, train):
        self.tokens_ = list(self.SPECIAL)+sorted({t for doc in train for t in doc})
        self.ids = {t: i for i, t in enumerate(self.tokens_)}

    def encode(self, doc, boundaries=True):
        ids = [self.ids.get(t, self.unk_id) for t in doc]
        return [self.bos_id, *ids, self.eos_id] if boundaries else ids


def pack_commands(vocab, docs):
    """BOS item item command code EOS; separate context from supervised focus."""
    if any(len(doc) != 4 for doc in docs):
        raise ValueError("Each document has two items, a command and one result.")
    X, y, valid = shifted_batch([vocab.encode(d) for d in docs], vocab.eos_id)
    focus = np.zeros_like(valid)
    focus[:, 3:] = valid[:, 3:]
    return X, y, valid, focus


def weighted_loss(params, X, y, valid, focus, focus_weight, heads):
    """Reweight completion loss without masking out the context keys."""
    logs = decoder_log_probs(params, X, valid, heads, xp=anp)
    onehot = np.eye(params["E"].shape[0])[y]
    weights = valid*(1.+(focus_weight-1.)*focus)
    return -anp.sum(anp.sum(logs*onehot, axis=-1)*weights)/np.sum(weights)


_weighted_grad = value_and_grad(weighted_loss)


def fit_commands(batch, vocabulary_size, width, steps, rate, focus_weight, seed=27):
    """Same decoder architecture, genuine gradients to all parameters."""
    X, y, valid, focus = batch
    if steps < 1 or focus_weight <= 0 or not len(X):
        raise ValueError("Positive steps, focus weight and nonempty training required.")
    params = initialize_decoder(vocabulary_size, width=width, ff_width=2*width)
    optimizer = Optimizer("adam", rate)
    rng = np.random.default_rng(seed)
    history = []
    for step in range(1, steps+1):
        idx = rng.choice(len(X), size=min(20, len(X)), replace=False)
        loss, grads = _weighted_grad(params, X[idx], y[idx], valid[idx], focus[idx], focus_weight, 3)
        params = optimizer.step(params, grads)
        if step % 50 == 0 or step == steps:
            history.append((step, float(weighted_loss(params, X, y, valid, focus, focus_weight, 3))))
    return params, np.array(history)


def continuation_exact(next_logits, batch, eos_id):
    """Free-run from prompt only, with no forced answer, EOS or token restrictions."""
    X, y, _, focus = batch
    exact = []
    for row, targets, mask in zip(X, y, focus):
        first = np.flatnonzero(mask)[0]
        prefix = row[:first+1].tolist()
        expected = targets[mask].tolist()
        generated = generate_tokens(next_logits, prefix, eos_id, len(expected), 
                                    np.random.default_rng(0), temperature=0.)
        exact.append(generated[len(prefix):] == expected)
    return np.asarray(exact)


def evaluate_decoder(params, batch, eos_id):
    X, y, valid, focus = batch
    logs = decoder_log_probs(params, X, valid)
    def callback(prefix):
        ids = np.asarray([prefix])
        return decoder_logits(params, ids, np.ones_like(ids, dtype=bool))[0, -1]
    exact = continuation_exact(callback, batch, eos_id)
    return {"all": token_metrics(logs, y, valid), "completion": token_metrics(logs, y, focus),
            "exact": float(exact.mean()), "correct": int(exact.sum()), "examples": len(exact)}
