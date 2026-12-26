"""Educational character-start BPE with exact known-text whitespace roundtrip."""

from collections import Counter
import re


def _pieces(text):
    # Do not merge across word, punctuation or whitespace boundaries.
    return re.findall(r"\w+|[^\w\s]|\s+", text)


def _merge(tokens, pair):
    """One left-to-right, non-overlapping merge pass."""
    out, i = [], 0
    while i < len(tokens):
        if i+1 < len(tokens) and (tokens[i], tokens[i+1]) == pair:
            out.append(tokens[i]+tokens[i+1])
            i += 2
        else:
            out.append(tokens[i])
            i += 1
    return out


class BPETokenizer:
    """Fit only on supplied documents; unseen characters map to UNK."""

    SPECIAL = ("<UNK>", "<BOS>", "<EOS>")
    unk_id, bos_id, eos_id = 0, 1, 2

    def __init__(self, max_merges=80, min_frequency=2):
        self.max_merges = max_merges
        self.min_frequency = min_frequency
        self.is_trained = False

    def train(self, documents):
        documents = list(documents)
        words = [list(piece) for doc in documents for piece in _pieces(doc)]
        chars = sorted({char for word in words for char in word})
        self.tokens_ = list(self.SPECIAL)+chars
        self.merges_ = []
        for _ in range(self.max_merges):
            counts = Counter((a, b) for word in words for a, b in zip(word, word[1:]))
            if not counts:
                break
            # Highest frequency, then lexicographically smallest pair.
            pair = min(counts, key=lambda p: (-counts[p], p))
            if counts[pair] < self.min_frequency:
                break
            self.merges_.append(pair)
            merged = "".join(pair)
            if merged not in self.tokens_:
                self.tokens_.append(merged)
            words = [_merge(word, pair) for word in words]
        self.token_to_id_ = {token: i for i, token in enumerate(self.tokens_)}
        self.is_trained = True

    def _check_trained(self):
        if not self.is_trained:
            raise RuntimeError("Fit the tokenizer first.")

    def tokenize(self, text):
        self._check_trained()
        result = []
        for piece in _pieces(text):
            tokens = list(piece)
            for pair in self.merges_:
                tokens = _merge(tokens, pair)
            result.extend(tokens)
        return result

    def encode(self, text, boundaries=False):
        tokens = self.tokenize(text)
        ids = [self.token_to_id_.get(token, self.unk_id) for token in tokens]
        return [self.bos_id, *ids, self.eos_id] if boundaries else ids

    def decode(self, ids):
        self._check_trained()
        text = []
        for i in ids:
            if not 0 <= i < len(self.tokens_):
                raise ValueError("Unknown token ID.")
            if i in (self.bos_id, self.eos_id):
                continue
            text.append("\ufffd" if i == self.unk_id else self.tokens_[i])
        return "".join(text)
