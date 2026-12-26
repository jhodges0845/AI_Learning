"""Deterministic sampling distributions and autoregressive token generation."""

import numpy as np


def sampling_distribution(logits, temperature=1., top_k=None, top_p=1., forbidden=()):
    """Apply temperature, then top-k, then nucleus filtering; return normalized weights.

    Temperature zero is deterministic greedy (lowest ID on a tie).
    Nucleus keeps the first token that reaches or exceeds cumulative top_p.
    """
    logits = np.asarray(logits, dtype=float)
    if logits.ndim != 1 or not logits.size or not np.isfinite(logits).all():
        raise ValueError("Require a finite nonempty vector of token logits.")
    if not np.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and nonnegative.")
    if top_k is not None and (not isinstance(top_k, (int, np.integer)) or isinstance(top_k, bool)
                              or not 1 <= top_k <= len(logits)):
        raise ValueError("top_k must be an integer between 1 and vocabulary size.")
    if not np.isfinite(top_p) or not 0 < top_p <= 1:
        raise ValueError("top_p must be in (0, 1].")
    allowed = np.ones(len(logits), dtype=bool)
    for token in forbidden:
        if not isinstance(token, (int, np.integer)) or not 0 <= token < len(logits):
            raise ValueError("Forbidden token ID outside vocabulary.")
        allowed[token] = False
    if not allowed.any():
        raise ValueError("No token is allowed.")
    ids = np.flatnonzero(allowed)
    order = ids[np.lexsort((ids, -logits[ids]))]
    out = np.zeros_like(logits)
    if temperature == 0:
        out[order[0]] = 1.
        return out
    if top_k is not None:
        order = order[:top_k]
    with np.errstate(over="ignore", under="ignore"):
        scaled = (logits[order]-logits[order[0]])/temperature
        weights = np.exp(scaled)
    weights /= weights.sum()
    if top_p < 1:
        count = min(len(order), np.searchsorted(np.cumsum(weights), top_p, side="left")+1)
        order, weights = order[:count], weights[:count]
        weights /= weights.sum()
    out[order] = weights
    return out


def generate_tokens(next_logits, prefix, eos_id, max_new_tokens, rng,
                    temperature=1., top_k=None, top_p=1., forbidden=()):
    """Repeatedly call next_logits on the full current prefix until EOS or cap."""
    tokens = list(prefix)
    forbidden = tuple(forbidden)
    if not tokens or any(not isinstance(i, (int, np.integer)) or i < 0 for i in tokens):
        raise ValueError("Require nonempty prefix of nonnegative integer IDs.")
    if not isinstance(eos_id, (int, np.integer)) or eos_id < 0:
        raise ValueError("eos_id must be a nonnegative integer.")
    if not isinstance(max_new_tokens, (int, np.integer)) or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a nonnegative integer.")
    if not isinstance(rng, np.random.Generator):
        raise ValueError("Provide an explicit NumPy random Generator.")
    for _ in range(max_new_tokens):
        if tokens[-1] == eos_id:
            break
        logits = np.asarray(next_logits(tuple(tokens)), dtype=float)
        if logits.ndim != 1 or max(tokens+[eos_id]) >= len(logits):
            raise ValueError("Prefix or EOS ID outside callback vocabulary.")
        p = sampling_distribution(logits, temperature, top_k, top_p, forbidden)
        token = int(p.argmax()) if temperature == 0 else int(rng.choice(len(p), p=p))
        tokens.append(token)
    return tokens
