"""Stable scaled dot-product attention and explicit Boolean keep masks."""

import numpy as np


def causal_mask(length):
    """Square mask: query t may attend to keys <= t."""
    if not isinstance(length, int) or length < 1:
        raise ValueError("length must be a positive integer.")
    return np.tril(np.ones((length, length), dtype=bool))


def key_padding_mask(valid_keys):
    """Insert a query axis: (..., K) -> (..., 1, K). True means visible."""
    valid_keys = np.asarray(valid_keys, dtype=bool)
    if valid_keys.ndim < 1 or not valid_keys.shape[-1]:
        raise ValueError("Require a nonempty key axis.")
    return valid_keys[..., None, :]


def masked_softmax(logits, keep=None):
    """Row softmax; masked entries and fully masked rows are exactly zero."""
    logits = np.asarray(logits, dtype=float)
    if logits.ndim < 1 or not logits.shape[-1]:
        raise ValueError("Require a nonempty final axis.")
    keep = np.ones_like(logits, dtype=bool) if keep is None else np.broadcast_to(
        np.asarray(keep, dtype=bool), logits.shape)
    if not np.isfinite(logits[keep]).all():
        raise ValueError("Visible logits must be finite.")
    masked = np.where(keep, logits, -np.inf)
    maximum = np.max(masked, axis=-1, keepdims=True)
    maximum = np.where(np.isfinite(maximum), maximum, 0.)
    weights = np.exp(masked-maximum)
    total = weights.sum(axis=-1, keepdims=True)
    return np.divide(weights, total, out=np.zeros_like(weights), where=total > 0)


def scaled_dot_product_attention(Q, K, V, keep=None):
    """Matching batch/head axes; Q (...,T,D), K (...,S,D), V (...,S,Dv)."""
    Q, K, V = (np.asarray(x, dtype=float) for x in (Q, K, V))
    if any(x.ndim < 2 or not all(x.shape) for x in (Q, K, V)):
        raise ValueError("Require nonempty matrix or batched matrix inputs.")
    if not (Q.shape[:-2] == K.shape[:-2] == V.shape[:-2]):
        raise ValueError("Batch/head axes must match.")
    if Q.shape[-1] != K.shape[-1] or K.shape[-2] != V.shape[-2]:
        raise ValueError("Query/key width and key/value length must match.")
    if not all(np.isfinite(x).all() for x in (Q, K, V)):
        raise ValueError("Inputs must be finite.")
    logits = (Q @ np.swapaxes(K, -1, -2))/np.sqrt(Q.shape[-1])
    weights = masked_softmax(logits, keep)
    return weights @ V, weights
