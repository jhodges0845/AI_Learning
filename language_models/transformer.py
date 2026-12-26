"""Small pre-norm transformer block with NumPy and traceable arithmetic."""

import numpy as np

from .attention import causal_mask, scaled_dot_product_attention


def sinusoidal_positions(length, width, offset=0):
    """Fixed position features, including odd model widths."""
    if length < 1 or width < 1 or offset < 0:
        raise ValueError("Invalid position dimensions.")
    position = np.arange(offset, offset+length)[:, None]
    angles = position / (10000.**(np.arange(0, width, 2)[None, :]/width))
    result = np.zeros((length, width))
    result[:, 0::2] = np.sin(angles)
    result[:, 1::2] = np.cos(angles[:, :width//2])
    return result


def layer_norm(x, gain, bias, epsilon=1e-5, xp=np):
    """Normalize each token over its feature axis, never over time."""
    centered = x-xp.mean(x, axis=-1, keepdims=True)
    variance = xp.mean(centered**2, axis=-1, keepdims=True)
    return centered/xp.sqrt(variance+epsilon)*gain+bias


def split_heads(x, heads, xp=np):
    """(batch, time, model) -> (batch, heads, time, head_width)."""
    batch, length, width = x.shape
    if heads < 1 or width % heads:
        raise ValueError("Model width must be divisible by head count.")
    return xp.transpose(xp.reshape(x, (batch, length, heads, width//heads)), (0, 2, 1, 3))


def merge_heads(x, xp=np):
    """Inverse of split_heads."""
    batch, heads, length, width = x.shape
    return xp.reshape(xp.transpose(x, (0, 2, 1, 3)), (batch, length, heads*width))


def _traced_attention(Q, K, V, keep, xp):
    """Equivalent arithmetic without converting traced values to plain arrays."""
    scores = xp.matmul(Q, xp.swapaxes(K, -1, -2))/np.sqrt(Q.shape[-1])
    visible = np.ones(scores.shape, dtype=bool) if keep is None else np.broadcast_to(keep, scores.shape)
    row_has_key = np.any(visible, axis=-1, keepdims=True)
    masked = xp.where(visible, scores, -np.inf)
    safe = xp.where(row_has_key, masked, 0.)
    weights = xp.where(visible, xp.exp(safe-xp.max(safe, axis=-1, keepdims=True)), 0.)
    total = xp.sum(weights, axis=-1, keepdims=True)
    weights = weights/xp.where(row_has_key, total, 1.)
    return xp.matmul(weights, V), weights


def multihead_attention(x, params, heads, keep=None, xp=np):
    """Self-attention: independent Q/K/V projections per head and output map."""
    Q, K, V = [split_heads(xp.matmul(x, params[key]), heads, xp)
               for key in ("Wq", "Wk", "Wv")]
    if xp is np:
        out, weights = scaled_dot_product_attention(Q, K, V, keep)
    else:
        out, weights = _traced_attention(Q, K, V, keep, xp)
    return xp.matmul(merge_heads(out, xp), params["Wo"]), weights


def initialize_block(width, ff_width, seed=42):
    rng = np.random.default_rng(seed)
    params = {key: rng.normal(0., 1./np.sqrt(width), (width, width))
              for key in ("Wq", "Wk", "Wv", "Wo")}
    params.update({
        "W1": rng.normal(0., 1./np.sqrt(width), (width, ff_width)),
        "b1": np.zeros(ff_width),
        "W2": rng.normal(0., 1./np.sqrt(ff_width), (ff_width, width)),
        "b2": np.zeros(width),
        "g1": np.ones(width), "n1": np.zeros(width),
        "g2": np.ones(width), "n2": np.zeros(width),
    })
    return params


def transformer_block(x, params, heads=2, causal=True, valid_keys=None, xp=np):
    """Pre-norm self-attention + tokenwise ReLU FFN, each with residual."""
    keep = causal_mask(x.shape[1])[None, None, :, :] if causal else None
    if valid_keys is not None:
        valid = np.asarray(valid_keys, dtype=bool)
        if valid.shape != x.shape[:2]:
            raise ValueError("valid_keys must match batch and time axes.")
        pad_keep = valid[:, None, None, :]
        keep = pad_keep if keep is None else keep & pad_keep
    normal = layer_norm(x, params["g1"], params["n1"], xp=xp)
    attended, weights = multihead_attention(normal, params, heads, keep, xp)
    residual = x+attended
    normal = layer_norm(residual, params["g2"], params["n2"], xp=xp)
    hidden = xp.maximum(0., xp.matmul(normal, params["W1"])+params["b1"])
    output = residual+xp.matmul(hidden, params["W2"])+params["b2"]
    return output, weights
