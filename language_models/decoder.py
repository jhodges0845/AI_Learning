"""Optional CPU tiny decoder-only LM using the existing Autograd framework."""

import autograd.numpy as anp
from autograd import value_and_grad
import numpy as np

from .transformer import initialize_block, transformer_block, layer_norm, sinusoidal_positions
from neural_networks.optimizers import Optimizer


def initialize_decoder(vocabulary_size, width=12, ff_width=24, seed=42):
    rng = np.random.default_rng(seed)
    params = {"E": rng.normal(0., 1./np.sqrt(width), (vocabulary_size, width)),
              "Wread": rng.normal(0., 1./np.sqrt(width), (width, vocabulary_size)),
              "bread": np.zeros(vocabulary_size),
              "gain": np.ones(width), "bias": np.zeros(width)}
    params.update({"block_"+k: v for k, v in initialize_block(width, ff_width, seed+1).items()})
    return params


def decoder_logits(params, ids, valid, heads=3, xp=np):
    """Embedding lookup + fixed positions + causal block + per-token readout."""
    width = params["E"].shape[1]
    x = params["E"][ids] + sinusoidal_positions(ids.shape[1], width)
    block = {k[6:]: v for k, v in params.items() if k.startswith("block_")}
    x, _ = transformer_block(x, block, heads=heads, causal=True, valid_keys=valid, xp=xp)
    x = layer_norm(x, params["gain"], params["bias"], xp=xp)
    return xp.matmul(x, params["Wread"])+params["bread"]


def log_softmax(logits, xp=np):
    shifted = logits-xp.max(logits, axis=-1, keepdims=True)
    return shifted-xp.log(xp.sum(xp.exp(shifted), axis=-1, keepdims=True))


def decoder_log_probs(params, ids, valid, heads=3, xp=np):
    return log_softmax(decoder_logits(params, ids, valid, heads, xp), xp)


def decoder_loss(params, ids, targets, valid, heads):
    """Mean NLL over valid shifted targets; padded queries contribute zero."""
    logs = decoder_log_probs(params, ids, valid, heads, xp=anp)
    target_onehot = np.eye(params["E"].shape[0])[targets]
    token_nll = -anp.sum(logs*target_onehot, axis=-1)
    return anp.sum(token_nll*valid)/np.sum(valid)


_value_grad = value_and_grad(decoder_loss)


def decoder_loss_and_gradients(params, ids, targets, valid, heads=3):
    ids, targets, valid = np.asarray(ids), np.asarray(targets), np.asarray(valid, dtype=bool)
    if ids.ndim != 2 or ids.shape != targets.shape or ids.shape != valid.shape or not valid.any():
        raise ValueError("Require aligned batch matrices and at least one valid target.")
    if not np.issubdtype(ids.dtype, np.integer) or not np.issubdtype(targets.dtype, np.integer):
        raise ValueError("Token IDs must be integers.")
    if (ids < 0).any() or (targets < 0).any() or (ids >= len(params["E"])).any() or (targets >= len(params["E"])).any():
        raise ValueError("Token IDs outside vocabulary.")
    value, grads = _value_grad(params, ids, targets, valid, heads)
    return float(value), dict(grads)


def train_decoder(ids, targets, valid, initial, heads=3, learning_rate=0.02,
                  steps=200, batch_size=16, seed=27):
    """Seeded mini-batches of complete independent documents; fixed update budget."""
    if steps < 1 or batch_size < 1 or not len(ids):
        raise ValueError("Require positive updates, batch size and nonempty data.")
    params = {k: v.copy() for k, v in initial.items()}
    optimizer = Optimizer("adam", learning_rate)
    rng = np.random.default_rng(seed)
    history = [(0, float(decoder_loss(params, ids, targets, valid, heads)))]
    for step in range(1, steps+1):
        index = rng.choice(len(ids), size=min(batch_size, len(ids)), replace=False)
        _, grads = decoder_loss_and_gradients(params, ids[index], targets[index], valid[index], heads)
        params = optimizer.step(params, grads)
        if step % 20 == 0 or step == steps:
            history.append((step, float(decoder_loss(params, ids, targets, valid, heads))))
    return params, np.array(history)
