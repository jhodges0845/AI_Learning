"""Optional Autograd LoRA-style readout adaptation for the trained tiny LM."""

import autograd.numpy as anp
from autograd import value_and_grad
import numpy as np

from .decoder import decoder_loss
from neural_networks.optimizers import Optimizer


def initialize_adapter(base, rank=2, seed=42):
    """Initialize A nonzero and B zero so initial update is exactly zero."""
    width, vocabulary = base["Wread"].shape
    if not isinstance(rank, int) or not 1 <= rank <= min(width, vocabulary):
        raise ValueError("Invalid adapter rank.")
    rng = np.random.default_rng(seed)
    return {"A": rng.normal(0., 1./np.sqrt(width), (width, rank)),
            "B": np.zeros((rank, vocabulary))}


def effective_parameters(base, adapter, alpha=2., xp=np):
    """Frozen base plus alpha/rank AB on the vocabulary readout only."""
    A, B = adapter["A"], adapter["B"]
    width, vocabulary = base["Wread"].shape
    if A.ndim != 2 or B.ndim != 2 or A.shape[0] != width or B.shape != (A.shape[1], vocabulary) or not A.shape[1]:
        raise ValueError("Adapter shapes must match readout.")
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be finite and positive.")
    return {**base, "Wread": base["Wread"]+(alpha/A.shape[1])*xp.matmul(A, B)}


def merge_adapter(base, adapter, alpha=2.):
    """Materialize independent arrays for inference without adapter state."""
    return {k: v.copy() for k, v in effective_parameters(base, adapter, alpha).items()}


def adapter_loss(adapter, base, ids, targets, valid, heads, alpha):
    effective = effective_parameters(base, adapter, alpha, xp=anp)
    return decoder_loss(effective, ids, targets, valid, heads)


_adapter_value_grad = value_and_grad(adapter_loss)


def adapter_loss_and_gradients(adapter, base, ids, targets, valid, heads=3, alpha=2.):
    """Differentiate only the adapter dictionary, not frozen base parameters."""
    loss, gradients = _adapter_value_grad(adapter, base, ids, targets, valid, heads, alpha)
    return float(loss), dict(gradients)


def train_adapter(base, initial, ids, targets, valid, heads=3, alpha=2.,
                  learning_rate=0.02, steps=80, batch_size=12, seed=27):
    if steps < 1 or batch_size < 1 or not len(ids):
        raise ValueError("Require positive updates, batch size and nonempty data.")
    adapter = {k: v.copy() for k, v in initial.items()}
    optimizer = Optimizer("adam", learning_rate)
    rng = np.random.default_rng(seed)
    history = [(0, float(adapter_loss(adapter, base, ids, targets, valid, heads, alpha)))]
    for step in range(1, steps+1):
        index = rng.choice(len(ids), size=min(batch_size, len(ids)), replace=False)
        _, grads = adapter_loss_and_gradients(adapter, base, ids[index], targets[index],
                                               valid[index], heads, alpha)
        adapter = optimizer.step(adapter, grads)
        if step % 20 == 0 or step == steps:
            history.append((step, float(adapter_loss(adapter, base, ids, targets, valid, heads, alpha))))
    return adapter, np.asarray(history)
