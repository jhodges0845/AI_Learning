"""Reuse Lesson 31's exact small training protocol for generation."""

import numpy as np

from .decoder import initialize_decoder, train_decoder, decoder_log_probs
from .lm_data import shifted_batch, token_metrics
from .tokenizer import BPETokenizer


def tokenize_documents(tokenizer, docs):
    return shifted_batch([tokenizer.encode(doc, boundaries=True) for doc in docs],
                         tokenizer.eos_id)


def fit_toy_decoder(train, validation, tokenizer=None):
    """Freeze train-only vocabulary; select rate on validation, then refit."""
    if tokenizer is None:
        tokenizer = BPETokenizer(max_merges=100, min_frequency=2)
        tokenizer.train(train)
    initial = initialize_decoder(len(tokenizer.tokens_))
    X, y, valid = tokenize_documents(tokenizer, train)
    XV, yV, validV = tokenize_documents(tokenizer, validation)
    rates = [0.01, 0.03]
    scores, histories = [], []
    for rate in rates:
        params, history = train_decoder(X, y, valid, initial, learning_rate=rate,
                                         steps=200, batch_size=12)
        scores.append(token_metrics(decoder_log_probs(params, XV, validV), yV, validV)["NLL"])
        histories.append((rate, history))
    chosen = rates[int(np.argmin(scores))]
    XD, yD, validD = tokenize_documents(tokenizer, train+validation)
    params, history = train_decoder(XD, yD, validD, initial, learning_rate=chosen,
                                     steps=200, batch_size=12)
    return tokenizer, params, {"rates": rates, "scores": scores, "curves": histories,
                                "chosen": chosen, "refit": history}
