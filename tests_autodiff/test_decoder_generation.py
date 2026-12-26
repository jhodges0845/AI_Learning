import numpy as np

from language_models.decoder import initialize_decoder, train_decoder, decoder_log_probs
from language_models.lm_data import shifted_batch
from language_models.generation import generate_tokens


def test_actual_trained_decoder_autoregressive_callback():
    X, y, mask = shifted_batch([[1, 3, 2]]*4, pad_id=2)
    initial = initialize_decoder(4, width=4, ff_width=6)
    params, _ = train_decoder(X, y, mask, initial, heads=2, steps=50, batch_size=4)
    def callback(prefix):
        ids = np.array([prefix])
        return decoder_log_probs(params, ids, np.ones_like(ids, dtype=bool), heads=2)[0, -1]
    output = generate_tokens(callback, [1], 2, 4, np.random.default_rng(42),
                             temperature=0, forbidden=[0, 1])
    assert output == [1, 3, 2]
