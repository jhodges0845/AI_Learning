"""Original toy grammar and reproducible document split for LM lessons."""

import itertools
import numpy as np

ACTORS = [("pilot", "glider"), ("mason", "brick"), ("weaver", "thread"), ("gardener", "seed")]
ACTIONS = ["finds", "moves", "marks"]
COLORS = ["red", "blue", "green", "silver"]
ENDINGS = [".", " today."]


def toy_documents():
    """Unique original documents, split before fitting a tokenizer."""
    documents = [f"The {actor} {action} the {color} {noun}{ending}"
                 for (actor, noun), action, color, ending in
                 itertools.product(ACTORS, ACTIONS, COLORS, ENDINGS)]
    np.random.default_rng(42).shuffle(documents)
    return documents[:68], documents[68:82], documents[82:]


def follows_toy_grammar(text):
    """Check the declared generative rule, not membership in an eval split."""
    words = text.split(" ")
    if len(words) not in (6, 7):
        return False
    article, actor, action, second_article, color, noun = words[:6]
    expected = dict(ACTORS).get(actor)
    if not (article == "The" and action in ACTIONS and second_article == "the"
            and color in COLORS and expected is not None):
        return False
    return noun == expected+"." if len(words) == 6 else noun == expected and words[6] == "today."
