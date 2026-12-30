import numpy as np
import pytest

from assistant_systems.speech_input import (
    BLANK, FRAME, RATE, StreamRecognizer, acoustic_features, ctc_collapse,
    edit_distance, evaluate, fit_acoustic_model, pcm, recognize, utterance,
)


@pytest.fixture(scope="module")
def model():
    return fit_acoustic_model()


def test_pcm_and_feature_validation():
    assert acoustic_features(np.zeros(FRAME))[0].shape == (24,)
    assert np.isfinite(acoustic_features(np.zeros(FRAME))[0]).all()
    for value, rate in [([0], 16000), ([float("nan")], RATE),
                        ([[0]], RATE), ([1.1], RATE)]:
        with pytest.raises(ValueError):
            pcm(value, rate)
    with pytest.raises(ValueError):
        acoustic_features(np.zeros(FRAME - 1))


def test_ctc_repeat_blank_order():
    assert ctc_collapse([BLANK, "A", "A", BLANK, "A", "B", "B", BLANK]) == "AAB"
    assert ctc_collapse([BLANK] * 8) == ""
    assert edit_distance("AAB", "AB") == 1
    assert edit_distance("ABC", "CA") == 3


def test_stream_chunk_invariance(model):
    x, end = utterance("AAB", 200001)
    expected = recognize(model, x, chunk_size=len(x))
    for chunk in (1, 79, 80, 137, 200, 999):
        assert recognize(model, x, chunk_size=chunk) == expected
    assert expected[-1].text == "AAB"
    assert expected[-1].final and sum(e.final for e in expected) == 1
    assert end < expected[-1].sample <= len(x)
    assert all(a.sample <= b.sample for a, b in zip(expected, expected[1:]))
    assert all(b.text.startswith(a.text) for a, b in zip(expected, expected[1:]))


def test_silence_and_quiet_noise(model):
    for x in (np.zeros(RATE), np.random.default_rng(55).normal(0, .004, RATE)):
        events = recognize(model, x)
        assert len(events) == 1 and events[0].final and events[0].text == ""


def test_stream_finish_once_and_reject_bad_rate(model):
    s = StreamRecognizer(model)
    with pytest.raises(ValueError):
        s.push([0], 16000)
    assert s.push([]) == []
    assert s.finish()[0].final
    assert s.finish() == []
    assert s.push([0]) == []
    with pytest.raises(ValueError):
        StreamRecognizer(model, endpoint_ms=25)


def test_frozen_held_out_comparison(model):
    improved = evaluate(model)
    baseline = evaluate(model, baseline=True)
    fast = evaluate(model, endpoint_ms=40)
    assert improved["exact"] >= 60
    assert improved["token_error_rate"] < baseline["token_error_rate"]
    assert improved["premature_finals"] == 0
    assert fast["premature_finals"] > 0
    assert fast["exact"] < improved["exact"]

