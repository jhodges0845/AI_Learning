import numpy as np
import pytest

from assistant_systems.speech_output import (
    RATE, CHUNK_CAPACITY, Chunk, Dialogue, diagnostic_audio, evaluate, normalize, simulate,
    synthesize_vowel,
)


def test_original_synthesis_controls_and_normalization():
    assert normalize("  AH   ee OO  ") == ("ah", "ee", "oo")
    for text in ("", "unknown", "ah "*9, None):
        with pytest.raises(ValueError):
            normalize(text)
    segment = synthesize_vowel("ah", 200, .4)
    assert len(segment) == RATE//5
    assert np.isfinite(segment).all() and abs(segment).max() == pytest.approx(.4)
    assert segment[0] == segment[-1] == 0
    assert np.array_equal(segment, synthesize_vowel("ah", 200, .4))
    assert not np.array_equal(segment, synthesize_vowel("ee", 200, .4))
    assert len(list(diagnostic_audio("ah ee oo"))) == 3
    for duration, gain in ((10, .3), (200, 1), (200, np.nan)):
        with pytest.raises(ValueError):
            synthesize_vowel("ah", duration, gain)


def test_partials_revision_final_duplicate_and_silence():
    d = Dialogue()
    assert d.start_input(2)
    assert d.transcript(2, "old partial")
    assert d.transcript(2, "revised partial")
    assert not d.start_input(2)
    assert d.transcript(2, "final text", final=True)
    assert not d.transcript(2, "duplicate", final=True)
    assert d.user_messages == [(2, "final text")]
    assert d.start_input(3)
    assert d.transcript(3, "", final=True)
    assert d.state == "idle" and d.user_messages == [(2, "final text")]


def test_chunk_order_duplicate_and_played_transcript():
    d = Dialogue()
    d.start_input(0)
    d.transcript(0, "text input", final=True)
    a, b = Chunk(0, 0, "ah", False), Chunk(0, 1, "ee", True)
    assert not d.offer(b)
    assert d.offer(a) and not d.offer(a)
    assert d.offer(b) and not d.offer(Chunk(0, 2, "oo", True))
    assert d.begin_playback() == a and d.begin_playback() is None
    assert d.assistant_played == []
    assert d.complete_playback(a) and not d.complete_playback(a)
    assert d.begin_playback() == b
    assert d.complete_playback(b)
    assert d.assistant_played == [(0,"ah"), (0,"ee")]
    assert d.state == "idle"


def test_barge_in_discards_active_and_queued_and_rejects_stale():
    d = Dialogue()
    d.start_input(0)
    d.transcript(0, "first", final=True)
    a, b = Chunk(0, 0, "ah", False), Chunk(0, 1, "ee", True)
    d.offer(a)
    d.offer(b)
    assert d.begin_playback() == a
    assert d.start_input(1)
    assert d.canceled == [0] and not d.queue and d.active is None
    assert not d.complete_playback(a) and not d.offer(b)
    assert not d.transcript(0, "stale", final=True)
    assert d.transcript(1, "next", final=True)
    c = Chunk(1, 0, "oo", True)
    assert d.offer(c) and d.begin_playback() == c and d.complete_playback(c)
    assert d.assistant_played == [(1, "oo")]


def test_buffered_streaming_and_boundary_interrupt():
    streamed = simulate(tokens="ah ee oo", generate_ms=30, play_ms=70)
    buffered = simulate(tokens="ah ee oo", generate_ms=30, play_ms=70, buffered=True)
    assert streamed["first_output_ms"] == 30 and buffered["first_output_ms"] == 90
    assert streamed["played"] == buffered["played"] == ((0,"ah"),(0,"ee"),(0,"oo"))
    # Interrupt at the exact completion time wins over that completion.
    cut = simulate(tokens="ah ee oo", generate_ms=30, play_ms=70, interrupt_at=100)
    assert cut["played"] == () and cut["cancel_delay_ms"] == 0
    # Interrupt before first chunk, while later old chunks are still coming.
    early = simulate(tokens="ah ee oo", generate_ms=30, play_ms=70, interrupt_at=11)
    assert early["first_output_ms"] is None and early["stale_rejections"] == 3
    # Sparse arrival still plays each chunk, without inventing output during gaps.
    sparse = simulate(tokens="ah ee oo", generate_ms=200, play_ms=40)
    assert [t for t,e in sparse["trace"] if e == "start"] == [200,400,600]


def test_frozen_scenarios():
    result = evaluate()
    for values in result.values():
        assert values["exact_scenarios"] == values["scenarios"] == 32
        assert values["max_cancel_delay_ms"] < 10
        assert values["active_at_interrupt"] == 32
    assert result["streaming"]["mean_first_output_ms"] < result["buffered"]["mean_first_output_ms"]



def test_queue_capacity_requires_retry_not_silent_reordering():
    d = Dialogue()
    d.start_input(0)
    d.transcript(0, "request", final=True)
    for index in range(CHUNK_CAPACITY):
        assert d.offer(Chunk(0, index, "ah", False))
    next_chunk = Chunk(0, CHUNK_CAPACITY, "ee", True)
    assert not d.offer(next_chunk)
    first = d.begin_playback()
    assert first.index == 0 and d.complete_playback(first)
    assert d.offer(next_chunk)
    assert len(d.queue) == CHUNK_CAPACITY
