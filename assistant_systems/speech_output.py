"""Local diagnostic vowel synthesis and deterministic dialogue playback simulation.

No speech recordings, microphone, actual audio device, external model or service.
"""
from collections import deque
from dataclasses import dataclass
from math import ceil

import numpy as np


RATE = 8000
VOWELS = {"ah": (730, 1090), "ee": (270, 2290), "oo": (300, 870)}
MAX_TOKENS = 8
CHUNK_CAPACITY = MAX_TOKENS


def normalize(text):
    """A deliberately tiny lexicon; reject rather than guess unknown words."""
    if not isinstance(text, str):
        raise ValueError("Expected text")
    tokens = tuple(text.casefold().split())
    if not 1 <= len(tokens) <= MAX_TOKENS or any(t not in VOWELS for t in tokens):
        raise ValueError("Expected 1–8 diagnostic vowel tokens: ah, ee or oo")
    return tokens


def synthesize_vowel(token, duration_ms=180, gain=.35):
    """Original source-filter demonstration, not intelligible speech or music.

    A fixed 120 Hz pulse-like excitation is filtered by broad resonances.
    Duration and amplitude are explicit controls, not learned prosody.
    """
    if token not in VOWELS or not isinstance(duration_ms, int) or not 60 <= duration_ms <= 500:
        raise ValueError("Invalid vowel or duration")
    if not np.isfinite(gain) or not 0 <= gain <= .8:
        raise ValueError("Gain outside [0, .8]")
    n = duration_ms * RATE // 1000
    t = np.arange(n) / RATE
    # A decaying harmonic comb models voiced excitation; no melodic movement.
    source = sum(np.sin(2 * np.pi * 120 * k * t) / k for k in range(1, 30))
    f = np.fft.rfftfreq(n, 1 / RATE)
    first, second = VOWELS[token]
    response = (.15 + np.exp(-.5 * ((f-first)/100)**2)
                + .8*np.exp(-.5 * ((f-second)/150)**2))
    signal = np.fft.irfft(np.fft.rfft(source) * response, n=n)
    ramp = np.minimum(1, np.minimum(np.arange(n), np.arange(n)[::-1]) / (RATE*.015))
    signal *= ramp
    return gain * signal / max(np.max(np.abs(signal)), 1e-12)


def diagnostic_audio(text, duration_ms=180, gain=.35):
    """Yield one short procedural audio segment per normalized token."""
    for token in normalize(text):
        yield synthesize_vowel(token, duration_ms, gain)


@dataclass(frozen=True)
class Chunk:
    turn: int
    index: int
    token: str
    final: bool


class Dialogue:
    """Single current input and single output generation; no real device.

    Input transcript IDs are monotonically increasing. Partials replace
    prior partials; only a final transcript is committed. Each output chunk
    belongs to that input ID, has a contiguous index, and is emitted at most
    once. Barge-in drops queued/active audio; only completed playback chunks
    become assistant transcript entries.
    """
    def __init__(self):
        self.turn = -1
        self.state = "idle"
        self.partial = ""
        self.user_messages = []
        self.assistant_played = []
        self.queue = deque()
        self.active = None
        self.next_index = 0
        self.last_offered = False
        self.canceled = []

    def start_input(self, turn):
        if not isinstance(turn, int) or turn <= self.turn:
            return False
        if self.state == "responding":
            self.canceled.append(self.turn)
        self.queue.clear()
        self.active = None
        self.turn = turn
        self.state = "listening"
        self.partial = ""
        self.next_index = 0
        self.last_offered = False
        return True

    def transcript(self, turn, text, final=False):
        if turn != self.turn or self.state != "listening" or not isinstance(text, str):
            return False
        self.partial = text
        if final:
            if text.strip():
                self.user_messages.append((turn, text))
                self.state = "responding"
            else:
                self.state = "idle"  # silence did not create a response
        return True

    def offer(self, chunk):
        if (not isinstance(chunk, Chunk) or self.state != "responding"
                or chunk.turn != self.turn or chunk.index != self.next_index
                or self.last_offered or chunk.token not in VOWELS
                or len(self.queue) >= CHUNK_CAPACITY):
            return False
        self.queue.append(chunk)
        self.next_index += 1
        self.last_offered = chunk.final
        return True

    def begin_playback(self):
        if self.state != "responding" or self.active is not None or not self.queue:
            return None
        self.active = self.queue.popleft()
        return self.active

    def complete_playback(self, chunk):
        if self.active is None or chunk != self.active or chunk.turn != self.turn:
            return False
        self.assistant_played.append((chunk.turn, chunk.token))
        self.active = None
        if chunk.final:
            self.state = "idle"
        return True


def simulate(*, tokens, generate_ms, play_ms, buffered=False, interrupt_at=None):
    """Simulate 10 ms device quanta, not runtime/network measurements.

    Synthetic response token i becomes available at (i+1)*generate_ms.
    Buffered mode withholds tokens until all generated. Interrupt arrival is
    applied before playback advancement in the next quantum, clearing active
    and queued chunks. Only fully played chunks are committed to transcript.
    """
    tokens = normalize(tokens)
    quantum = 10
    if any(not isinstance(x, int) or x < quantum or x % quantum
           for x in (generate_ms, play_ms)):
        raise ValueError("Positive 10 ms generation/playback durations required")
    if interrupt_at is not None and (not isinstance(interrupt_at, int) or interrupt_at < 0):
        raise ValueError("Nonnegative integer interrupt time required")
    dialogue = Dialogue()
    dialogue.start_input(0)
    dialogue.transcript(0, "diagnostic request", final=True)
    first = cancel_at = None
    next_offer = 0
    end_play = None
    interrupted_active = False
    stale_rejections = 0
    trace = []
    horizon = max(len(tokens)*(generate_ms + play_ms) + quantum,
                  (interrupt_at or 0) + 2*quantum)
    for now in range(0, horizon+quantum, quantum):
        # Equal-time interruption wins; completed prior chunks remain intact.
        if interrupt_at is not None and cancel_at is None and now >= interrupt_at:
            interrupted_active = dialogue.active is not None
            old = dialogue.active
            assert dialogue.start_input(1)
            cancel_at = now
            trace.append((now, "cancel"))
            end_play = None
            if old is not None:
                stale_rejections += not dialogue.complete_playback(old)
            # A new user turn receives partial revision followed by one final.
            dialogue.transcript(1, "new")
            dialogue.transcript(1, "new input", final=True)
        if end_play == now:
            assert dialogue.complete_playback(dialogue.active)
            trace.append((now, "played"))
            end_play = None
        while next_offer < len(tokens):
            release = len(tokens)*generate_ms if buffered else (next_offer+1)*generate_ms
            if now < release:
                break
            chunk = Chunk(0, next_offer, tokens[next_offer], next_offer == len(tokens)-1)
            accepted = dialogue.offer(chunk)
            trace.append((now, "queued" if accepted else "stale"))
            stale_rejections += not accepted
            next_offer += 1
        if dialogue.active is None:
            chunk = dialogue.begin_playback()
            if chunk is not None:
                first = now if first is None else first
                trace.append((now, "start"))
                end_play = now + play_ms
    return {
        "first_output_ms": first, "cancel_delay_ms": None if cancel_at is None else cancel_at-interrupt_at,
        "was_playing": interrupted_active, "played": tuple(dialogue.assistant_played),
        "user_messages": tuple(dialogue.user_messages), "stale_rejections": stale_rejections,
        "trace": tuple(trace),
    }


def evaluate():
    """Frozen independent schedule scenarios; no learned parameters or tuning."""
    scores = {}
    for buffered in (False, True):
        firsts, cancels = [], []
        exact = 0
        interrupted = 0
        for generate in (20, 30, 40, 50):
            for play in (70, 90, 110, 130):
                for count in (3, 4):
                    text = " ".join(("ah", "ee", "oo", "ah")[:count])
                    clean = simulate(tokens=text, generate_ms=generate, play_ms=play, buffered=buffered)
                    # An interruption during the first buffered playback, also
                    # during a streaming response given these fixed durations.
                    at = count*generate + {70: 11, 90: 14, 110: 17, 130: 19}[play]
                    cut = simulate(tokens=text, generate_ms=generate, play_ms=play,
                                   buffered=buffered, interrupt_at=at)
                    firsts.append(clean["first_output_ms"])
                    cancels.append(cut["cancel_delay_ms"])
                    interrupted += cut["was_playing"]
                    expected_first = count*generate if buffered else generate
                    boundary = ceil(at/10)*10
                    # Independent arithmetic oracle: a completion exactly at
                    # the cancel boundary is suppressed by the stated priority.
                    expected_played = max(0, min(count, (boundary-expected_first-1)//play))
                    expected_tokens = tuple((0,t) for t in normalize(text))
                    exact += (clean["played"] == expected_tokens
                              and clean["first_output_ms"] == expected_first
                              and cut["played"] == expected_tokens[:expected_played]
                              and cut["user_messages"] == ((0, "diagnostic request"), (1, "new input"))
                              and cut["cancel_delay_ms"] == boundary-at)
        scores["buffered" if buffered else "streaming"] = {
            "exact_scenarios": exact, "scenarios": len(firsts),
            "mean_first_output_ms": float(np.mean(firsts)),
            "max_cancel_delay_ms": max(cancels),
            "active_at_interrupt": interrupted,
        }
    return scores

