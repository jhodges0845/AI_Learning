"""Synthetic diagnostic-token recognition, not a human speech recognizer."""
from dataclasses import dataclass

import numpy as np


RATE = 8000
FRAME = 200  # 25 ms
HOP = 80  # 10 ms
SYMBOLS = ("A", "B", "C")
BLANK = "_"


def pcm(samples, sample_rate=RATE):
    """Validate mono normalized float PCM; no automatic resampling."""
    x = np.asarray(samples, dtype=float)
    if sample_rate != RATE or x.ndim != 1 or not np.all(np.isfinite(x)):
        raise ValueError("Expected finite mono PCM at 8000 Hz")
    if np.any(np.abs(x) > 1):
        raise ValueError("PCM outside [-1, 1]")
    return x


def mel_filterbank():
    """Construct 24 triangular filters spaced evenly on the mel scale."""
    hz = np.fft.rfftfreq(FRAME, 1 / RATE)
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    points = 700 * (10 ** (np.linspace(mel(100), mel(3900), 26) / 2595) - 1)
    return np.maximum(0, np.minimum(
        (hz[None, :] - points[:-2, None]) / np.diff(points)[:-1, None],
        (points[2:, None] - hz[None, :]) / np.diff(points)[1:, None]))


BANK = mel_filterbank()


def acoustic_features(frame):
    """Log-mel profile, spectral centroid and RMS energy of one frame."""
    frame = pcm(frame)
    if len(frame) != FRAME:
        raise ValueError("Expected one complete frame")
    power = abs(np.fft.rfft(frame * np.hanning(FRAME))) ** 2
    log_mel = np.log(np.maximum(BANK @ power, 1e-10))
    profile = log_mel - log_mel.mean()
    centroid = np.dot(power, np.fft.rfftfreq(FRAME, 1 / RATE)) / max(power.sum(), 1e-10)
    return profile, centroid, np.sqrt(np.mean(frame ** 2))


def diagnostic_token(symbol, rng):
    """Original non-musical broadband noise through two broad resonant bands."""
    centers = {"A": (450, 2300), "B": (900, 1850), "C": (1350, 1400)}
    first, second = centers[symbol]
    n = int(rng.uniform(.19, .27) * RATE)
    f = np.fft.rfftfreq(n, 1 / RATE)
    stretch = rng.uniform(.88, 1.12)
    response = sum(np.exp(-.5 * ((f - center * stretch) / 120) ** 2)
                   for center in (first, second))
    noise = np.fft.irfft(np.fft.rfft(rng.normal(size=n)) * response, n=n)
    noise *= rng.uniform(.28, .48) / max(abs(noise))
    ramp = np.minimum(1, np.minimum(np.arange(n), np.arange(n)[::-1]) / 80)
    noise *= ramp
    return noise + rng.normal(0, .004, n)


def utterance(symbols, seed):
    """Join independently varied tokens with quiet gaps; return PCM and gold end sample."""
    rng = np.random.default_rng(seed)
    parts = [rng.normal(0, .004, 400)]
    for symbol in symbols:
        parts.extend([diagnostic_token(symbol, rng), rng.normal(0, .004, 560)])
    end = sum(map(len, parts)) - 560 if symbols else 0
    parts.append(rng.normal(0, .004, 2400))
    return np.concatenate(parts), end


@dataclass(frozen=True)
class AcousticModel:
    centers: np.ndarray
    centroid: np.ndarray

    def classify(self, frame, baseline=False):
        features, centroid, rms = acoustic_features(frame)
        if rms < .025:
            return BLANK
        distances = abs(self.centroid - centroid) if baseline else np.linalg.norm(
            self.centers - features, axis=1)
        return SYMBOLS[int(np.argmin(distances))]


def fit_acoustic_model():
    """Fit symbol prototypes on single-token training examples, seeds 0–89 only."""
    profiles, centroids = [], []
    for index, symbol in enumerate(SYMBOLS):
        rows = []
        for seed in range(index * 30, (index + 1) * 30):
            x = diagnostic_token(symbol, np.random.default_rng(seed))
            rows.extend(acoustic_features(x[i:i+FRAME])
                        for i in range(FRAME, len(x)-2*FRAME, HOP))
        profiles.append(np.mean([r[0] for r in rows], axis=0))
        centroids.append(np.mean([r[1] for r in rows]))
    return AcousticModel(np.array(profiles), np.array(centroids))


def ctc_collapse(path):
    """Greedy CTC-style alignment collapse: merge adjacent repeats, then drop blank."""
    previous = None
    output = []
    for symbol in path:
        if symbol != previous and symbol != BLANK:
            output.append(symbol)
        previous = symbol
    return "".join(output)


@dataclass(frozen=True)
class Transcript:
    text: str
    final: bool
    sample: int


class StreamRecognizer:
    """Single-utterance, causal frame consumer with quiet-gap endpointing.

    A complete frame emits one hard acoustic label, a three-frame majority
    smooths spurious transitions with 10 ms lookahead, and CTC collapse yields
    token output. This uses neither CTC training nor a language model.
    """
    def __init__(self, model, endpoint_ms=150, baseline=False):
        if not isinstance(endpoint_ms, int) or endpoint_ms < 20 or endpoint_ms % 10:
            raise ValueError("Endpoint must be a multiple of 10 ms, at least 20 ms")
        self.model = model
        self.endpoint_frames = endpoint_ms // 10
        self.baseline = baseline
        self.buffer = np.empty(0)
        self.samples = 0
        self.path = []
        self.raw = [BLANK]
        self.quiet = 0
        self.started = False
        self.final = False
        self.text = ""

    def _consume(self, symbol):
        self.path.append(symbol)
        self.quiet = self.quiet + 1 if symbol == BLANK else 0
        self.started |= symbol != BLANK
        text = ctc_collapse(self.path)
        if self.started and self.quiet >= self.endpoint_frames:
            self.final = True
            self.text = text
            return Transcript(text, True, self.samples + FRAME - HOP)
        if text != self.text:
            self.text = text
            return Transcript(text, False, self.samples + FRAME - HOP)
        return None

    def push(self, chunk, sample_rate=RATE):
        chunk = pcm(chunk, sample_rate)
        if self.final:
            return []
        self.buffer = np.concatenate((self.buffer, chunk))
        events = []
        while len(self.buffer) >= FRAME:
            self.raw.append(self.model.classify(self.buffer[:FRAME], self.baseline))
            self.buffer = self.buffer[HOP:]
            self.samples += HOP
            if len(self.raw) == 3:
                a, b, c = self.raw
                event = self._consume(a if a == c else b)
                self.raw.pop(0)
                if event:
                    events.append(event)
                if self.final:
                    self.buffer = np.empty(0)
                    break
        return events

    def finish(self):
        """Explicit end of stream; no padding of incomplete frames."""
        if self.final:
            return []
        self.final = True
        # Flush the last complete label without inventing future audio.
        if len(self.raw) == 2:
            self.path.append(self.raw[-1])
        self.text = ctc_collapse(self.path)
        self.buffer = np.empty(0)
        return [Transcript(self.text, True, self.samples + FRAME - HOP if self.samples else 0)]


def recognize(model, samples, chunk_size=137, **options):
    if not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("Positive integer chunk_size required")
    stream = StreamRecognizer(model, **options)
    events = []
    for offset in range(0, len(samples), chunk_size):
        events.extend(stream.push(samples[offset:offset+chunk_size]))
    events.extend(stream.finish())
    return events


def edit_distance(gold, predicted):
    row = list(range(len(predicted) + 1))
    for i, g in enumerate(gold, 1):
        next_row = [i]
        for j, p in enumerate(predicted, 1):
            next_row.append(min(row[j] + 1, next_row[-1] + 1, row[j-1] + (g != p)))
        row = next_row
    return row[-1]


# Fixed evaluation vocabulary and sequences, including adjacent repeats.
# These randomized waveforms never enter prototype fitting.
HELD_OUT = ("ABC", "BCA", "CAB", "AAB", "CCA", "BBC", "ACB", "CBA",
            "ABA", "BCB", "ACC", "BAA", "CBC", "AAC", "CCB", "BBA")


def evaluate(model, endpoint_ms=150, baseline=False):
    exact = errors = tokens = 0
    delays = []
    for seed in range(1000, 1004):
        for index, gold in enumerate(HELD_OUT):
            x, end = utterance(gold, seed * 100 + index)
            events = recognize(model, x, endpoint_ms=endpoint_ms, baseline=baseline)
            predicted = events[-1].text
            exact += predicted == gold
            errors += edit_distance(gold, predicted)
            tokens += len(gold)
            # A negative delay denotes a premature final, not improved latency.
            delays.append((events[-1].sample - end) / RATE * 1000)
    return {"exact": exact, "utterances": 64, "token_error_rate": errors / tokens,
            "mean_endpoint_delay_ms": float(np.mean(delays)),
            "premature_finals": sum(delay < 0 for delay in delays)}

