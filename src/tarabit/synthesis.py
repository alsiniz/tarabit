"""Phase-continuous additive synthesis with a Nyquist guard band."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from .notes import NoteSequence
from .representation import PitchTrack

Waveform = Literal["square", "triangle", "pulse"]
WAVEFORMS = ("square", "triangle", "pulse")
BLOCK_SIZE = 16384
MAX_HARMONICS = 64
Partials = tuple[NDArray[np.int64], NDArray[np.float64]]


@dataclass(frozen=True, slots=True)
class SynthesisSettings:
    waveform: Waveform = "square"
    duty_cycle: float = 0.25

    def __post_init__(self) -> None:
        if self.waveform not in WAVEFORMS:
            raise ValueError("waveform must be square, triangle or pulse")
        if not 0.05 <= self.duty_cycle <= 0.95:
            raise ValueError("pulse duty cycle must be between 0.05 and 0.95")


def render(
    track: PitchTrack,
    settings: SynthesisSettings = SynthesisSettings(),
    *,
    check_cancelled: Callable[[], None] | None = None,
) -> NDArray[np.float64]:
    """Render one voice at the input sample rate for the original duration."""
    output = np.zeros(track.sample_count)
    voiced = track.voiced
    transitions = np.flatnonzero(np.diff(voiced, prepend=False, append=False))
    fade_samples = max(1, round(track.sample_rate * 0.004))
    partials = _partials(settings)

    if check_cancelled is not None:
        check_cancelled()
    for first, stop in transitions.reshape(-1, 2):
        bounds = track.centers
        start_sample = (bounds[first - 1] + bounds[first] + 1) // 2 if first else 0
        stop_sample = (
            (bounds[stop - 1] + bounds[stop] + 1) // 2
            if stop < voiced.size
            else track.sample_count
        )
        voice = output[start_sample:stop_sample]
        centers = bounds[first:stop] - start_sample
        log_frequencies = np.log2(track.frequency_hz[first:stop])
        levels = 0.85 * np.sqrt(2) * track.rms[first:stop]

        def envelope(positions: NDArray[np.int64]) -> NDArray[np.float64]:
            distance = np.minimum(positions, voice.size - 1 - positions)
            return _fade(distance, fade_samples) * np.interp(positions, centers, levels)

        _render_span(voice, track.sample_rate, centers, log_frequencies, partials, envelope,
                     check_cancelled)
    _limit_peak(output)
    return output


def render_notes(
    sequence: NoteSequence,
    settings: SynthesisSettings = SynthesisSettings("pulse", 0.25),
    *,
    check_cancelled: Callable[[], None] | None = None,
) -> NDArray[np.float64]:
    """Render note events with a fresh pluck envelope at each onset."""
    output = np.zeros(sequence.sample_count)
    rate = sequence.sample_rate
    attack = max(1, round(rate * 0.003))
    release = max(1, round(rate * 0.008))
    decay = rate * 0.065
    partials = _partials(settings)

    if check_cancelled is not None:
        check_cancelled()
    for note in sequence.notes:
        voice = output[note.start_sample:note.end_sample]
        cents = note.pitch_cents or ((0, 0.0),)
        centers, offsets = zip(*cents, strict=True)
        log_frequencies = np.log2(note.frequency_hz) + np.asarray(offsets) / 1200

        def envelope(positions: NDArray[np.int64]) -> NDArray[np.float64]:
            pluck = 0.12 + 0.88 * np.exp(-positions / decay)
            return (
                0.72 * note.velocity * pluck * _fade(positions, attack)
                * _fade(voice.size - 1 - positions, release)
            )

        _render_span(voice, rate, np.asarray(centers), log_frequencies, partials, envelope,
                     check_cancelled)
    _limit_peak(output)
    return output


def _partials(settings: SynthesisSettings) -> Partials:
    harmonics = np.arange(1, MAX_HARMONICS + 1)
    if settings.waveform == "triangle":
        harmonics = harmonics[::2]
        return harmonics, 8 / (np.pi * harmonics) ** 2

    duty = 0.5 if settings.waveform == "square" else settings.duty_cycle
    if duty == 0.5:
        harmonics = harmonics[::2]
    return harmonics, 4 * np.sin(np.pi * harmonics * duty) / (np.pi * harmonics)


def _fade(distance: NDArray[np.int64], samples: int) -> NDArray[np.float64]:
    return 0.5 - 0.5 * np.cos(np.pi * np.minimum(distance / samples, 1))


def _render_span(
    voice: NDArray[np.float64],
    sample_rate: int,
    centers: NDArray[np.int64],
    log_frequencies: NDArray[np.float64],
    partials: Partials,
    envelope: Callable[[NDArray[np.int64]], NDArray[np.float64]],
    check_cancelled: Callable[[], None] | None,
) -> None:
    nyquist = sample_rate / 2
    phase_start = 0.0
    for start in range(0, voice.size, BLOCK_SIZE):
        if check_cancelled is not None:
            check_cancelled()
        end = min(start + BLOCK_SIZE, voice.size)
        positions = np.arange(start, end)
        frequency = np.exp2(np.interp(positions, centers, log_frequencies))
        cycles = np.cumsum(frequency / sample_rate)
        phase = 2 * np.pi * (phase_start + np.concatenate(([0.0], cycles[:-1])))
        phase_start = (phase_start + cycles[-1]) % 1

        block = voice[start:end]
        harmonic_limit = 0.95 * nyquist / frequency.min()
        for harmonic, coefficient in zip(*partials, strict=True):
            if harmonic >= harmonic_limit:
                break
            normalized_frequency = harmonic * frequency / nyquist
            taper = np.clip((0.95 - normalized_frequency) / 0.10, 0, 1)
            # Smooth the removal of partials as they approach Nyquist.
            taper *= taper * (3 - 2 * taper)
            block += coefficient * np.cos(harmonic * phase) * taper
        block *= envelope(positions)


def _limit_peak(output: NDArray[np.float64]) -> None:
    peak = np.max(np.abs(output))
    if peak > 0.95:
        output *= 0.95 / peak
