"""Phase-continuous additive synthesis with a Nyquist guard band."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from .representation import PitchTrack

Waveform = Literal["square", "triangle", "pulse"]
WAVEFORMS = ("square", "triangle", "pulse")
BLOCK_SIZE = 16384
MAX_HARMONICS = 64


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
    nyquist = track.sample_rate / 2
    harmonics = np.arange(1, MAX_HARMONICS + 1)
    if settings.waveform == "triangle":
        harmonics = harmonics[::2]
        coefficients = 8 / (np.pi * harmonics) ** 2
    else:
        duty = 0.5 if settings.waveform == "square" else settings.duty_cycle
        if duty == 0.5:
            harmonics = harmonics[::2]
        coefficients = 4 * np.sin(np.pi * harmonics * duty) / (np.pi * harmonics)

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
        centers = bounds[first:stop]
        log_frequencies = np.log2(track.frequency_hz[first:stop])
        levels = 0.85 * np.sqrt(2) * track.rms[first:stop]
        phase_start = 0.0

        for start in range(start_sample, stop_sample, BLOCK_SIZE):
            if check_cancelled is not None:
                check_cancelled()
            end = min(start + BLOCK_SIZE, stop_sample)
            positions = np.arange(start, end)
            frequency = np.exp2(np.interp(positions, centers, log_frequencies))
            cycles = np.cumsum(frequency / track.sample_rate)
            phase = 2 * np.pi * (phase_start + np.concatenate(([0.0], cycles[:-1])))
            phase_start = (phase_start + cycles[-1]) % 1

            block = output[start:end]
            harmonic_limit = 0.95 * nyquist / frequency.min()
            for harmonic, coefficient in zip(harmonics, coefficients, strict=True):
                if harmonic >= harmonic_limit:
                    break
                normalized_frequency = harmonic * frequency / nyquist
                taper = np.clip((0.95 - normalized_frequency) / 0.10, 0, 1)
                # Smooth the removal of partials as they approach Nyquist.
                taper *= taper * (3 - 2 * taper)
                block += coefficient * np.cos(harmonic * phase) * taper

            fade_distance = np.minimum(positions - start_sample, stop_sample - 1 - positions)
            fade = 0.5 - 0.5 * np.cos(np.pi * np.minimum(fade_distance / fade_samples, 1))
            block *= fade * np.interp(positions, centers, levels)

    peak = np.max(np.abs(output))
    if peak > 0.95:
        output *= 0.95 / peak
    return output
