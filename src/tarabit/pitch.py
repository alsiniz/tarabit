"""CPU-only YIN-style pitch analysis with centered comparisons."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.fft import irfft, next_fast_len, rfft

from .representation import PitchTrack


@dataclass(frozen=True, slots=True)
class PitchSettings:
    fmin: float = 55.0
    fmax: float = 2000.0

    def validate(self, sample_rate: int) -> None:
        if not 20 <= self.fmin < self.fmax <= sample_rate / 4:
            raise ValueError("require 20 Hz <= fmin < fmax <= sample rate / 4")


def frame_rms(samples: NDArray[np.float64], center: int, hop: int) -> float:
    """Measure level in one hop-sized window centered on a frame."""
    local = samples[max(0, center - hop // 2) : center + (hop + 1) // 2]
    return float(np.sqrt(np.mean(local * local)))


def track_pitch(
    samples: NDArray[np.float64],
    sample_rate: int,
    settings: PitchSettings = PitchSettings(),
    *,
    check_cancelled: Callable[[], None] | None = None,
) -> PitchTrack:
    """Estimate continuous F0, voicing, confidence, and local RMS."""
    settings.validate(sample_rate)
    samples = np.asarray(samples, dtype=np.float64)
    if (
        samples.ndim != 1
        or not samples.size
        or not np.all(np.isfinite(samples))
        or samples.min() < -1
        or samples.max() > 1
    ):
        raise ValueError("pitch analysis requires nonempty finite mono audio within full scale")

    hop = max(1, round(sample_rate * 0.005))
    min_lag = int(sample_rate / settings.fmax)
    max_lag = int(np.ceil(sample_rate / settings.fmin))
    half_window = max(round(sample_rate * 0.02), (3 * max_lag + 1) // 2)
    window_size = 2 * half_window + 1
    fft_size = next_fast_len(2 * window_size - 1, real=True)
    centers = np.arange(0, samples.size, hop, dtype=np.int64)
    frequency_hz = np.zeros(centers.size)
    confidence = np.zeros(centers.size)
    rms = np.zeros(centers.size)
    lags = np.arange(1, max_lag + 2)

    for i, center in enumerate(centers):
        if check_cancelled is not None:
            check_cancelled()
        rms[i] = frame_rms(samples, center, hop)
        if rms[i] < 0.001:
            continue

        # Shrink symmetrically at the edges. Padding would bias the difference.
        radius = min(half_window, center, samples.size - 1 - center)
        frame = samples[center - radius : center + radius + 1]
        last_lag = min(max_lag, (frame.size - 1) // 2 - 1)
        if last_lag < min_lag:
            continue
        frequency_hz[i], confidence[i] = _estimate(
            frame, lags[: last_lag + 1], min_lag, fft_size, sample_rate, settings
        )

    return PitchTrack(sample_rate, samples.size, centers, frequency_hz, confidence, rms)


def _estimate(
    frame: NDArray[np.float64],
    lags: NDArray[np.int64],
    min_lag: int,
    fft_size: int,
    sample_rate: int,
    settings: PitchSettings,
) -> tuple[float, float]:
    frame = frame - frame.mean()
    energy = np.concatenate(([0.0], np.cumsum(frame * frame)))
    if energy[-1] < 1e-12:
        return 0.0, 0.0

    spectrum = rfft(frame, fft_size)
    autocorrelation = irfft(spectrum.real**2 + spectrum.imag**2, fft_size)[lags]
    # Compare overlapping pairs, dividing by their count to give every lag
    # equal weight. Both halves of each comparison share the frame midpoint.
    difference = energy[-1] - energy[lags] + energy[frame.size - lags]
    difference = np.maximum(difference - 2 * autocorrelation, 0) / (frame.size - lags)
    running_sum = np.cumsum(difference)
    if running_sum[-1] == 0:
        return 0.0, 0.0
    normalized = np.ones(lags.size + 1)
    np.divide(
        lags * difference,
        running_sum,
        out=normalized[1:],
        where=running_sum > 0,
    )
    candidates = np.flatnonzero(
        (difference[1:-1] < difference[:-2])
        & (difference[1:-1] <= difference[2:])
    ) + 2
    best_confidence = 0.0
    for lag in candidates[candidates >= min_lag]:
        left, center, right = difference[lag - 2 : lag + 1]
        offset = (left - right) / (2 * (left + right - 2 * center))
        frequency = sample_rate / (lag + offset)
        # Allow sub-sample estimation error at the range edges without
        # snapping the estimated pitch to a configured boundary.
        if not settings.fmin * 0.998 <= frequency <= settings.fmax * 1.002:
            continue
        left, center, right = normalized[lag - 1 : lag + 2]
        refined_difference = center + (right - left) * offset / 2
        refined_difference += (left + right - 2 * center) * offset**2 / 2
        quality = float(np.clip(1 - refined_difference, 0, 1))
        best_confidence = max(best_confidence, quality)
        if quality >= 0.78:
            return frequency, quality
    return 0.0, best_confidence
