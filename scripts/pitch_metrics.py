"""Score estimates against explicitly annotated times within one clip."""

import csv
from pathlib import Path

import numpy as np

from tarabit.representation import PitchTrack

REFERENCE_HEADER = ["time_seconds", "frequency_hz"]
MAX_BOUNDARY_GAP_SECONDS = 0.020
BOUNDARY_MATCH_SECONDS = 0.100
OCTAVE_TOLERANCE_CENTS = 50


def read_reference(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = csv.reader(stream)
        if next(rows, None) != REFERENCE_HEADER:
            raise ValueError(f"{path}: expected CSV header {','.join(REFERENCE_HEADER)}")
        times, frequencies = [], []
        for line, row in enumerate(rows, start=2):
            try:
                time, frequency = row
                times.append(float(time))
                hz = float(frequency) if frequency.strip() else np.nan
                if frequency.strip() and (not np.isfinite(hz) or hz < 0):
                    raise ValueError
                frequencies.append(hz)
            except ValueError as exc:
                raise ValueError(f"{path}:{line}: invalid reference row") from exc
    time = np.array(times)
    if not time.size or not np.isfinite(time).all() or time[0] < 0 or np.any(np.diff(time) <= 0):
        raise ValueError(f"{path}: reference times must be finite, nonnegative and increasing")
    return time, np.array(frequencies)


def score(track: PitchTrack, time: np.ndarray, frequency: np.ndarray) -> dict:
    if time[-1] >= track.sample_count / track.sample_rate:
        raise ValueError("reference time falls outside the clip")
    if np.any(frequency >= track.sample_rate / 2):
        raise ValueError("reference frequency must be below Nyquist")
    centers = track.centers / track.sample_rate
    right = np.searchsorted(centers, time).clip(0, centers.size - 1)
    left = (right - 1).clip(0)
    nearest = np.where(time - centers[left] <= centers[right] - time, left, right)
    estimated = track.frequency_hz[nearest]
    known = np.isfinite(frequency)
    voiced = known & (frequency > 0)
    matched = voiced & (estimated > 0)
    missed = voiced & (estimated == 0)
    spurious = known & ~voiced & (estimated > 0)
    true_positive = int(matched.sum())
    false_positive = int(spurious.sum())
    reference_voiced = int(voiced.sum())
    cents = 1200 * (np.log2(estimated[matched]) - np.log2(frequency[matched]))
    octaves = np.rint(cents / 1200)
    octave_errors = (octaves != 0) & (np.abs(cents - 1200 * octaves) <= OCTAVE_TOLERANCE_CENTS)
    return {
        "reference_rows": int(time.size),
        "ambiguous_rows": int((~known).sum()),
        "reference_voiced": reference_voiced,
        "reference_unvoiced": int((known & ~voiced).sum()),
        "mutually_voiced": true_positive,
        "missed_voiced": int(missed.sum()),
        "spurious_voiced": false_positive,
        "voicing_precision": true_positive / (true_positive + false_positive)
        if true_positive + false_positive else None,
        "voicing_recall": true_positive / reference_voiced if reference_voiced else None,
        "median_absolute_error_cents": _percentile_abs(cents, 50),
        "p95_absolute_error_cents": _percentile_abs(cents, 95),
        "octave_errors": int(octave_errors.sum()),
        "voicing_boundaries": _boundaries(centers, track.voiced, time, voiced, known),
    }


def _percentile_abs(values: np.ndarray, percentile: int) -> float | None:
    return float(np.percentile(np.abs(values), percentile)) if values.size else None


def _boundaries(
    centers: np.ndarray, estimated: np.ndarray,
    reference_times: np.ndarray, reference: np.ndarray, known: np.ndarray,
) -> dict:
    gaps = np.diff(reference_times)
    adjacent = known[:-1] & known[1:] & (gaps <= MAX_BOUNDARY_GAP_SECONDS + 1e-12)
    reference_midpoints = reference_times[:-1] + gaps / 2
    estimated_midpoints = (centers[:-1] + centers[1:]) / 2
    result = {}
    for name, to_voiced in (("onsets", True), ("offsets", False)):
        ref_change = adjacent & (reference[:-1] != reference[1:]) & (reference[1:] == to_voiced)
        estimated_change = (estimated[:-1] != estimated[1:]) & (estimated[1:] == to_voiced)
        targets = reference_midpoints[ref_change]
        proposals = estimated_midpoints[estimated_change]
        errors_ms = []
        first_unused = 0
        for target in targets:
            right = int(np.searchsorted(proposals, target))
            if first_unused == proposals.size:
                break
            # Match the nearest same-direction transition and advance past it.
            left = max(first_unused, right - 1)
            right = min(max(first_unused, right), proposals.size - 1)
            nearest = min((left, right), key=lambda i: abs(proposals[i] - target))
            delta = proposals[nearest] - target
            if abs(delta) <= BOUNDARY_MATCH_SECONDS:
                errors_ms.append(delta * 1000)
                first_unused = nearest + 1
        errors = np.array(errors_ms)
        result[name] = {
            "reference_count": int(targets.size),
            "matched_count": int(errors.size),
            "median_signed_error_ms": float(np.median(errors)) if errors.size else None,
            "median_absolute_error_ms": _percentile_abs(errors, 50),
        }
    return result
