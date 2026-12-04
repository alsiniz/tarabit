"""Non-destructive repair of short voicing gaps inside a continuous pitch."""

from collections.abc import Callable
from dataclasses import replace
from math import isfinite, log2

import numpy as np

from .representation import PitchTrack

ANCHOR_FRAMES = 4
MAX_ANCHOR_DISTANCE_CENTS = 50
MAX_LEVEL_RATIO = 2.0


def bridge_short_gaps(
    track: PitchTrack,
    max_gap_ms: float,
    *,
    check_cancelled: Callable[[], None] | None = None,
) -> PitchTrack:
    """Interpolate log-Hz inside eligible gaps, keeping the raw track intact."""
    if not isfinite(max_gap_ms) or max_gap_ms < 0:
        raise ValueError("gap duration must be finite and nonnegative")
    if max_gap_ms == 0:
        return track

    unvoiced = ~track.voiced
    gaps = np.flatnonzero(np.diff(unvoiced, prepend=False, append=False)).reshape(-1, 2)
    centers = track.centers
    frequency = None
    for first, stop in gaps:
        if check_cancelled is not None:
            check_cancelled()
        if first < ANCHOR_FRAMES or stop + ANCHOR_FRAMES > centers.size:
            continue

        left, right = first - 1, stop
        start_sample = (centers[left] + centers[first] + 1) // 2
        stop_sample = (centers[stop - 1] + centers[right] + 1) // 2
        if 1000 * (stop_sample - start_sample) / track.sample_rate > max_gap_ms:
            continue

        before = track.frequency_hz[first - ANCHOR_FRAMES : first]
        after = track.frequency_hz[stop : stop + ANCHOR_FRAMES]
        lowest = min(before.min(), after.min())
        highest = max(before.max(), after.max())
        if lowest == 0 or (log2(highest) - log2(lowest)) * 1200 > MAX_ANCHOR_DISTANCE_CENTS:
            continue

        quiet, loud = sorted((track.rms[left], track.rms[right]))
        levels = track.rms[first:stop]
        if (
            quiet == 0
            or levels.min() < quiet / MAX_LEVEL_RATIO
            or levels.max() > loud * MAX_LEVEL_RATIO
        ):
            continue

        if frequency is None:
            frequency = track.frequency_hz.copy()
        fraction = (centers[first:stop] - centers[left]) / (centers[right] - centers[left])
        left_log = log2(track.frequency_hz[left])
        right_log = log2(track.frequency_hz[right])
        frequency[first:stop] = np.exp2(left_log + fraction * (right_log - left_log))

    return track if frequency is None else replace(track, frequency_hz=frequency)
