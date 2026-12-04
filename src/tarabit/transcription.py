"""Build editable monophonic notes from continuous pitch and level tracks."""

from collections.abc import Callable

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray
from scipy.signal import find_peaks

from .notes import Note, NoteSequence
from .representation import PitchTrack
from .voicing import bridge_short_gaps

MIN_NOTE_SECONDS = 0.035
CONTEXT_FRAMES = 4
PITCH_STEP_CENTS = 40
STABLE_CONTEXT_CENTS = 35
REATTACK_DB = 8
CURVE_JUMP_CENTS = 250
CURVE_REGISTER_MARGIN_CENTS = 75


def transcribe_notes(
    track: PitchTrack,
    *,
    check_cancelled: Callable[[], None] | None = None,
) -> NoteSequence:
    """Find note events without imposing a pitch or timing grid."""
    working = bridge_short_gaps(track, 20, check_cancelled=check_cancelled)
    voiced = working.voiced
    edges = np.r_[0, (track.centers[:-1] + track.centers[1:] + 1) // 2, track.sample_count]
    minimum = round(track.sample_rate * MIN_NOTE_SECONDS)
    if track.centers.size > 1:
        hop = int(np.median(np.diff(track.centers)))
    else:
        hop = max(1, round(track.sample_rate * 0.005))
    minimum_frames = max(1, round(minimum / hop))
    runs = np.flatnonzero(np.diff(voiced, prepend=False, append=False)).reshape(-1, 2)
    notes = []
    if not runs.size:
        return NoteSequence(track.sample_rate, track.sample_count, ())
    reference_level = max(0.001, float(np.percentile(track.rms[voiced], 95)))

    for first, stop in runs:
        if check_cancelled is not None:
            check_cancelled()
        if edges[stop] - edges[first] < minimum:
            continue
        log_hz = np.log2(working.frequency_hz[first:stop])
        # Replace isolated spikes only when the two surrounding estimates agree.
        middle = (log_hz[2:] + log_hz[:-2]) / 2
        spikes = (
            (np.abs(log_hz[2:] - log_hz[:-2]) * 1200 <= STABLE_CONTEXT_CENTS)
            & (np.abs(log_hz[1:-1] - middle) * 1200 >= 2 * PITCH_STEP_CENTS)
        )
        log_hz[1:-1][spikes] = middle[spikes]

        levels = track.rms[first:stop]
        cuts = _find_cuts(log_hz, levels, minimum_frames)
        for start, end in zip(cuts[:-1], cuts[1:], strict=True):
            if check_cancelled is not None:
                check_cancelled()
            left, right = int(edges[first + start]), int(edges[first + end])
            if right - left < minimum:
                continue
            selected = _supported_curve(log_hz[start:end])
            frequencies = log_hz[start:end][selected]
            basis = float(np.median(frequencies))
            offsets = track.centers[first + start : first + end][selected] - left
            cents = 1200 * (frequencies - basis)
            curve = tuple(
                (int(offset), float(value)) for offset, value in zip(offsets, cents, strict=True)
            )
            level = float(np.percentile(levels[start:end], 85))
            velocity = min(level / reference_level, 1.0) ** 0.6
            notes.append(Note(left, right, 2**basis, velocity, curve))

    return NoteSequence(track.sample_rate, track.sample_count, tuple(notes))


def _supported_curve(log_hz: NDArray[np.float64]) -> NDArray[np.int64]:
    indices = np.arange(log_hz.size)
    jumps = np.flatnonzero(np.abs(np.diff(log_hz)) * 1200 > CURVE_JUMP_CENTS) + 1
    if not jumps.size:
        return indices

    # A note can bend across a wide range. Discard disconnected excursions
    # outside the register of its longest continuous pitch passage.
    passages = np.split(indices, jumps)
    reference = log_hz[max(passages, key=len)]
    margin = CURVE_REGISTER_MARGIN_CENTS / 1200
    low, high = reference.min() - margin, reference.max() + margin
    return np.concatenate([
        passage for passage in passages if low <= np.median(log_hz[passage]) <= high
    ])


def _find_cuts(
    log_hz: NDArray[np.float64], level: NDArray[np.float64], minimum_frames: int,
) -> NDArray[np.int64]:
    n = log_hz.size
    context = CONTEXT_FRAMES
    if n < 2 * max(context, minimum_frames):
        return np.array([0, n], dtype=np.int64)

    width = 2 * context
    hz_windows = sliding_window_view(log_hz, width)
    left, right = hz_windows[:, :context], hz_windows[:, context:]
    pitch_jump = np.abs(np.median(left, axis=1) - np.median(right, axis=1)) * 1200
    stable = (np.ptp(left, axis=1) * 1200 <= STABLE_CONTEXT_CENTS) & (
        np.ptp(right, axis=1) * 1200 <= STABLE_CONTEXT_CENTS
    )
    pitch_strength = np.where(stable, pitch_jump / PITCH_STEP_CENTS, 0)

    level_db = 20 * np.log10(np.maximum(level, 0.001))
    level_windows = sliding_window_view(level_db, width)
    attack = np.median(level_windows[:, context:], axis=1) - np.median(
        level_windows[:, :context], axis=1
    )
    strength = np.zeros(n)
    strength[context : n - context + 1] = np.maximum(pitch_strength, attack / REATTACK_DB)
    strength[:minimum_frames] = 0
    strength[n - minimum_frames + 1 :] = 0
    peaks, _ = find_peaks(strength, height=1, distance=minimum_frames)
    return np.r_[0, peaks, n]
