import numpy as np
import pytest

from tarabit.representation import PitchTrack
from tarabit.voicing import bridge_short_gaps


def _track(frequency=None, gap_level=0.15):
    centers = np.array([0, 80, 160, 240, 300, 400, 490, 560, 640, 720])
    if frequency is None:
        frequency = [238.7] * 4 + [0, 0] + [243.5] * 4
    rms = np.full(centers.size, 0.16)
    rms[4:6] = gap_level
    return PitchTrack(16000, 800, centers, np.array(frequency), np.full(10, 0.8), rms)


def test_bridge_uses_sample_times_and_preserves_raw_analysis():
    track = _track()
    repaired = bridge_short_gaps(track, 20)
    positions = (track.centers[4:6] - 240) / (490 - 240)
    expected = 238.7 * (243.5 / 238.7) ** positions
    np.testing.assert_allclose(repaired.frequency_hz[4:6], expected, rtol=1e-12)
    np.testing.assert_array_equal(repaired.frequency_hz[track.voiced], track.frequency_hz[track.voiced])
    np.testing.assert_array_equal(repaired.confidence, track.confidence)
    np.testing.assert_array_equal(repaired.rms, track.rms)
    np.testing.assert_array_equal(track.frequency_hz[4:6], [0, 0])
    assert repaired.sample_count == track.sample_count


@pytest.mark.parametrize("max_gap_ms", [0, 9])
def test_bridge_leaves_gaps_outside_the_duration_budget(max_gap_ms):
    track = _track()
    assert bridge_short_gaps(track, max_gap_ms) is track


@pytest.mark.parametrize("gap_level", [0, 0.05, 0.47])
def test_bridge_preserves_a_rest_quiet_gap_or_strong_transient(gap_level):
    track = _track(gap_level=gap_level)
    assert bridge_short_gaps(track, 20) is track


@pytest.mark.parametrize("frequency", [
    [238.7, 238.7, 238.7, 119.35, 0, 0, 119.35, 238.7, 238.7, 238.7],
    [238.7] * 4 + [0, 0] + [260.0] * 4,
    [0, 0, 0, 238.7, 0, 0, 238.7, 238.7, 238.7, 238.7],
])
def test_bridge_requires_continuous_stable_pitch_context(frequency):
    track = _track(frequency)
    assert bridge_short_gaps(track, 20) is track


@pytest.mark.parametrize("duration", [-1, float("nan"), float("inf")])
def test_bridge_rejects_invalid_duration(duration):
    with pytest.raises(ValueError, match="finite and nonnegative"):
        bridge_short_gaps(_track(), duration)
