import numpy as np
import pytest

from tarabit.pitch import PitchSettings, track_pitch

RATE = 24000


def tone(frequency: float, duration: float = 0.55) -> np.ndarray:
    time = np.arange(round(RATE * duration)) / RATE
    return 0.5 * np.sin(2 * np.pi * frequency * time)


@pytest.mark.parametrize("offset", [37.2, 50.0, 350.0, 379.6])
def test_tracks_microtonal_intervals_in_hz(offset):
    root = 233.7
    target = root * 2 ** (offset / 1200)
    root_track = track_pitch(tone(root), RATE)
    target_track = track_pitch(tone(target), RATE)
    root_hz = np.median(root_track.frequency_hz[10:-10])
    target_hz = np.median(target_track.frequency_hz[10:-10])
    assert 1200 * np.log2(root_hz / root) == pytest.approx(0, abs=1)
    assert 1200 * np.log2(target_hz / root_hz) == pytest.approx(offset, abs=1)


def test_preserves_glide_and_vibrato():
    t = np.arange(RATE) / RATE
    cents = 320 * t + 31 * np.sin(2 * np.pi * 5 * t)
    hz = 255 * np.exp2(cents / 1200)
    signal = 0.5 * np.sin(2 * np.pi * np.cumsum(hz) / RATE)
    track = track_pitch(signal, RATE)
    interior = slice(10, -10)
    error = 1200 * np.log2(track.frequency_hz[interior] / hz[track.centers[interior]])
    assert np.max(np.abs(error)) < 7
    assert np.sqrt(np.mean(error**2)) < 4


def test_uses_fundamental_with_a_dominant_second_harmonic():
    f0 = 146.9
    samples = 0.35 * tone(f0) + tone(2 * f0) + 0.3 * tone(3 * f0)
    track = track_pitch(samples, RATE)
    error = 1200 * np.log2(track.frequency_hz[10:-10] / f0)
    assert np.max(np.abs(error)) < 3


def test_silence_and_unvoiced_noise_stay_unvoiced():
    rng = np.random.default_rng(100)
    audio = np.concatenate([tone(310), np.zeros(RATE // 2), rng.normal(0, 0.1, RATE // 2)])
    track = track_pitch(audio, RATE)
    assert np.all(track.voiced[10:95])
    silence = (track.centers > RATE * 0.60) & (track.centers < RATE)
    assert np.all(track.rms[silence] == 0)
    assert not track.voiced[track.centers > RATE * 0.58].any()


def test_rejects_invalid_settings_and_audio():
    with pytest.raises(ValueError, match="fmin"):
        track_pitch(tone(280), RATE, PitchSettings(300, 200))
    with pytest.raises(ValueError, match="finite"):
        track_pitch(np.array([0.0, np.nan]), RATE)


def test_track_keeps_raw_frame_arrays_read_only():
    track = track_pitch(tone(275.5), RATE)
    with pytest.raises(ValueError, match="read-only"):
        track.frequency_hz[3] = 300


@pytest.mark.parametrize("rate", [8000, RATE])
def test_range_edge_does_not_halve_the_fundamental(rate):
    f0 = 2000
    t = np.arange(rate // 2) / rate
    track = track_pitch(0.5 * np.sin(2 * np.pi * f0 * t), rate)
    np.testing.assert_allclose(track.frequency_hz[12:-12], f0, atol=1.5)
