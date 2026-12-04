import numpy as np
import pytest

from tarabit.representation import PitchTrack
from tarabit.synthesis import BLOCK_SIZE, SynthesisSettings, render

RATE = 48000


def constant_track(frequency, level=0.5, samples=RATE):
    return PitchTrack(
        RATE, samples, np.array([0, samples - 1]),
        np.array([frequency, frequency]), np.ones(2), np.full(2, level)
    )


@pytest.mark.parametrize("waveform,duty", [("square", 0.5), ("triangle", 0.5), ("pulse", 0.25)])
def test_harmonics_stay_below_nyquist(waveform, duty):
    f0 = 6000
    track = constant_track(f0)
    signal = render(track, SynthesisSettings(waveform, duty))
    # A steady half-second with an integer number of periods isolates FFT bins.
    spectrum = np.abs(np.fft.rfft(signal[12000:36000]))
    assert spectrum[f0 // 2] > 100
    expected_harmonics = [1, 2, 3] if waveform == "pulse" else [1, 3]
    if waveform == "triangle":
        assert spectrum[3 * f0 // 2] / spectrum[f0 // 2] == pytest.approx(1 / 9, abs=1e-9)
    for harmonic in expected_harmonics:
        assert spectrum[harmonic * f0 // 2] > 10
        spectrum[harmonic * f0 // 2] = 0
    assert np.max(spectrum) < 1e-7


def test_phase_is_continuous_across_render_blocks():
    f0 = 713.3
    track = constant_track(f0, level=0.1)
    signal = render(track, SynthesisSettings("triangle"))
    positions = np.arange(BLOCK_SIZE - 20, BLOCK_SIZE + 20)
    odds = np.arange(1, 65, 2)
    taper = np.clip((0.95 - odds * f0 / (RATE / 2)) / 0.10, 0, 1)
    amplitudes = 8 / (np.pi * odds) ** 2 * taper**2 * (3 - 2 * taper)
    expected = np.cos(2 * np.pi * positions[:, None] * odds * f0 / RATE) @ amplitudes
    np.testing.assert_allclose(signal[positions], 0.85 * np.sqrt(2) * 0.1 * expected, atol=1e-9)


def test_renders_silence_and_limits_peak_deterministically():
    track = PitchTrack(
        RATE, RATE, np.array([0, 10000, 20000, 30000, RATE - 1]),
        np.array([260.2, 280.1, 0, 320, 300]), np.ones(5), np.ones(5)
    )
    settings = SynthesisSettings("pulse", 0.12)
    signal = render(track, settings)
    np.testing.assert_array_equal(signal, render(track, settings))
    assert signal.size == RATE
    assert np.isfinite(signal).all()
    assert np.max(np.abs(signal)) <= 0.950000000000001
    assert not signal[15000:25000].any()
    assert signal[0] == signal[-1] == 0
