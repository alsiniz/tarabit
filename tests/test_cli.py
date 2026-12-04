import struct
import subprocess
import sys

import numpy as np
import pytest
from scipy.io import wavfile

from tarabit.audio import read_wav
from tarabit.engine import convert

RATE = 16000


def cli(*arguments):
    return subprocess.run(
        [sys.executable, "-m", "tarabit", *map(str, arguments)],
        capture_output=True, text=True, check=False
    )


def test_cli_preserves_duration_and_pitch_from_stereo_input(tmp_path):
    source, output = tmp_path / "input.wav", tmp_path / "output.wav"
    frequency = 293.3
    samples = 0.6 * np.sin(2 * np.pi * frequency * np.arange(RATE) / RATE)
    wavfile.write(source, RATE, np.column_stack((samples, 0.7 * samples)).astype(np.float32))
    result = cli(source, output, "--waveform", "pulse", "--duty-cycle", 0.3)
    assert result.returncode == 0, result.stderr
    sample_rate, data = wavfile.read(output)
    assert sample_rate == RATE
    assert data.shape == (RATE,)
    assert data.dtype == np.int16
    window = data[1000:-1000] * np.hanning(RATE - 2000)
    bins = np.abs(np.fft.rfft(window, n=16 * RATE))
    assert np.argmax(bins) / 16 == pytest.approx(frequency, abs=0.3)
    assert np.max(np.abs(data)) < 32767


@pytest.mark.parametrize("malformed", ["junk", "truncated", "huge_chunk", "nan"])
def test_malformed_wav_does_not_replace_output(tmp_path, malformed):
    source, output = tmp_path / "input.wav", tmp_path / "output.wav"
    wavfile.write(source, RATE, np.full(100, np.nan if malformed == "nan" else 0, np.float32))
    raw = bytearray(source.read_bytes())
    if malformed == "junk":
        source.write_bytes(b"junk")
    elif malformed == "truncated":
        source.write_bytes(raw[:-1])
    elif malformed == "huge_chunk":
        index = raw.index(b"data")
        struct.pack_into("<I", raw, index + 4, 2**32 - 1)
        source.write_bytes(raw)
    output.write_bytes(b"original")
    result = cli(source, output)
    assert result.returncode == 1
    assert "tarabit:" in result.stderr and "Traceback" not in result.stderr
    assert output.read_bytes() == b"original"


def test_rejects_input_as_output(tmp_path):
    source = tmp_path / "input.wav"
    wavfile.write(source, RATE, np.arange(400, dtype=np.int16))
    original = source.read_bytes()
    link = tmp_path / "hardlink.wav"
    link.hardlink_to(source)
    assert cli(source, link).returncode == 1
    assert source.read_bytes() == original


def test_cooperative_cancellation_keeps_existing_output(tmp_path):
    source, output = tmp_path / "input.wav", tmp_path / "output.wav"
    wavfile.write(source, RATE, np.zeros(RATE, dtype=np.int16))
    output.write_bytes(b"original")

    checks = 0

    def cancel():
        nonlocal checks
        checks += 1
        if checks == 5:
            raise InterruptedError("cancelled")

    with pytest.raises(InterruptedError, match="cancelled"):
        convert(source, output, check_cancelled=cancel)
    assert output.read_bytes() == b"original"


def test_unsigned_8_bit_pcm_and_final_odd_data_chunk(tmp_path):
    source = tmp_path / "pcm.wav"
    wavfile.write(source, RATE, np.array([0, 128, 255], dtype=np.uint8))
    rate, data = read_wav(source)
    assert rate == RATE
    np.testing.assert_array_equal(data, [-1, 0, 127 / 128])


def test_float_downmix_cannot_overflow(tmp_path):
    source = tmp_path / "loud.wav"
    wavfile.write(source, RATE, np.full((10, 2), np.finfo(np.float64).max))
    _, data = read_wav(source)
    np.testing.assert_array_equal(data, np.ones(10))


def test_short_audio_keeps_its_duration(tmp_path):
    source, output = tmp_path / "short.wav", tmp_path / "output.wav"
    wavfile.write(source, RATE, np.array([1000], dtype=np.int16))
    convert(source, output)
    rate, data = wavfile.read(output)
    assert rate == RATE
    np.testing.assert_array_equal(data, [0])
