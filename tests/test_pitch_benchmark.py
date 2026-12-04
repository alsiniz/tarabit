from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from scipy.io import wavfile

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_pitch.py"


def _run(*args):
    return subprocess.run(
        [sys.executable, str(SCRIPT), *map(str, args)],
        capture_output=True, text=True, check=False,
    )


def test_synthetic_benchmark_reports_pitch_voicing_and_boundaries(tmp_path):
    output = tmp_path / "results"
    run = _run("--synthetic", "--output", output)
    assert run.returncode == 0, run.stderr
    report = json.loads((output / "report.json").read_text())
    clip = report["clips"][0]
    scores = clip["scores"]
    assert report["tracker"] == {"name": "yin"}
    assert scores["reference_rows"] == 1320
    assert scores["missed_voiced"] == 0
    assert scores["p95_absolute_error_cents"] < 3
    assert scores["voicing_boundaries"]["onsets"]["matched_count"] == 5
    assert scores["voicing_boundaries"]["offsets"]["median_absolute_error_ms"] == pytest.approx(5)
    for filename in ("original.wav", "render.wav"):
        rate, samples = wavfile.read(output / "synthetic" / filename)
        assert rate == 24000
        assert samples.shape == (158400,)
    assert (output / "synthetic" / "reference.csv").is_file()
    assert (output / "synthetic" / "pitch.csv").read_text().splitlines()[0] == (
        "sample,time_seconds,frequency_hz,confidence,rms"
    )


@pytest.fixture()
def fixture(tmp_path):
    rate = 16000
    time = np.arange(rate) / rate
    audio = np.where((time >= 0.25) & (time < 0.65), 0.5 * np.sin(2 * np.pi * 300 * time), 0)
    wav = tmp_path / "source.wav"
    wavfile.write(wav, rate, (32767 * audio).astype(np.int16))
    digest = sha256(wav.read_bytes()).hexdigest()
    manifest = tmp_path / "manifest.toml"
    manifest.write_text(f"""
[[clip]]
id = "test"
audio = "source.wav"
sha256 = "{digest}"
source = "generated tone and silence"
license = "test fixture"
attribution = "Tarabit"
start_seconds = 0.1
end_seconds = 0.9
reference = "reference.csv"
""")
    return manifest, tmp_path / "reference.csv"


def test_manifest_uses_clip_relative_time_and_reports_octave_and_voicing_errors(fixture, tmp_path):
    manifest, reference = fixture
    reference.write_text(
        "time_seconds,frequency_hz\n0.05,0\n0.3,150\n0.4,\n0.48,0\n0.73,480\n"
    )
    output = tmp_path / "results"
    run = _run("--manifest", manifest, "--output", output)
    assert run.returncode == 0, run.stderr
    clip = json.loads((output / "report.json").read_text())["clips"][0]
    scores = clip["scores"]
    assert (clip["start_sample"], clip["end_sample_exclusive"]) == (1600, 14400)
    assert scores["octave_errors"] == scores["ambiguous_rows"] == 1
    assert scores["missed_voiced"] == scores["spurious_voiced"] == 1
    assert scores["voicing_precision"] == scores["voicing_recall"] == 0.5
    assert scores["voicing_boundaries"]["onsets"]["reference_count"] == 0


@pytest.mark.parametrize(("problem", "message"), [
    ("hash", "SHA-256"),
    ("time", "falls outside the clip"),
])
def test_invalid_fixture_leaves_no_published_output(fixture, tmp_path, problem, message):
    manifest, reference = fixture
    reference.write_text("time_seconds,frequency_hz\n0.81,300\n")
    if problem == "hash":
        with (tmp_path / "source.wav").open("ab") as stream:
            stream.write(b"extra")
    output = tmp_path / "results"
    run = _run("--manifest", manifest, "--output", output)
    assert run.returncode == 1
    assert message in run.stderr and "Traceback" not in run.stderr
    assert not output.exists()


def test_gap_repair_fills_the_held_tone_without_extending_octave_errors(tmp_path):
    output = tmp_path / "voicing"
    run = _run("--synthetic-voicing", "--bridge-gaps-ms", "20", "--output", output)
    assert run.returncode == 0, run.stderr
    clip = json.loads((output / "report.json").read_text())["clips"][0]
    raw, repaired = clip["scores"], clip["render_scores"]
    assert clip["bridged_frames"] == 4
    assert raw["missed_voiced"] == 7 and repaired["missed_voiced"] == 3
    assert raw["octave_errors"] == repaired["octave_errors"] == 5
    assert raw["spurious_voiced"] == repaired["spurious_voiced"]

    directory = output / "synthetic-voicing"
    raw_track = np.loadtxt(directory / "pitch.csv", delimiter=",", skiprows=1)
    effective = np.loadtxt(directory / "render-pitch.csv", delimiter=",", skiprows=1)
    changes = raw_track[:, 2] != effective[:, 2]
    np.testing.assert_allclose(raw_track[changes, 1], [0.86, 0.865, 0.87, 0.875])

    cli_output = tmp_path / "cli.wav"
    command = subprocess.run(
        [sys.executable, "-m", "tarabit", str(directory / "original.wav"), str(cli_output),
         "--bridge-gaps-ms", "20"],
        capture_output=True, text=True, check=False,
    )
    assert command.returncode == 0, command.stderr
    rate, cli_samples = wavfile.read(cli_output)
    baseline_rate, baseline = wavfile.read(directory / "render-raw.wav")
    assert rate == baseline_rate == 24000
    assert cli_samples.shape == baseline.shape
    interior = slice(round(0.863 * rate), round(0.872 * rate))
    assert not baseline[interior].any()
    assert cli_samples[interior].any()
