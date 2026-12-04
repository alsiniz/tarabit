"""Generate original synthetic audio, render it through the CLI, and measure F0."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.io import wavfile

from tarabit.audio import read_wav, write_wav
from tarabit.pitch import track_pitch

RATE = 24000
ROOT_HZ = 240.0
DURATION = 6.6


def make_phrase() -> tuple[np.ndarray, np.ndarray, dict[str, slice]]:
    target = np.zeros(round(RATE * DURATION))
    amplitude = np.zeros_like(target)
    regions = {}

    def add(name, start, end, contour, gain=0.52):
        left, right = (round(seconds * RATE) for seconds in (start, end))
        duration = right - left
        progress = np.arange(duration) / duration
        target[left:right] = ROOT_HZ * np.exp2(contour(progress) / 1200)
        edge = np.minimum(np.arange(duration), np.arange(duration)[::-1])
        attack = np.sin(np.pi / 2 * np.minimum(edge / (0.02 * RATE), 1)) ** 2
        amplitude[left:right] = gain * attack * (0.86 + 0.14 * np.sin(np.pi * progress))
        regions[name] = slice(left, right)

    add("root", 0.30, 1.15, lambda t: 0)
    add("neutral_third_347_cents", 1.35, 2.20, lambda t: 347)
    add("quarter_tone_50_cents", 2.42, 3.00, lambda t: 50, gain=0.44)
    add("vibrato", 3.00, 3.85, lambda t: 347 + 26 * np.sin(2 * np.pi * 4 * t))
    add("glide", 4.02, 4.89, lambda t: 95 + 425 * t)
    add("melisma_rise", 5.05, 5.41, lambda t: 170 + 220 * (0.5 - 0.5 * np.cos(np.pi * t)))
    add("melisma_turn", 5.41, 5.75, lambda t: 390 - 135 * np.sin(np.pi / 2 * t))
    add("melisma_fall", 5.75, 6.27, lambda t: 255 - 193 * t, gain=0.38)
    phase = 2 * np.pi * np.cumsum(target) / RATE
    audio = amplitude * (
        np.sin(phase) + 0.30 * np.sin(2 * phase + 0.4) + 0.12 * np.sin(3 * phase)
    )
    return audio, target, regions


def make_voicing_phrase() -> tuple[np.ndarray, np.ndarray]:
    """Generate isolated phase interference, a competing pluck and short rests."""
    time = np.arange(2 * RATE) / RATE
    target = 238.7 * np.exp2(9 * np.sin(2 * np.pi * 3.3 * time) / 1200)
    phase = 2 * np.pi * np.cumsum(target) / RATE
    active = (time >= 0.15) & (time < 1.85) & ~((time >= 1.5) & (time < 1.515))
    signal = (0.26 * np.sin(phase) + 0.065 * np.sin(2 * phase + 0.4)) * active
    interference = signal.copy()
    start = round(0.85 * RATE)
    end = start + round(0.035 * RATE)
    interference[start:end] *= -0.235

    pluck = np.arange(round(0.010 * RATE)) / RATE
    signal[start : start + pluck.size] += (
        0.35 * np.sin(2 * np.pi * 317.64 * pluck) * np.exp(-48 * pluck)
    )
    known = np.where(active, target, 0)
    return np.concatenate((interference, signal)), np.tile(known, 2)


def measure_pitch(source: Path, target: np.ndarray, regions: dict[str, slice]) -> dict:
    rate, audio = read_wav(source)
    track = track_pitch(audio, rate)
    known = target[track.centers]
    summary = {}
    measured_hz = {}
    margin = round(0.05 * rate)
    for name, region in regions.items():
        interior = (track.centers >= region.start + margin) & (
            track.centers < region.stop - margin
        )
        voiced = interior & track.voiced
        cents = 1200 * np.log2(track.frequency_hz[voiced] / known[voiced])
        measured_hz[name] = float(np.median(track.frequency_hz[voiced]))
        summary[name] = {
            "voiced_frames": int(voiced.sum()),
            "reference_frames": int(interior.sum()),
            "mean_absolute_error_cents": round(float(np.mean(np.abs(cents))), 4),
            "p95_absolute_error_cents": round(float(np.percentile(np.abs(cents), 95)), 4),
        }
    summary["measured_neutral_third_cents"] = round(
        1200 * np.log2(measured_hz["neutral_third_347_cents"] / measured_hz["root"]), 4
    )
    silence = known == 0
    summary["silent_frames_marked_voiced"] = int((silence & track.voiced).sum())
    summary["reference_silent_frames"] = int(silence.sum())
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=Path("demo"))
    directory = parser.parse_args().directory
    directory.mkdir(parents=True, exist_ok=True)
    source = directory / "input.wav"
    audio, target, regions = make_phrase()
    write_wav(source, RATE, audio)

    outputs = {}
    for waveform in ("square", "triangle", "pulse"):
        destination = directory / f"{waveform}.wav"
        subprocess.run(
            [sys.executable, "-m", "tarabit", str(source), str(destination),
             "--waveform", waveform],
            check=True,
        )
        rate, pcm = wavfile.read(destination)
        if rate != RATE or pcm.shape != audio.shape or pcm.dtype != np.int16:
            raise RuntimeError(f"unexpected format or timing for {destination}")
        with destination.open("rb") as stream:
            sha256 = file_digest(stream, "sha256").hexdigest()
        outputs[destination.name] = {
            "peak_full_scale": round(float(np.max(np.abs(pcm.astype(float))) / 32767), 4),
            "sha256": sha256,
        }

    report = {
        "duration_seconds": audio.size / RATE,
        "samples": int(audio.size),
        "sample_rate_hz": RATE,
        "analysis": measure_pitch(source, target, regions),
        "renders": outputs,
    }
    report_path = directory / "measurements.json"
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote four WAV files and {report_path}")


if __name__ == "__main__":
    main()
