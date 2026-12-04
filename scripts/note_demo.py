"""Make an aligned direct-versus-note-driven listening comparison."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

from tarabit.audio import read_wav, write_wav
from tarabit.notes import read_notes, write_notes
from tarabit.pitch import track_pitch
from tarabit.synthesis import SynthesisSettings, render, render_notes
from tarabit.transcription import transcribe_notes


def _phrase() -> tuple[int, np.ndarray, list[dict]]:
    rate = 24000
    root_hz = 233.7
    audio = np.zeros(round(3.3 * rate))
    references = []
    for start, end, cents, bend, strength in (
        (0.15, 0.65, 0, 0, 0.40),
        (0.77, 1.18, 347, 0, 0.48),
        (1.18, 1.59, 397, 0, 0.38),
        (1.73, 2.43, 157, 200, 0.42),
        (2.57, 3.10, 0, 0, 0.31),
    ):
        left, right = round(start * rate), round(end * rate)
        time = np.arange(right - left) / rate
        frequency = root_hz * np.exp2((cents + bend * time / (end - start)) / 1200)
        phase = 2 * np.pi * np.cumsum(frequency) / rate
        envelope = (
            np.minimum(time / 0.004, 1)
            * np.minimum(time[::-1] / 0.010, 1)
            * (0.30 + 0.70 * np.exp(-time / 0.105))
        )
        audio[left:right] = strength * envelope * (np.sin(phase) + 0.25 * np.sin(2 * phase + 0.4))
        references.append({
            "start_seconds": start, "end_seconds": end,
            "start_hz": root_hz * 2 ** (cents / 1200),
            "end_hz": root_hz * 2 ** ((cents + bend) / 1200),
        })
    return rate, audio, references


def prepare(
    output: Path, source: Path | None, start_seconds: float, end_seconds: float | None,
) -> None:
    if output.exists() or output.is_symlink():
        raise ValueError(f"output directory already exists ({output})")
    if source is None:
        if start_seconds != 0 or end_seconds is not None:
            raise ValueError("clip bounds require --input")
        rate, samples, reference = _phrase()
    else:
        rate, samples = read_wav(source)
        reference = None
    duration = samples.size / rate
    stop = duration if end_seconds is None else end_seconds
    if not 0 <= start_seconds < stop <= duration:
        raise ValueError(f"clip bounds must lie within the {duration:g}-second source")
    samples = samples[round(start_seconds * rate) : round(stop * rate)]

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".note-demo-") as temp:
        staging = Path(temp) / "comparison"
        staging.mkdir()
        write_wav(staging / "input.wav", rate, samples)
        rate, samples = read_wav(staging / "input.wav")

        analysis = track_pitch(samples, rate)
        notes = transcribe_notes(analysis)
        notes_path = staging / "notes.json"
        write_notes(notes_path, notes)

        settings = SynthesisSettings("pulse", 0.25)
        write_wav(staging / "direct.wav", rate, render(analysis, settings))
        write_wav(staging / "note-driven.wav", rate, render_notes(read_notes(notes_path), settings))
        transitions = np.count_nonzero(np.diff(analysis.voiced, prepend=False, append=False))
        summary = {
            "source": source.name if source is not None else "generated microtonal phrase",
            "source_start_seconds": start_seconds,
            "duration_seconds": samples.size / rate,
            "sample_rate_hz": rate,
            "direct_voiced_spans": int(transitions // 2),
            "note_events": len(notes.notes),
            "generated_reference_notes": reference,
        }
        (staging / "summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        staging.rename(output)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="new output directory")
    parser.add_argument("--input", type=Path, help="optional source WAV")
    parser.add_argument("--start", type=float, default=0.0, help="clip start in seconds")
    parser.add_argument("--end", type=float, help="clip end in seconds")
    args = parser.parse_args()
    try:
        prepare(args.directory, args.input, args.start, args.end)
    except (OSError, ValueError) as exc:
        print(f"note demo: {exc}", file=sys.stderr)
        return 1
    print(args.directory / "summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
