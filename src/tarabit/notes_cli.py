"""Transcribe monophonic WAVs into editable notes and render note JSON."""

import argparse
from pathlib import Path
import struct
import sys

from scipy.io.wavfile import WavFileWarning

from .audio import read_wav, write_wav
from .engine import require_distinct_paths
from .notes import read_notes, write_notes
from .pitch import PitchSettings, track_pitch
from .synthesis import SynthesisSettings, WAVEFORMS, render_notes
from .transcription import transcribe_notes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="tarabit-notes", description="Transcribe and render monophonic note events."
    )
    subcommands = parser.add_subparsers(dest="command", required=True)
    transcribe = subcommands.add_parser("transcribe", help="transcribe a WAV to note JSON")
    transcribe.add_argument("input", type=Path, help="source mono or stereo WAV")
    transcribe.add_argument("output", type=Path, help="destination note JSON")
    transcribe.add_argument("--fmin", type=float, default=55.0)
    transcribe.add_argument("--fmax", type=float, default=2000.0)

    synthesize = subcommands.add_parser("render", help="render note JSON to a WAV")
    synthesize.add_argument("input", type=Path, help="source note JSON")
    synthesize.add_argument("output", type=Path, help="destination mono WAV")
    synthesize.add_argument("--waveform", choices=WAVEFORMS, default="pulse")
    synthesize.add_argument("--duty-cycle", type=float, default=0.25)
    args = parser.parse_args(argv)

    try:
        require_distinct_paths(args.input, args.output)
        if args.command == "transcribe":
            rate, samples = read_wav(args.input)
            track = track_pitch(samples, rate, PitchSettings(args.fmin, args.fmax))
            write_notes(args.output, transcribe_notes(track))
        else:
            notes = read_notes(args.input)
            wave = render_notes(notes, SynthesisSettings(args.waveform, args.duty_cycle))
            write_wav(args.output, notes.sample_rate, wave)
    except KeyboardInterrupt:
        print("tarabit-notes: cancelled", file=sys.stderr)
        return 130
    except (OSError, ValueError, EOFError, struct.error, WavFileWarning) as exc:
        print(f"tarabit-notes: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
