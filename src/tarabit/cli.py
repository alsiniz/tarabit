"""Tarabit's command-line entry point."""

import argparse
from importlib.metadata import version
from pathlib import Path
import struct
import sys

from scipy.io.wavfile import WavFileWarning

from .engine import convert
from .pitch import PitchSettings
from .synthesis import SynthesisSettings, WAVEFORMS


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="tarabit", description="Convert monophonic WAV audio to chiptune."
    )
    parser.add_argument("input", type=Path, help="source WAV file")
    parser.add_argument("output", type=Path, help="destination for the rendered mono WAV")
    parser.add_argument("--waveform", choices=WAVEFORMS, default="square")
    parser.add_argument("--duty-cycle", type=float, default=0.25, help="pulse width (0.05–0.95)")
    parser.add_argument("--fmin", type=float, default=55.0, help="minimum pitch in Hz")
    parser.add_argument("--fmax", type=float, default=2000.0, help="maximum pitch in Hz")
    parser.add_argument(
        "--bridge-gaps-ms", type=float, default=0,
        help="bridge brief gaps in otherwise continuous pitch up to this many milliseconds",
    )
    parser.add_argument("--version", action="version", version="%(prog)s " + version("tarabit"))
    args = parser.parse_args(argv)
    try:
        convert(
            args.input,
            args.output,
            pitch=PitchSettings(args.fmin, args.fmax),
            synthesis=SynthesisSettings(args.waveform, args.duty_cycle),
            bridge_gaps_ms=args.bridge_gaps_ms,
        )
    except KeyboardInterrupt:
        print("tarabit: cancelled", file=sys.stderr)
        return 130
    except (OSError, ValueError, EOFError, struct.error, WavFileWarning) as exc:
        print(f"tarabit: {exc}", file=sys.stderr)
        return 1
    return 0
