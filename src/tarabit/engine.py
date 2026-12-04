"""Orchestrate one local WAV conversion."""

from collections.abc import Callable
from pathlib import Path

from .audio import read_wav, write_wav
from .pitch import PitchSettings, track_pitch
from .representation import PitchTrack
from .synthesis import SynthesisSettings, render
from .voicing import bridge_short_gaps


def require_distinct_paths(source: Path, destination: Path) -> None:
    if source.resolve() == destination.resolve() or (
        destination.exists() and source.exists() and source.samefile(destination)
    ):
        raise ValueError("input and output must be different files")


def convert(
    source: Path,
    destination: Path,
    *,
    pitch: PitchSettings = PitchSettings(),
    synthesis: SynthesisSettings = SynthesisSettings(),
    bridge_gaps_ms: float = 0,
    check_cancelled: Callable[[], None] | None = None,
) -> PitchTrack:
    require_distinct_paths(source, destination)
    if check_cancelled is not None:
        check_cancelled()
    sample_rate, samples = read_wav(source)
    analysis = track_pitch(samples, sample_rate, pitch, check_cancelled=check_cancelled)
    del samples
    render_track = bridge_short_gaps(analysis, bridge_gaps_ms, check_cancelled=check_cancelled)
    output = render(render_track, synthesis, check_cancelled=check_cancelled)
    if check_cancelled is not None:
        check_cancelled()
    write_wav(destination, sample_rate, output)
    return analysis
