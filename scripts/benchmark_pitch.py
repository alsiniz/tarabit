"""Run local pitch tracking against a WAV manifest or a generated reference."""

import argparse
import csv
from dataclasses import asdict, dataclass, replace
from hashlib import file_digest
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform
import shutil
import re
import resource
import struct
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import tomllib

import numpy as np
from scipy.io.wavfile import WavFileWarning

from pitch_metrics import REFERENCE_HEADER, read_reference, score
from tarabit.audio import read_wav, write_wav
from tarabit.pitch import PitchSettings, track_pitch
from tarabit.representation import PitchTrack
from tarabit.synthesis import SynthesisSettings, WAVEFORMS, render
from tarabit.voicing import bridge_short_gaps


@dataclass(frozen=True, slots=True)
class Clip:
    id: str
    audio: Path
    sha256: str
    source: str
    license: str
    attribution: str
    start_seconds: float = 0
    end_seconds: float | None = None
    reference: Path | None = None


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load_manifest(path: Path) -> list[Clip]:
    with path.open("rb") as stream:
        records = tomllib.load(stream).get("clip")
    if not isinstance(records, list) or not records:
        raise ValueError("manifest needs at least one [[clip]] entry")
    clips = []
    used_ids = set()
    for record in records:
        try:
            clip = Clip(**record)
            for field in ("id", "audio", "sha256", "source", "license", "attribution"):
                value = getattr(clip, field)
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"{field} must be nonempty text")
            if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", clip.id) or clip.id in used_ids:
                raise ValueError("clip ID must be unique and contain only letters, digits, _ or -")
            if not re.fullmatch(r"[0-9a-f]{64}", clip.sha256):
                raise ValueError("sha256 must contain 64 lowercase hex digits")
            clips.append(replace(
                clip, audio=path.parent / clip.audio,
                reference=path.parent / clip.reference if clip.reference is not None else None,
            ))
            used_ids.add(clip.id)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{path}: invalid clip entry ({exc})") from exc
    return clips


def _synthetic_clip(directory: Path, *, voicing: bool = False) -> Clip:
    from synthetic_demo import RATE, make_phrase, make_voicing_phrase

    if voicing:
        signal, target = make_voicing_phrase()
    else:
        signal, target, _ = make_phrase()
    clip_id = "synthetic-voicing" if voicing else "synthetic"
    audio = directory / f"{clip_id}.wav"
    reference = directory / "reference.csv"
    write_wav(audio, RATE, signal)
    indices = np.arange(0, target.size, round(0.005 * RATE))
    with reference.open("w", newline="", encoding="utf-8") as stream:
        write = csv.writer(stream)
        write.writerow(REFERENCE_HEADER)
        write.writerows(zip(indices / RATE, target[indices], strict=True))
    return Clip(
        clip_id, audio, _sha256(audio), "scripts/synthetic_demo.py",
        "Tarabit generated fixture", "Tarabit", reference=reference,
    )


def _clip_bounds(clip: Clip, rate: int, sample_count: int) -> tuple[int, int]:
    duration = sample_count / rate
    times = (clip.start_seconds, duration if clip.end_seconds is None else clip.end_seconds)
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in times):
        raise ValueError(f"{clip.id}: clip bounds must be finite seconds")
    if not 0 <= times[0] < times[1] <= duration:
        raise ValueError(f"{clip.id}: require 0 <= start < end <= WAV duration ({duration:g} s)")
    start, stop = (round(t * rate) for t in times)
    if start == stop:
        raise ValueError(f"{clip.id}: interval rounds to zero samples")
    return start, stop


def _write_track(path: Path, track: PitchTrack) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        write = csv.writer(stream)
        write.writerow(["sample", "time_seconds", "frequency_hz", "confidence", "rms"])
        write.writerows(zip(
            track.centers, track.centers / track.sample_rate,
            track.frequency_hz, track.confidence, track.rms, strict=True,
        ))


def _run_clip(
    clip: Clip, output: Path, tracker, pitch: PitchSettings, synthesis: SynthesisSettings,
    bridge_gaps_ms: float,
) -> dict:
    rate, samples = read_wav(clip.audio)
    if _sha256(clip.audio) != clip.sha256:
        raise ValueError(f"{clip.id}: WAV SHA-256 does not match manifest")
    start, stop = _clip_bounds(clip, rate, samples.size)
    audio = samples[start:stop].copy()
    del samples
    reference = read_reference(clip.reference) if clip.reference is not None else None
    start_time = perf_counter()
    analysis = tracker(audio, rate, pitch)
    analysis_seconds = perf_counter() - start_time
    metrics = score(analysis, *reference) if reference is not None else None
    render_track = bridge_short_gaps(analysis, bridge_gaps_ms)
    directory = output / clip.id
    directory.mkdir()
    write_wav(directory / "original.wav", rate, audio)
    _write_track(directory / "pitch.csv", analysis)
    write_wav(directory / "render.wav", rate, render(render_track, synthesis))
    report = {
        "id": clip.id,
        "source": clip.source,
        "license": clip.license,
        "attribution": clip.attribution,
        "audio_sha256": clip.sha256,
        "reference_sha256": _sha256(clip.reference) if clip.reference is not None else None,
        "sample_rate_hz": rate,
        "start_sample": start,
        "end_sample_exclusive": stop,
        "duration_seconds": audio.size / rate,
        "analysis_seconds": analysis_seconds,
        "analysis_seconds_per_audio_second": analysis_seconds / (audio.size / rate),
        "pitch_frames": int(analysis.centers.size),
        "voiced_frames": int(analysis.voiced.sum()),
        "scores": metrics,
    }
    if bridge_gaps_ms:
        _write_track(directory / "render-pitch.csv", render_track)
        write_wav(directory / "render-raw.wav", rate, render(analysis, synthesis))
        report["bridged_frames"] = int((render_track.voiced & ~analysis.voiced).sum())
        report["render_scores"] = score(render_track, *reference) if reference is not None else None
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--manifest", type=Path)
    inputs.add_argument("--synthetic", action="store_true")
    inputs.add_argument("--synthetic-voicing", action="store_true")
    parser.add_argument("--output", type=Path, required=True, help="new output directory")
    parser.add_argument("--tracker", choices=["yin", "torchcrepe"], default="yin")
    parser.add_argument("--fmin", type=float, default=55)
    parser.add_argument("--fmax", type=float, default=2000)
    parser.add_argument("--waveform", choices=WAVEFORMS, default="square")
    parser.add_argument("--duty-cycle", type=float, default=0.25)
    parser.add_argument("--bridge-gaps-ms", type=float, default=0)
    args = parser.parse_args(argv)
    try:
        pitch = PitchSettings(args.fmin, args.fmax)
        synthesis = SynthesisSettings(args.waveform, args.duty_cycle)
        tracker = track_pitch
        tracker_details = {"name": "yin"}
        if args.tracker == "torchcrepe":
            from torchcrepe_benchmark import tracker_details_cpu, track_crepe_cpu
            tracker = track_crepe_cpu
            tracker_details = tracker_details_cpu()

        output = args.output
        if output.exists() or output.is_symlink():
            raise ValueError(f"output directory already exists: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent, prefix=".pitch-benchmark-") as temp:
            workspace = Path(temp)
            results = workspace / "results"
            results.mkdir()
            if args.synthetic or args.synthetic_voicing:
                clips = [_synthetic_clip(workspace, voicing=args.synthetic_voicing)]
            else:
                clips = load_manifest(args.manifest)
            report = {
                "schema_version": 1,
                "tracker": tracker_details,
                "pitch": asdict(pitch),
                "synthesis": asdict(synthesis),
                "software": {name: version(name) for name in ("tarabit", "numpy", "scipy")},
                "python": platform.python_version(),
                "platform": platform.platform(),
                "bridge_gaps_ms": args.bridge_gaps_ms,
                "clips": [
                    _run_clip(clip, results, tracker, pitch, synthesis, args.bridge_gaps_ms)
                    for clip in clips
                ],
                "process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            }
            if args.synthetic or args.synthetic_voicing:
                shutil.copyfile(workspace / "reference.csv", results / clips[0].id / "reference.csv")
            (results / "report.json").write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
            results.rename(output)
        print(output / "report.json")
    except (OSError, ValueError, RuntimeError, EOFError, struct.error, csv.Error, WavFileWarning) as exc:
        print(f"pitch benchmark: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
