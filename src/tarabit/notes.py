"""Sample-aligned monophonic note events with continuous pitch curves."""

from dataclasses import asdict, dataclass
import json
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile

MAX_SCORE_BYTES = 64 * 1024**2
SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class Note:
    start_sample: int
    end_sample: int
    frequency_hz: float
    velocity: float
    pitch_cents: tuple[tuple[int, float], ...] = ()

    def __post_init__(self) -> None:
        if (
            type(self.start_sample) is not int
            or type(self.end_sample) is not int
            or not 0 <= self.start_sample < self.end_sample
        ):
            raise ValueError("note start and end must define a positive sample interval")
        if not isfinite(self.frequency_hz) or self.frequency_hz <= 0:
            raise ValueError("note frequency must be finite and positive")
        if not 0 <= self.velocity <= 1:
            raise ValueError("note velocity must be between 0 and 1")

        curve = tuple(tuple(point) for point in self.pitch_cents)
        previous = -1
        for offset, cents in curve:
            if (
                type(offset) is not int
                or not previous < offset < self.end_sample - self.start_sample
                or not isfinite(cents)
            ):
                raise ValueError("pitch curve offsets must increase within the note")
            previous = offset
        object.__setattr__(self, "pitch_cents", curve)


@dataclass(frozen=True, slots=True)
class NoteSequence:
    sample_rate: int
    sample_count: int
    notes: tuple[Note, ...]

    def __post_init__(self) -> None:
        if (
            type(self.sample_rate) is not int or not 8000 <= self.sample_rate <= 192000
            or type(self.sample_count) is not int or not 1 <= self.sample_count <= 16_000_000
        ):
            raise ValueError("note sequences require 8–192 kHz and up to 16 million samples")

        notes = tuple(self.notes)
        previous_end = 0
        nyquist = self.sample_rate / 2
        for note in notes:
            if not previous_end <= note.start_sample < note.end_sample <= self.sample_count:
                raise ValueError("monophonic notes must be ordered within the sequence")
            if note.frequency_hz >= nyquist:
                raise ValueError("note pitch must be below Nyquist")
            for _, cents in note.pitch_cents:
                try:
                    hz = note.frequency_hz * 2 ** (cents / 1200)
                except OverflowError as exc:
                    raise ValueError("pitch bend falls outside the renderable range") from exc
                if not 0 < hz < nyquist:
                    raise ValueError("pitch bend falls outside the renderable range")
            previous_end = note.end_sample
        object.__setattr__(self, "notes", notes)


def read_notes(path: Path) -> NoteSequence:
    if not path.is_file():
        raise ValueError("input must be a regular note JSON file")
    with path.open("rb") as stream:
        data = stream.read(MAX_SCORE_BYTES + 1)
    if len(data) > MAX_SCORE_BYTES:
        raise ValueError("note JSON exceeds 64 MiB")
    try:
        payload = json.loads(data)
        if type(payload) is not dict or type(payload.get("schema_version")) is not int:
            raise ValueError("missing note schema version")
        if payload["schema_version"] != SCHEMA_VERSION:
            raise ValueError("unsupported note schema version")
        if type(payload.get("notes")) is not list:
            raise ValueError("notes must be an array")
        return NoteSequence(
            payload["sample_rate"], payload["sample_count"],
            tuple(Note(**note) for note in payload["notes"]),
        )
    except (KeyError, TypeError, ValueError, RecursionError, OverflowError) as exc:
        raise ValueError(f"invalid note JSON ({exc})") from exc


def write_notes(path: Path, sequence: NoteSequence) -> None:
    temp_path = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=".tarabit-", delete=False,
        ) as stream:
            temp_path = Path(stream.name)
            json.dump({"schema_version": SCHEMA_VERSION, **asdict(sequence)}, stream, indent=2,
                      allow_nan=False)
            stream.write("\n")
            if stream.tell() > MAX_SCORE_BYTES:
                raise ValueError("note JSON exceeds 64 MiB")
        temp_path.replace(path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
