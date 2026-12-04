import json
import subprocess
import sys

import numpy as np
import pytest
from scipy.io import wavfile

from tarabit.notes import Note, NoteSequence, read_notes, write_notes
from tarabit.representation import PitchTrack
from tarabit.synthesis import render_notes
from tarabit.transcription import transcribe_notes

RATE = 24000


def _track(hz, levels=None):
    hz = np.asarray(hz)
    centers = np.arange(hz.size) * 120
    if levels is None:
        levels = np.where(hz > 0, 0.2, 0)
    return PitchTrack(RATE, hz.size * 120, centers, hz, np.where(hz > 0, 0.97, 0), levels)


def test_transcription_splits_a_quarter_tone_step_with_unquantized_bases():
    root = 247.35
    target = root * 2 ** (50 / 1200)
    raw = _track([0] * 8 + [root] * 32 + [target] * 32 + [0] * 8)
    sequence = transcribe_notes(raw)
    assert [note.frequency_hz for note in sequence.notes] == pytest.approx([root, target])
    first, second = sequence.notes
    assert first.end_sample == second.start_sample
    assert second.start_sample == (raw.centers[39] + raw.centers[40]) // 2
    assert max(abs(cents) for _, cents in second.pitch_cents) < 1e-6


def test_transcription_keeps_a_glide_in_one_note_and_excludes_a_short_subharmonic():
    f0 = 233.7 * np.exp2(np.linspace(0, 210, 64) / 1200)
    contaminated = f0.copy()
    contaminated[25:27] /= 2
    sequence = transcribe_notes(_track(contaminated))
    assert len(sequence.notes) == 1
    note = sequence.notes[0]
    offsets, cents = zip(*note.pitch_cents, strict=True)
    assert 1200 < offsets[-1] < sequence.sample_count
    assert np.ptp(cents) == pytest.approx(210)
    assert np.max(np.abs(cents)) < 120


def test_transcription_creates_same_pitch_reattack_and_preserves_the_rest():
    hz = [0] * 6 + [224.7] * 60 + [0] * 14 + [224.7] * 30 + [0] * 10
    rms = np.r_[np.zeros(6), np.full(30, 0.04), np.full(30, 0.22), np.zeros(14),
                np.full(30, 0.15), np.zeros(10)]
    first, second, third = transcribe_notes(_track(hz, rms)).notes
    assert first.frequency_hz == second.frequency_hz
    assert first.end_sample == second.start_sample
    assert second.start_sample == 36 * 120 - 60
    assert first.velocity < second.velocity
    assert second.end_sample < third.start_sample


def test_note_render_has_a_pluck_envelope_and_rearticulates():
    samples = RATE // 4
    notes = NoteSequence(RATE, 2 * samples, (
        Note(0, samples, 261.37, 0.8),
        Note(samples, 2 * samples, 261.37, 0.8),
    ))
    audio = render_notes(notes)

    def rms(start, end):
        section = audio[round(start * RATE):round(end * RATE)]
        return np.sqrt(np.mean(section**2))

    assert rms(0.01, 0.04) > 2 * rms(0.16, 0.20)
    assert rms(0.01, 0.04) == pytest.approx(rms(0.26, 0.29))
    assert audio[samples - 1] == audio[samples] == 0
    assert audio.shape == (2 * samples,)


def test_note_file_round_trips_pitch_curve_and_rejects_overlapping_notes(tmp_path):
    score_path = tmp_path / "take.json"
    first = Note(20, 3000, 261.37, 0.64, ((20, -13.4), (1200, 59.8)))
    timeline = NoteSequence(RATE, 8000, (first, Note(3300, 4600, 280.0, 0.29)))
    write_notes(score_path, timeline)
    assert read_notes(score_path) == timeline
    payload = json.loads(score_path.read_text())
    payload["notes"][1]["start_sample"] = 2900
    score_path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="monophonic notes must be ordered"):
        read_notes(score_path)


def test_note_cli_renders_an_edit_without_the_recording(tmp_path):
    source = tmp_path / "source.wav"
    notes_path = tmp_path / "notes.json"
    output = tmp_path / "note-driven.wav"
    t = np.arange(RATE) / RATE
    samples = 0.48 * np.sin(2 * np.pi * 233.7 * t)
    wavfile.write(source, RATE, np.rint(samples * 32767).astype(np.int16))

    def cli(*args):
        return subprocess.run(
            [sys.executable, "-m", "tarabit.notes_cli", *map(str, args)],
            capture_output=True, text=True, check=False,
        )

    result = cli("transcribe", source, notes_path)
    assert result.returncode == 0, result.stderr
    source.unlink()
    note_content = json.loads(notes_path.read_text())
    assert len(note_content["notes"]) == 1
    assert note_content["notes"][0]["frequency_hz"] == pytest.approx(233.7, abs=0.1)

    result = cli("render", notes_path, output)
    assert result.returncode == 0, result.stderr
    rate, audible = wavfile.read(output)
    assert rate == RATE and audible.size == RATE and audible.any()

    note_content["notes"][0]["velocity"] = 0
    notes_path.write_text(json.dumps(note_content))
    result = cli("render", notes_path, output)
    assert result.returncode == 0, result.stderr
    assert not wavfile.read(output)[1].any()
