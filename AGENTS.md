# Tarabit development

Use feature branches and keep commits reviewable. Update this file when architecture, implementation status or validation changes.

## Architecture

- `audio.py` owns bounded WAV decoding, downmixing, sample normalization and atomic export.
- `pitch.py` owns CPU YIN-style analysis. `representation.py` defines the raw sample-aligned Hz, confidence, RMS and voicing for one voice.
- `voicing.py` applies opt-in short-gap interpolation to a separate render track. Raw tracker output remains the analysis reference.
- `transcription.py` builds monophonic note events with continuous pitch curves. `notes.py` validates the editable score and `notes_cli.py` offers separate transcription and synthesis commands.
- `synthesis.py` shares bandlimited oscillators across raw pitch-track and note-event rendering. `engine.py` composes the direct pipeline and `cli.py` exposes it.
- Keep inference, analysis, editing, arrangement, synthesis and UI independently usable. Preserve raw analysis when adding editing and tuning. Keep Hz authoritative and represent cents relative to an explicit reference. Arabic intonation may fall between any tuning grid's steps.
- Keep CPU operation and local-only inference viable. Keep baseline CI independent of CUDA and model downloads.

## Current validation

- v0.1.0 provides isolated monophonic WAV conversion, square/triangle/pulse renderers, cooperative cancellation in the engine and deterministic export.
- Run `uv sync --locked --no-build`, `uv run --locked pytest` and `uv run --locked python scripts/synthetic_demo.py`.
- The 50 CPU tests cover synthetic pitch including a dominant harmonic, low-sample-rate pitch search edges, silence/noise, phase at block boundaries, waveform spectra, timing, malformed files, cancellation, a coarse memory/runtime regression budget, benchmark scoring and fixture validation, and note segmentation and render round trips.
- The generated 347-cent interval measured 346.998 cents. Five silent reference frame centers were classified as voiced near phrase boundaries. Use the JSON report for per-region results.
- The earlier prototype was unavailable in the workspace and repository. Its reported measurements were separate.
- The [pitch benchmark](docs/pitch-benchmark.md) runs YIN and an opt-in TorchCREPE tiny CPU candidate against the same synthetic reference and four local pilot recordings. The recording comparisons have no independent labels. Qanun showed the largest disagreement. CUDA inference, Bazzite execution and listening validation remain pending.
- The [voicing repair experiment](docs/voicing-repair.md) recovered four frames on its synthetic test with no additional octave errors or false voicing. The unlabelled qanun pilot changed only one frame. Larger pitch and voicing disagreements need independent annotations and listening.

- The [note-driven experiment](docs/note-transcription.md) recovered five events on a five-note microtonal fixture and generated an aligned qanun A/B. The qanun score represents one estimated line and awaits musical annotation.

## Next work

Follow the monophonic engine validation gate in [ROADMAP.md](ROADMAP.md) before implementing full-song conversion. Treat optional inference dependencies and weights as independent licensing and compatibility decisions. Keep downloaded models, original recordings, generated audio and secrets out of Git. Leave the project license decision to the owner.
