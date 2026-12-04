# Tarabit development

Use feature branches and keep commits reviewable. Update this file when architecture, implementation status or validation changes.

## Architecture

- `audio.py` owns bounded WAV decoding, downmixing, sample normalization and atomic export.
- `pitch.py` owns CPU YIN-style analysis. `representation.py` defines the raw sample-aligned Hz, confidence, RMS and voicing for one voice.
- `synthesis.py` consumes raw tracks and renders phase-continuous additive waveforms. `engine.py` composes the pipeline and `cli.py` exposes it.
- Keep inference, analysis, editing, arrangement, synthesis and UI independently usable. Preserve raw analysis when adding editing and tuning. Keep Hz authoritative and represent cents relative to an explicit reference. Arabic intonation may fall between any tuning grid's steps.
- Keep CPU operation and local-only inference viable. Keep baseline CI independent of CUDA and model downloads.

## Current validation

- v0.1.0 provides isolated monophonic WAV conversion, square/triangle/pulse renderers, cooperative cancellation in the engine and deterministic export.
- Run `uv sync --locked --no-build`, `uv run --locked pytest` and `uv run --locked python scripts/synthetic_demo.py`.
- The 27 CPU tests cover synthetic pitch including a dominant harmonic, low-sample-rate pitch search edges, silence/noise, phase at block boundaries, waveform spectra, timing, malformed files, cancellation and a coarse memory/runtime regression budget.
- The generated 347-cent interval measured 346.998 cents. Five silent reference frame centers were classified as voiced near phrase boundaries. Use the JSON report for per-region results.
- The earlier prototype was unavailable in the workspace and repository. Its reported measurements were separate. Real recordings, TorchCREPE, CUDA and Bazzite-specific execution remain unverified.

## Next work

Follow the monophonic engine validation gate in [ROADMAP.md](ROADMAP.md) before implementing full-song conversion. Treat optional inference dependencies and weights as independent licensing and compatibility decisions. Keep downloaded models, original recordings, generated audio and secrets out of Git. Leave the project license decision to the owner.
