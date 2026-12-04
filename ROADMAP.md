# Tarabit roadmap

## v0.1.0 · CPU foundation

Monophonic WAV-to-WAV CLI with YIN-style analysis, an unquantized pitch track, square/triangle/pulse synthesis, CPU tests, locked Linux dependencies and a reproducible synthetic demonstration.

## v0.2.0 · Monophonic engine validation

The [pitch benchmark](docs/pitch-benchmark.md) records a synthetic reference comparison and an unlabelled pilot. Next, collect annotated excerpts and evaluate the audible differences, starting with qanun and Arabic vocal boundaries. The [short gap repair](docs/voicing-repair.md) is available for A/B evaluation, with the largest qanun disagreements still open. A [monophonic note-driven workflow](docs/note-transcription.md) provides editable note events and plucked synthesis for listening comparisons.

- Evaluate optional TorchCREPE on CPU and CUDA against the conventional baseline. Pin compatible wheels and verify the provenance, redistribution terms and hashes of model assets. Manage model cache integrity and offline use in the inference layer.
- Build a reproducible evaluation set of isolated Arabic vocals, oud, qanun and ney using properly licensed material. Include neutral and non-grid intervals, melisma, glissando, sustained vibrato, ornaments, unstable attacks and silence. Annotate reference pitch and voicing where practical and record passages with ambiguous references.
- Measure cents error on voiced frames, octave errors, voicing precision/recall, onset and offset errors, processing time relative to audio duration, peak RAM and peak VRAM. Record hardware, software versions, model revision, thresholds and batch size with each comparison.
- Evaluate pitch jumps, false voicing, low levels, short transients and ornaments. Add adjustable confidence thresholds and smoothing, with raw analysis preserved for comparison.
- Generate matched original and rendered examples. Use listening comparisons to judge preservation of phrasing, intonation, ornamentation and perceived timing for each instrument or voice.

**Entry criterion for full-song work.** Demonstrate musically convincing monophonic conversion on the isolated Arabic material. Record the listening results and remaining failure modes alongside objective measurements.

## v0.3.0 · Full-song conversion

Evaluate local stem separation, then extract lead melody, bass, accompaniment and percussion. Treat mixed accompaniment as polyphonic input. Retain independent pitch trajectories where extractors support them. Add a bounded analysis cache, noise and tonal percussion synthesis, channel assignment, mixing and individual stem audition/export.

## v0.4.0 · Sound profiles and tuning

Add chip-inspired NES 2A03, Game Boy DMG, C64 SID and YM2612 FM profiles. Evaluate existing emulators separately for hardware-accurate rendering. Offer hardware channel limits as a profile option. Add original pitch, user-defined or maqam-aware tuning, 24-TET and 12-TET, plus optional pitch and rhythm correction, ornament controls and voice allocation. Maqam labeling remains optional.

## v0.5.0 · KDE desktop application

Build an integrated PySide6 converter with audio drop/import, local model management, A/B playback, waveform and trajectory visuals, tuning and profile controls, stem mixer, cached non-destructive adjustments, progress and cancellation. Add saved projects and presets plus WAV, FLAC and pitch-bend-aware MIDI export.

## v1.0.0 · Production readiness

Validate full-song reliability and batch processing, profile performance and memory, harden recovery, audit dependencies and packaging, and deliver reproducible distribution, tutorials and microtonal regression coverage.
