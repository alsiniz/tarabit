# Tarabit

Tarabit is a local audio-to-chiptune converter designed to preserve the continuous pitch and expressive intonation used in Arabic maqamat. The v0.1.0 foundation converts isolated monophonic recordings to square, triangle or variable-duty pulse waves on Linux.

## Install and convert

Use [uv](https://docs.astral.sh/uv/getting-started/installation/) 0.13.9 with Python 3.12 or 3.13 on Linux. These commands install into the checkout and work on Bazzite without layering system packages.

```sh
git clone https://github.com/alsiniz/tarabit.git
cd tarabit
# During foundation review, run: git switch codex/v0.1-foundation
uv sync --locked --no-build --python 3.12
uv run --locked tarabit input.wav output.wav --waveform pulse --duty-cycle 0.25
```

The CPU engine runs without a network connection once installed. Use `uv run --locked --offline tarabit --help` to check available options.

The CLI takes little-endian PCM or IEEE float RIFF WAV at 8–192 kHz with up to eight channels. It averages channels to mono and writes 16-bit PCM WAV at the original sample rate and sample count. Input is limited to 64 MiB and 16 million channel samples (about six minutes of 44.1 kHz mono). An existing destination is replaced atomically after a successful render. Input and output must be different files.

Square is the default waveform, and the pulse duty cycle accepts 0.05 through 0.95. The default pitch search is 55–2000 Hz. Use `--fmin` and `--fmax` to narrow the search for an isolated voice or instrument. The engine retains framewise Hz, periodicity confidence, voicing and dynamics. Rendered pitch uses continuous log-frequency interpolation with no tuning-grid quantization.

Use `--bridge-gaps-ms 20` to try the experimental short-gap repair on a held tone. See the [repair results and A/B instructions](docs/voicing-repair.md).

## Transcribe and render notes

The experimental note workflow exports an editable pitch-and-timing score and renders it with a plucked chip instrument.

```sh
uv run --locked --offline tarabit-notes transcribe input.wav notes.json
uv run --locked --offline tarabit-notes render notes.json output.wav
```

See the [note workflow and A/B comparison](docs/note-transcription.md).

## Listen and verify

```sh
uv run --locked pytest
uv run --locked python scripts/synthetic_demo.py
```

The script generates `demo/input.wav`, one render per waveform, and `demo/measurements.json`. The phrase includes a 347-cent neutral third, a 50-cent interval, vibrato, a glide, a melisma-like turn and silence. The CPU GitHub Actions workflow also uploads these files as `tarabit-synthetic-demo`.

The synthetic reference interval measured **346.998 cents**. Mean absolute pitch error was **1.56 cents** for vibrato and **0.16 cents** for the glide in the measured phrase interiors. Input and renders each contain **158,400 samples at 24 kHz**. Five of 276 reference-silent frame centers near phrase edges were marked voiced. These are controlled fixture measurements. Musical validation with isolated recordings is the next milestone.

See the [development guide](docs/development.md) for the architecture, dependency review, Bazzite setup and CUDA probe. See the [roadmap](ROADMAP.md) for the v0.2.0 validation work and the full-song entry criteria.
