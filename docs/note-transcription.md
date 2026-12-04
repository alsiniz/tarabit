# Monophonic note transcription and synthesis

Tarabit can transcribe a WAV into editable note events and synthesize those events in a separate pass. The note renderer needs only the score file. A pulse oscillator with a per-note pluck envelope is the default.

```sh
uv sync --locked --no-build
uv run --locked --offline tarabit-notes transcribe input.wav notes.json
uv run --locked --offline tarabit-notes render notes.json output.wav
```

To choose the frequency range for the isolated instrument, pass `--fmin` and `--fmax` to `transcribe`. To choose a synth timbre, pass `--waveform square`, `triangle` or `pulse` to `render`. Pulse also accepts `--duty-cycle`.

## What drives the synth

The transcription stage works on a copy of the raw YIN track, with the existing short-gap repair enabled. It groups voiced passages and looks for stable pitch steps and level rises that indicate a new attack. It discards passages shorter than 35 ms and uses the pitches with consistent local support for the note curve. Short, disconnected jumps outside the register of the note's longest continuous passage are discarded. That prevents some tracker octave jumps from becoming wide synth bends. A continuous glide can span a much wider pitch range.

The note oscillator starts at each event and uses a 3 ms attack, exponential decay and an 8 ms release inside the note boundaries. It interpolates the pitch curve within the note, so bends can continue after the pluck. Note timing follows source samples. The renderer uses the same bandlimited additive oscillators as direct conversion.

## Editable score

Each score has a `schema_version` of 1, a `sample_rate`, a `sample_count` and a list of `notes`. For each note:

- `start_sample` and `end_sample` describe a half-open interval on the original sample clock.
- `frequency_hz` is a reference pitch for that note. `velocity` scales the instrument envelope from zero to one.
- Each `pitch_cents` pair gives a sample offset from the note start and a pitch offset in cents from `frequency_hz`. An empty curve plays the reference pitch. The renderer holds the first and last curve values to the note boundaries.

Keep events ordered and nonoverlapping for the current monophonic renderer. You can change the timing, reference pitch, velocity or pitch offsets and render the edited score directly. The renderer keeps the edited pitch values continuous.

## A/B comparison

```sh
uv run --locked --offline python scripts/note_demo.py benchmark-output/notes-synthetic

# With the licensed local pilot prepared as described in pitch-benchmark.md
uv run --locked --offline python scripts/note_demo.py benchmark-output/notes-qanun \
  --input benchmark-output/pilot/qanun.wav --start 42.8 --end 49.3
```

Each run writes the input excerpt, a direct-tracking pulse render, a note-driven pulse render, the editable score, and a summary. Both renders use a 25% duty pulse. CPU CI publishes the generated phrase, its reference timing, and the note-driven A/B files in the `tarabit-note-comparison` artifact.

The generated 3.3-second phrase contains five intended notes, including a 347-cent interval, a following 50-cent step, and a 200-cent glide. Transcription produced five note events where the direct tracker had four voiced spans. The first two render pitches measured approximately 233.700 and 285.568 Hz, and the following note measured 293.934 Hz. The gliding note spans approximately 190 cents in the exported curve.

The 6.5-second qanun excerpt produced 33 note events from a raw track with 45 voiced spans. This is a single estimated line with unresolved pitch and attack choices. This excerpt still awaits independent annotation. Listen for whether the note boundaries and pluck envelopes convey the phrasing, and use the editable score to inspect any octave or timing choices that still sound off. The source clip was cropped and converted from [Ariel Qassis's ArabicQanunSample.ogg](https://commons.wikimedia.org/wiki/File:ArabicQanunSample.ogg), available under [CC BY-SA 2.5](https://creativecommons.org/licenses/by-sa/2.5/).
