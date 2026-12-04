# Monophonic pitch benchmark

Run the evaluation from the repository root. The benchmark writes one mono original excerpt, a chiptune render and a raw pitch CSV per clip, plus a JSON report for the run. The renderer and pitch range are shared across trackers. The report records the tracker settings, input and reference hashes, software versions, analysis runtime and peak process RSS. Use a new output directory for each run.

## Generated reference

```sh
uv sync --locked --no-build --python 3.12
uv run --locked --offline python scripts/benchmark_pitch.py \
  --synthetic --output benchmark-output/synthetic-yin
```

The 6.6-second phrase has known continuous pitch and voicing. Its reference CSV is included in the output, and CPU CI publishes the benchmark folder as the `tarabit-pitch-benchmark` artifact. Inspect `report.json` alongside the original and rendered WAVs.

## Local reference clips

Prepare isolated PCM or float RIFF WAV and a `manifest.toml` describing each input. Compute the WAV hash with `sha256sum path/to/oud.wav`. Paths are relative to the manifest unless absolute. Refer to the actual recording's source and reuse terms.

```toml
[[clip]]
id = "oud_excerpt"
audio = "oud.wav"
sha256 = "<replace with the 64-character WAV SHA-256>"
source = "<recording URL or local source description>"
license = "<license URL or permission>"
attribution = "<performer or source credit>"
start_seconds = 2.0
end_seconds = 8.0
reference = "oud_reference.csv"
```

Omit either clip bound to use the corresponding WAV endpoint. Bounds are rounded to native samples. Reference times are in seconds from the clipped start. Supply increasing times and a positive frequency in Hz for voiced frames, **0** for unvoiced frames, and a blank frequency for ambiguous frames. Known values can be sparse. Omit `reference` for exploratory clips with no independent labels. The report will show `"scores": null` for those clips.

```csv
time_seconds,frequency_hz
0.000,0
0.005,
0.010,233.7
0.015,234.2
```

```sh
uv run --locked --offline python scripts/benchmark_pitch.py \
  --manifest path/to/manifest.toml --output benchmark-output/recordings-yin
```

Scoring uses the closest tracker frame to each reference time. Mutually voiced frames contribute to median and 95th-percentile absolute cents error. An octave error is a pitch difference within 50 cents of a nonzero octave multiple. Precision and recall include missed and spurious voicing, with ambiguous rows excluded. Boundary timing uses midpoints between adjacent known reference rows at most 20 ms apart, matched to same-direction tracker transitions within 100 ms. These scores measure voicing transitions. Continuous pitch can change note while remaining voiced.

Use the [voicing-repair experiment](voicing-repair.md) to compare raw and repaired renders with the same pitch settings. The benchmark reports raw and repaired scores separately.

## Optional TorchCREPE CPU candidate

Use the separate CPython 3.12 environment on x86-64 Linux. Its requirements pin the CPU wheels and package versions. The benchmark verifies the SHA-256 of the bundled tiny checkpoint before loading it. Inference uses local weights, a weighted peak decoder without dithering, a 5 ms hop and a periodicity gate of 0.5. Invoke the candidate through the benchmark script to compare pitch tracks.

```sh
UV_PROJECT_ENVIRONMENT=.venv-benchmark-ai uv sync --locked --no-build --python 3.12
uv pip install --python .venv-benchmark-ai/bin/python \
  --default-index https://pypi.org/simple --only-binary :all: \
  -r requirements/torchcrepe-cpu.txt
.venv-benchmark-ai/bin/python scripts/benchmark_pitch.py --tracker torchcrepe \
  --synthetic --output benchmark-output/synthetic-torchcrepe
```

Use the environment's Python directly after adding the optional packages. A fresh project sync removes packages that are outside the baseline lock. Once installed, inference needs no network connection. The model comes from the upstream wheel and remains outside Git. Review the converted weights separately before distributing a bundled model. [TorchCREPE package](https://pypi.org/project/torchcrepe/0.0.24/) · [Original CREPE repository](https://github.com/marl/crepe)

## Recording pilot

The preparation script fetches four files using the sources and checksums in [the pilot manifest](../scripts/pitch_pilot.toml). It decodes them with FFmpeg to mono 24 kHz PCM, writes a local benchmark manifest and records attribution. Only preparation needs a network connection or FFmpeg. The pilot used FFmpeg 7.1.5. Different decoder versions may produce different WAV hashes, so the preparation script records the hashes of the files it actually prepares.

```sh
uv run --locked python scripts/prepare_pitch_pilot.py benchmark-output/pilot
uv run --locked --offline python scripts/benchmark_pitch.py \
  --manifest benchmark-output/pilot/manifest.toml --output benchmark-output/pilot-yin
.venv-benchmark-ai/bin/python scripts/benchmark_pitch.py --tracker torchcrepe \
  --manifest benchmark-output/pilot/manifest.toml --output benchmark-output/pilot-torchcrepe
```

| Clip | Fixture | Source and terms |
| --- | --- | --- |
| Oud | First 2.8 s of a recorded A2 pluck, from the MP3 preview | [hammondman on Freesound](https://freesound.org/people/hammondman/sounds/172683/) · [CC0](https://creativecommons.org/publicdomain/zero/1.0/) |
| Qanun | First 10 s of an Arabic qanun demonstration, downmixed from stereo | [Ariel Qassis on Wikimedia Commons](https://commons.wikimedia.org/wiki/File:ArabicQanunSample.ogg) · [CC BY-SA 2.5](https://creativecommons.org/licenses/by-sa/2.5/) |
| Ney | First 10 s of a solo ney phrase, from the MP3 preview | [avnonsen on Freesound](https://freesound.org/people/avnonsen/sounds/440817/) · [CC0](https://creativecommons.org/publicdomain/zero/1.0/) |
| Arabic recitation | First 10 s of a solo Arabic voice recording for voicing diagnostics | [Jarih on Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Adhan_wiki.oga) · [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) |

### Initial CPU results

On the generated 6.6-second reference, with the same 55–2000 Hz range and square render:

| Tracker | Median absolute error | 95th-percentile absolute error | Missed voiced frames | Spurious voiced frames | Octave errors |
| --- | ---: | ---: | ---: | ---: | ---: |
| YIN | 0.10 cents | 2.49 cents | 0 | 5 | 0 |
| TorchCREPE tiny | 2.77 cents | 8.88 cents | 8 | 3 | 0 |

The pilot recordings have no independent pitch or voicing labels. The table compares the estimates on the same sample centers. Pitch differences cover frames both trackers marked voiced.

| Clip | YIN voiced | TorchCREPE voiced | Frames where voicing differed | Median pitch difference |
| --- | ---: | ---: | ---: | ---: |
| Oud | 544 / 560 | 544 / 560 | 0 | 1.57 cents |
| Qanun | 286 / 2000 | 566 / 2000 | 558 | 690.48 cents |
| Ney | 1828 / 2000 | 1793 / 2000 | 69 | 4.01 cents |
| Arabic recitation | 887 / 2000 | 1146 / 2000 | 285 | 6.60 cents |

Annotate the qanun disagreements and recitation boundaries first, then compare matched renders by ear. Add isolated Arabic singing and oud phrases to cover ornaments and note transitions. The single oud pluck and the recitation clip cover narrower cases. Selection of a backend for recording conversion awaits annotated excerpts and listening results. CUDA inference and validation on Bazzite remain pending.
