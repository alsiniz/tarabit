# Short voicing-gap repair

The experimental repair fills brief gaps inside a locally consistent tone. It is available from the WAV converter and the pitch benchmark.

```sh
uv run --locked --offline tarabit input.wav output.wav --bridge-gaps-ms 20
uv run --locked --offline python scripts/benchmark_pitch.py \
  --synthetic-voicing --bridge-gaps-ms 20 --output benchmark-output/voicing
```

The default gap duration is 0 ms. A repair needs four consecutive voiced frames on each side, with all eight estimates within 50 cents. The gap's RMS must stay at least half the quieter neighboring level and at most twice the louder level. Duration uses the sample positions of the same frame boundaries that synthesis uses. Eligible frames receive log-frequency interpolation at their original sample positions. The raw estimates, confidence and dynamics remain available in `pitch.csv`.

A benchmark run with repair enabled saves `render-raw.wav` and `render.wav` for an aligned comparison. It also saves `render-pitch.csv` and the repaired scores next to the original scores. Positive gap durations are available for exploration. The results below use 20 ms.

## What the experiment recovered

The four-second synthetic fixture contains two held tones with small vibrato and genuine 15 ms rests. The first held pitch has a brief phase-and-level disturbance. The second contains a competing pluck. Requiring only the closest pitch estimates on either side filled the second gap at the wrong octave in a preliminary trial. The longer context in the current repair leaves that gap available for analysis.

| Synthetic metric | Raw YIN | With repair |
| --- | ---: | ---: |
| Missed voiced frames | 7 | 3 |
| Spurious voiced frames | 4 | 4 |
| Octave errors | 5 | 5 |
| 95th-percentile absolute pitch error | 1.56 cents | 1.81 cents |

The repair bridged four frames from 0.858 to 0.878 s. The lower missed-frame count comes with a small increase in the pitch-error percentile, which now includes the four interpolated frames. The explicit rests have the same frame labels before and after repair.

On the unlabelled real recording pilot, YIN bridged 19 frames of Arabic recitation and none of the oud, qanun or ney frames. The TorchCREPE candidate bridged one qanun frame near 8.445 s. Qanun voicing disagreement fell from 558 to 557 of 2,000 frames. These counts measure changes to the renders.

## Pilot spot checks

I inspected 70 ms Hann-windowed spectra from the original excerpts, independently of both trackers' pitch outputs. These spot checks identify plausible pitch families for listening and annotation.

- **Qanun at 3.090 s.** Strong components near 479, 645, 800 and 965 Hz fit a family near 160 Hz. Additional peaks are present, so the spectrum alone gives an ambiguous melody label.
- **Qanun at 8.445 and 8.550 s.** Near 8.445 s, strong components at about 393, 493, 790 and 984 Hz fit the roughly 99 Hz period used in the one repaired frame. At 8.550 s the source also has strong components near 391, 516 and 869 Hz. Selecting the intended note across this passage needs musical annotation.
- **Arabic recitation at 2.945 and 5.490 s.** Strong peaks near 162, 326 and 489 Hz, and near 158, 319 and 478 Hz, support voicing near the YIN repair estimates in those spans. These are local spectral checks. A listening assessment and independently annotated reference set remain pending.

The guarded repair is a candidate for short interruptions within a held tone. Longer disagreements and competing pitch families remain the priority for qanun.

## Reproduce the listening comparison

Prepare the [local pilot](pitch-benchmark.md#recording-pilot), then run both trackers with the same render and repair settings.

```sh
uv run --locked --offline python scripts/benchmark_pitch.py \
  --manifest benchmark-output/pilot/manifest.toml --bridge-gaps-ms 20 \
  --output benchmark-output/pilot-yin-repair
.venv-benchmark-ai/bin/python scripts/benchmark_pitch.py --tracker torchcrepe \
  --manifest benchmark-output/pilot/manifest.toml --bridge-gaps-ms 20 \
  --output benchmark-output/pilot-crepe-repair
```

For qanun, compare the original and both raw renders around 8 seconds before listening for the short TorchCREPE repair. The synthetic fixture gives a controlled before/after comparison around 0.86 seconds. CPU CI publishes the synthetic A/B WAVs, pitch tracks, reference and report as the `tarabit-voicing-audition` artifact.
