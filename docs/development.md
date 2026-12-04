# Development guide

## v0.1 pipeline and representation

`cli` → `engine` → `audio.read_wav` → `pitch.track_pitch` → `synthesis.render` → `audio.write_wav`

`PitchTrack` stores original sample rate and length, strictly ordered sample-center positions, continuous Hz, periodicity confidence, and local RMS. Zero Hz marks unvoiced frames. Pitch analysis uses FFT autocorrelation to construct a YIN-style difference and refines its minima at sub-sample lags. The 5 ms hop controls time resolution. The frame grows for lower minimum frequencies and shrinks near the file edges. The baseline uses fixed level and periodicity gates.

The renderer interpolates log-frequency and RMS separately inside each contiguous voiced span, with short fades around silence. It integrates the per-sample Hz and carries phase through render blocks. Each span can initialize phase in silence. Additive triangle and pulse coefficients drive partials that roll off between 85 and 95 percent of Nyquist, with a 64-partial cap. The fixed partial limit and taper shape the timbre. Changes in pitch and amplitude can still produce modulation sidebands. A single peak adjustment bounds full-scale output.

Future extractors should populate the same frame-aligned representation. Independent voices can each own a pitch track backed by a shared audio time base. Keep derived notes, explicit reference pitches and cents offsets, ornaments, percussion events, instrument assignments and channel assignments in a separate edit or arrangement layer. Use quantization only as an explicit transformation. Pitch-bend-aware MIDI is an export target.

The [note transcription workflow](note-transcription.md) derives a sample-aligned monophonic score from the raw track and renders it with a per-note envelope using the same bandlimited oscillators. The score stores reference pitches in Hz and pitch curves in cents.

## Development on Bazzite

Use a user-local uv installation and an isolated environment in the checkout. The Linux wheel lock includes dependencies and hashes. The pinned uv version also supplies the pinned build backend. On the target x86-64 machine, a host Python or uv-managed CPython is suitable.

```sh
uv --version
uv python install --no-bin 3.12
uv sync --locked --no-build --python 3.12
uv run --locked --offline pytest
uv run --locked --offline python scripts/synthetic_demo.py
uv run --locked --offline tarabit demo/input.wav demo/custom.wav --waveform pulse --duty-cycle 0.125
```

The first setup fetches Python and wheels if absent. After setup, the offline commands use the local environment and cache. Dependencies and generated audio stay in user-owned storage. Evaluate rootless Distrobox if a future dependency needs system packages or a different distro userland. For v0.1, the isolated Python environment needs no host changes or container. Validate the host CUDA driver before testing GPU access from any container. [Bazzite Distrobox guide](https://docs.bazzite.gg/Installing_and_Managing_Software/Distrobox/)

## CUDA readiness probe for the RTX 4070 SUPER

Run this on the NVIDIA development machine in a separate environment. This checks stock PyTorch CUDA execution and CPU parity. Tarabit v0.1 uses the CPU path. The Cloud workspace used for the foundation had no NVIDIA device available.

```sh
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
uv venv --python 3.12 .venv-cuda
uv pip install --python .venv-cuda/bin/python \
  --index-url https://download.pytorch.org/whl/cu128 'torch==2.10.0+cu128'
uv pip freeze --python .venv-cuda/bin/python
.venv-cuda/bin/python - <<'PY'
import torch

print(f"PyTorch {torch.__version__}, CUDA runtime {torch.version.cuda}")
assert torch.version.cuda == "12.8", "expected the CUDA 12.8 wheel"
assert torch.cuda.is_available(), "PyTorch cannot access an NVIDIA CUDA device"
device = torch.device("cuda:0")
properties = torch.cuda.get_device_properties(device)
print(f"{properties.name}, capability {torch.cuda.get_device_capability(device)}")
torch.cuda.reset_peak_memory_stats(device)
cpu = torch.arange(4096, dtype=torch.float32).reshape(64, 64) / 4096
gpu = cpu.to(device)
actual = gpu @ gpu.T
torch.cuda.synchronize(device)
assert actual.is_cuda
torch.testing.assert_close(actual.cpu(), cpu @ cpu.T, rtol=1e-4, atol=1e-5)
print(f"CUDA and CPU agree, peak tensor allocation {torch.cuda.max_memory_allocated(device)} B")
PY
```

A current Bazzite NVIDIA driver with CUDA 12.8 support is appropriate. NVIDIA lists Linux driver 570.26 for CUDA 12.8 GA and documents an older limited minor-version compatibility path. Use `nvidia-smi` to confirm the device and installed driver. If it works and the probe fails, record the wheel version, runtime version, driver and PyTorch error to isolate the issue. The PyTorch wheel supplies the runtime for this probe. An additional system CUDA Toolkit is unnecessary. [PyTorch wheel instructions](https://pytorch.org/get-started/previous-versions/) · [NVIDIA CUDA 12.8 release notes](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-toolkit-release-notes/index.html)

## Dependency decisions

| Component | Upstream evidence and decision |
| --- | --- |
| NumPy 2.5.5 and SciPy 1.18.1 | Adopted for numerical arrays, FFT and WAV I/O. The locked Linux wheels were exercised under CPython 3.12 and 3.13. Both projects use BSD-3-Clause for core code, with bundled-component licenses to account for in packaging. [NumPy license](https://github.com/numpy/numpy/blob/main/LICENSE.txt) · [SciPy license](https://github.com/scipy/scipy/blob/main/LICENSE.txt) · [SciPy WAV support](https://docs.scipy.org/doc/scipy/reference/generated/scipy.io.wavfile.read.html) |
| YIN | The paper describes the difference function and cumulative mean normalization. Tarabit uses centered comparisons with overlap normalization and continuous lag interpolation. The implementation and regression fixtures live in this repository. [YIN paper](https://pubs.aip.org/jasa/article/111/4/1917/547221/YIN-a-fundamental-frequency-estimator-for-speech) |
| TorchCREPE 0.0.24 | v0.2 candidate. The May 2025 PyPI release documents CPU and CUDA device selection, periodicity output and bundled converted tiny/full weights. Code is MIT. Verify the converted weights' terms, published asset provenance and compatibility with matched PyTorch/torchaudio first. Compare against YIN on held-out recordings and track the model's pitch-bin interpolation and decoder behavior. [PyPI release](https://pypi.org/project/torchcrepe/0.0.24/) · [TorchCREPE code license](https://github.com/maxrmorrison/torchcrepe/blob/master/LICENSE) · [Original CREPE](https://github.com/marl/crepe) |
| Demucs and Audio Separator | v0.3 candidates. Meta's MIT Demucs repository is archived. Its author fork describes important bug-fix maintenance. Compare its stems against a maintained runner such as Audio Separator and audit the selected model's terms and weights separately. Test mixed accompaniment on the actual repertoire. [Demucs](https://github.com/facebookresearch/demucs) · [Author fork](https://github.com/adefossez/demucs) · [Audio Separator](https://github.com/nomadkaraoke/python-audio-separator) |
| Basic Pitch 0.4.0 | v0.3 experiment. The August 2024 release supports polyphonic output and pitch bends, with Apache-2.0 code. Evaluate its frame/contour outputs with overlapping microtonal voices, verify compatibility with the target Python and model runtime, and review bundled model terms. Keep MIDI outside the authoritative representation. [PyPI release](https://pypi.org/project/basic-pitch/0.4.0/) · [Upstream documentation](https://github.com/spotify/basic-pitch) |
| FFmpeg, libsndfile and PySide6 | Defer wider codecs and Qt until their milestones. FFmpeg's effective license depends on build options. libsndfile is LGPL and PySide6 offers LGPLv3, GPLv3 and commercial options. Check native dependencies and bundled notices for the actual AppImage candidate. [FFmpeg](https://ffmpeg.org/legal.html) · [libsndfile](https://github.com/libsndfile/libsndfile/blob/master/docs/index.md) · [Qt for Python](https://doc.qt.io/qtforpython-6/) |

The project license is an owner decision.

## First v0.2 experiment

Use the [pitch benchmark](pitch-benchmark.md) to establish a repeatable CPU evaluation on the current YIN tracker. It includes a generated reference, a local recording manifest and an optional TorchCREPE CPU candidate. A small set of short, isolated Arabic vocal, oud, qanun and ney excerpts is enough to expose the first failure modes. Pick excerpts that exercise pitch around attacks and rests as well as sustained intonation, slides, vibrato and melisma.

1. Record the source, license or permission, clip boundaries and file hash. Keep audio in local fixture storage. Mark confidently voiced and unvoiced spans, add a continuous pitch reference where practical, and mark ambiguous regions separately. Reserve some excerpts for checking changes after tuning.
2. Run the current tracker and save its raw pitch and voicing, a summary report and the rendered WAV. Report median and 95th-percentile absolute error in cents on mutually voiced reference frames, and report octave errors, missed and spurious voicing, and boundary timing separately. Listen to each original and render at similar playback levels. Mark where intonation, ornaments, attacks or rests change audibly.
3. Run the same evaluation with a TorchCREPE CPU candidate using the same renderer and settings. Compare the results per excerpt so improvements on one sound cannot hide regressions on another. Use the errors and listening notes to decide which tracker controls need work and where the optional backend helps.

Run the Bazzite CUDA readiness probe in parallel if the development machine is available. Once the CPU candidate works, use the RTX 4070 SUPER to measure inference speed and peak VRAM. The [roadmap](../ROADMAP.md#v020--monophonic-engine-validation) sets the listening gate for full-song work.

## Open technical risks

- Competing partials, breath noise, string attacks, reverb and source bleed can cause octave errors or false voicing. The 5 ms hop and analysis window can soften very short ornaments. Narrow input pitch ranges can improve tracking on isolated material.
- Fixed RMS gating can miss quiet notes. A frame's local energy and the wider pitch window can disagree near transients and silence. Rapid note boundaries need separate evaluation from steady pitches and gradual glides.
- Stereo averaging can suppress out-of-phase material. Choose a clean monophonic recording for the prototype. Multi-voice input is outside the validation scope.
- Processing holds one input or output buffer in memory and synthesizes partials in blocks. The decoder's fixed size limits and the CPU regression test bound v0.1 scope. Measure long-recording usage on the target machine before expanding limits.
- Synthetic fixtures verify timing, pitch and numerical behavior under controlled conditions. Subjective listening and validation on licensed Arabic recordings are outstanding.
