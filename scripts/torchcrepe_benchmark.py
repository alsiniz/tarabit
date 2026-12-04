"""Opt-in, local TorchCREPE candidate for the pitch benchmark."""

from hashlib import file_digest
from importlib.metadata import version
from math import gcd
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from tarabit.pitch import PitchSettings, frame_rms
from tarabit.representation import PitchTrack

CREPE_VERSION = "0.0.24"
MODEL = "tiny"
MODEL_SHA256 = "d4993eea36ed1a0ad9ac549c740dae5265b049ce72004f00c2f59e01c0be8432"
MODEL_RATE = 16000
MODEL_HOP = 80
BATCH_SIZE = 256
CPU_THREADS = 4
PERIODICITY_THRESHOLD = 0.5
RMS_THRESHOLD = 0.001


def tracker_details_cpu() -> dict:
    try:
        import torch
        import torchcrepe
    except ImportError as exc:
        raise ValueError("install the optional CPU candidate in docs/pitch-benchmark.md") from exc

    if version("torchcrepe") != CREPE_VERSION:
        raise ValueError(f"the benchmark supports TorchCREPE {CREPE_VERSION}")
    weights = Path(torchcrepe.__file__).parent / "assets" / f"{MODEL}.pth"
    with weights.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != MODEL_SHA256:
            raise ValueError("TorchCREPE tiny weights failed the SHA-256 check")
    torch.set_num_threads(CPU_THREADS)
    return {
        "name": "torchcrepe",
        "device": "cpu",
        "version": CREPE_VERSION,
        "torch_version": version("torch"),
        "torchaudio_version": version("torchaudio"),
        "model": MODEL,
        "model_sha256": MODEL_SHA256,
        "decoder": "weighted local peak without dithering",
        "batch_size": BATCH_SIZE,
        "cpu_threads": CPU_THREADS,
        "periodicity_threshold": PERIODICITY_THRESHOLD,
        "rms_threshold": RMS_THRESHOLD,
    }


def _decode(probabilities):
    import torch
    import torchcrepe

    peaks = probabilities.argmax(dim=1)
    bins = torch.arange(probabilities.shape[1], device=probabilities.device)[None, :, None]
    # Use the posterior near the strongest bin, without the upstream dither.
    nearby = (bins - peaks[:, None, :]).abs() <= 4
    weights = torch.where(nearby, probabilities.clamp_min(0), 0)
    total = weights.sum(dim=1).clamp_min(torch.finfo(probabilities.dtype).tiny)
    estimate = (bins * weights).sum(dim=1) / total
    # CREPE's fixed bin origin in absolute cents above 10 Hz.
    cents = 1997.3794084376191 + torchcrepe.CENTS_PER_BIN * estimate
    return peaks, torchcrepe.convert.cents_to_frequency(cents)


def track_crepe_cpu(samples: np.ndarray, sample_rate: int, settings: PitchSettings) -> PitchTrack:
    import torch
    import torchcrepe

    settings.validate(sample_rate)
    if not 32 <= settings.fmin < settings.fmax <= torchcrepe.MAX_FMAX:
        raise ValueError("TorchCREPE requires a pitch range within 32–2006 Hz")

    # Resample explicitly to retain a 5 ms hop. Upstream resampling rounds the
    # supplied hop at some native sample rates, shifting later frame times.
    divisor = gcd(sample_rate, MODEL_RATE)
    model_audio = resample_poly(samples, MODEL_RATE // divisor, sample_rate // divisor)
    audio = torch.from_numpy(model_audio.astype(np.float32))[None, :]
    pitch, periodicity = torchcrepe.predict(
        audio, MODEL_RATE, MODEL_HOP, settings.fmin, settings.fmax, model=MODEL,
        decoder=_decode, return_periodicity=True, batch_size=BATCH_SIZE, device="cpu",
    )
    source_hop = sample_rate * MODEL_HOP / MODEL_RATE
    centers = np.rint(np.arange(pitch.shape[1]) * source_hop).astype(np.int64)
    count = int(np.searchsorted(centers, samples.size))
    centers = centers[:count]
    frequency = pitch[0, :count].numpy().astype(np.float64)
    confidence = periodicity[0, :count].numpy().astype(np.float64)
    hop = max(1, round(source_hop))
    rms = np.array([frame_rms(samples, center, hop) for center in centers])
    voiced = (
        (confidence >= PERIODICITY_THRESHOLD) & (rms >= RMS_THRESHOLD)
        & (frequency >= settings.fmin * 0.998) & (frequency <= settings.fmax * 1.002)
    )
    return PitchTrack(
        sample_rate, samples.size, centers, np.where(voiced, frequency, 0),
        confidence, rms,
    )
