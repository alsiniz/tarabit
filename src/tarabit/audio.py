"""Bounded WAV decoding and atomic 16-bit mono WAV export."""

import os
from pathlib import Path
import stat
import struct
from tempfile import NamedTemporaryFile
from typing import BinaryIO
import warnings

import numpy as np
from numpy.typing import NDArray
from scipy.io import wavfile


def _validate_riff(stream: BinaryIO, file_size: int) -> None:
    # Check chunk bounds before the decoder allocates based on header values.
    header = stream.read(12)
    if len(header) != 12 or header[:4] != b"RIFF" or header[8:] != b"WAVE":
        raise ValueError("expected a little-endian RIFF WAV file")
    end = struct.unpack_from("<I", header, 4)[0] + 8
    if not 12 <= end <= file_size:
        raise ValueError("invalid or truncated WAV container")
    has_format = has_data = False
    while stream.tell() < end:
        chunk = stream.read(8)
        if len(chunk) != 8:
            raise ValueError("truncated WAV chunk header")
        name, size = struct.unpack("<4sI", chunk)
        offset = stream.tell()
        chunk_end = offset + size + (size % 2)
        # Some valid PCM writers omit the pad on a final odd-sized data chunk.
        if chunk_end > end and not (name == b"data" and offset + size == end):
            raise ValueError("truncated WAV chunk")
        if name == b"fmt ":
            if has_format or size < 16:
                raise ValueError("invalid WAV format chunk")
            _, channels, rate, _, block_align, _ = struct.unpack("<HHIIHH", stream.read(16))
            if not (1 <= channels <= 8 and 8000 <= rate <= 192000 and block_align):
                raise ValueError("WAV must have 1–8 channels at 8–192 kHz")
            has_format = True
        elif name == b"data":
            if not has_format or has_data or not size or size % block_align:
                raise ValueError("missing or invalid WAV sample data")
            if size // block_align * channels > 16_000_000:
                raise ValueError("WAV exceeds 16 million channel samples")
            has_data = True
        stream.seek(chunk_end)
    if not has_data:
        raise ValueError("missing WAV sample data")
    stream.seek(0)


def read_wav(path: Path) -> tuple[int, NDArray[np.float64]]:
    if not path.is_file():
        raise ValueError("input must be a regular WAV file")
    with path.open("rb") as stream:
        metadata = os.fstat(stream.fileno())
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_size > 64 * 1024**2:
            raise ValueError("input must be a regular WAV file of at most 64 MiB")
        _validate_riff(stream, metadata.st_size)
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Chunk .* not understood, skipping it.",
                category=wavfile.WavFileWarning,
            )
            warnings.simplefilter("error", wavfile.WavFileWarning, append=True)
            sample_rate, data = wavfile.read(stream)

    if data.size == 0 or data.size > 16_000_000 or not np.all(np.isfinite(data)):
        raise ValueError("WAV must contain finite audio within the sample limit")
    if data.dtype.kind == "f":
        peak = max(float(data.max()), -float(data.min()))
        if peak > 1:
            # Normalize before summing channels so finite float WAVs cannot
            # overflow during downmix.
            data = data.astype(np.float64, copy=False) / peak
    mono = data.mean(axis=1, dtype=np.float64) if data.ndim == 2 else data.astype(np.float64)
    if data.dtype.kind in "iu":
        scale = 2.0 ** (data.dtype.itemsize * 8 - 1)
        if data.dtype.kind == "u":
            mono -= scale
        mono /= scale
    return sample_rate, mono


def write_wav(path: Path, sample_rate: int, samples: NDArray[np.float64]) -> None:
    if not np.all(np.isfinite(samples)) or np.any(np.abs(samples) > 1):
        raise ValueError("cannot write WAV samples beyond finite full scale")
    pcm = np.rint(samples * 32767).astype("<i2")
    temp_path = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=".tarabit-", delete=False) as stream:
            temp_path = Path(stream.name)
            wavfile.write(stream, sample_rate, pcm)
        temp_path.replace(path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
