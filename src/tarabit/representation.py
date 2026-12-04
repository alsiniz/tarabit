"""Format-independent, frame-aligned analysis of one monophonic voice."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class PitchTrack:
    sample_rate: int
    sample_count: int
    centers: NDArray[np.int64]
    frequency_hz: NDArray[np.float64]
    confidence: NDArray[np.float64]
    rms: NDArray[np.float64]

    def __post_init__(self) -> None:
        centers = np.array(self.centers, dtype=np.int64, copy=True)
        if (
            self.sample_rate <= 0
            or self.sample_count <= 0
            or centers.ndim != 1
            or not centers.size
            or centers[0] < 0
            or centers[-1] >= self.sample_count
            or np.any(np.diff(centers) <= 0)
        ):
            raise ValueError("pitch frames must be ordered within the audio")
        centers.setflags(write=False)
        object.__setattr__(self, "centers", centers)

        for name, maximum in (
            ("frequency_hz", self.sample_rate / 2),
            ("confidence", 1.0),
            ("rms", 1.0),
        ):
            values = np.array(getattr(self, name), dtype=np.float64, copy=True)
            if (
                values.shape != centers.shape
                or not np.all(np.isfinite(values))
                or np.any(values < 0)
                or np.any(values > maximum)
            ):
                raise ValueError(f"invalid pitch track {name}")
            values.setflags(write=False)
            object.__setattr__(self, name, values)

    @property
    def voiced(self) -> NDArray[np.bool_]:
        """Zero Hz marks unvoiced frames."""
        return self.frequency_hz > 0
