import subprocess
import sys


def test_cpu_conversion_stays_within_coarse_resource_budget(tmp_path):
    # A separate Linux process gives a repeatable peak RSS measurement. The
    # generous limits catch accidental whole-song harmonic/frame matrices.
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
import numpy as np
from tarabit.audio import write_wav
from tarabit.engine import convert
from tarabit.synthesis import SynthesisSettings

rate = 48000
t = np.arange(rate * 30) / rate
source, output = Path("source.wav"), Path("output.wav")
write_wav(source, rate, 0.4 * np.sin(2 * np.pi * 123.7 * t))
del t
convert(source, output, synthesis=SynthesisSettings("pulse"))
print(getrusage(RUSAGE_SELF).ru_maxrss)
""",
        ],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert int(result.stdout) < 320 * 1024  # ru_maxrss is in KiB on Linux.
