"""Fetch the four documented pilot recordings and prepare local WAV fixtures."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import tomllib
from urllib.request import Request, urlopen


def prepare(output: Path) -> None:
    if output.exists() or output.is_symlink():
        raise ValueError(f"output directory already exists: {output}")
    config = Path(__file__).with_name("pitch_pilot.toml")
    recordings = tomllib.loads(config.read_text(encoding="utf-8"))["recording"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".pitch-pilot-") as temp:
        workspace = Path(temp)
        staging = workspace / "pilot"
        staging.mkdir()
        manifest = []
        for recording in recordings:
            name = recording["id"]
            request = Request(recording["media"], headers={
                "User-Agent": "Tarabit pitch evaluation (https://github.com/alsiniz/tarabit)"
            })
            with urlopen(request, timeout=30) as response:
                data = response.read(8 * 1024**2)
            if sha256(data).hexdigest() != recording["source_sha256"]:
                raise ValueError(f"{name}: source SHA-256 does not match")
            compressed = workspace / name
            compressed.write_bytes(data)
            wave = staging / f"{name}.wav"
            subprocess.run([
                "ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(compressed),
                "-map", "0:a:0", "-map_metadata", "-1", "-fflags", "+bitexact",
                "-flags:a", "+bitexact", "-ac", "1", "-ar", "24000",
                "-c:a", "pcm_s16le", str(wave),
            ], check=True)
            fields = {
                "id": name, "audio": wave.name, "sha256": sha256(wave.read_bytes()).hexdigest(),
                "source": recording["source"], "license": recording["license"],
                "attribution": recording["attribution"], "end_seconds": recording["end_seconds"],
            }
            manifest.append("[[clip]]\n" + "\n".join(
                f"{key} = {json.dumps(value)}" for key, value in fields.items()
            ) + "\n")
        (staging / "manifest.toml").write_text("\n".join(manifest), encoding="utf-8")
        staging.rename(output)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="new fixture directory")
    args = parser.parse_args()
    try:
        prepare(args.directory)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"pitch pilot preparation: {exc}", file=sys.stderr)
        return 1
    print(args.directory / "manifest.toml")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
