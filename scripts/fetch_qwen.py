"""Provision the pinned local theme scoring model once."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from tsugimi.enrich import FILES, MODEL, REVISION, digest


def fetch(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as directory:
        for name, (remote, expected) in FILES.items():
            path = root / name
            if path.exists():
                if digest(path) != expected:
                    raise ValueError(f"Unexpected existing {name} digest")
                continue
            url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{remote}"
            stage = Path(directory) / name
            with urlopen(url, timeout=90) as source, stage.open("xb") as out:
                while chunk := source.read(1024 * 1024):
                    out.write(chunk)
                    if out.tell() > 520_000_000:
                        raise ValueError("Model file exceeds expected size")
            if digest(stage) != expected:
                raise ValueError(f"Unexpected {name} digest")
            os.replace(stage, path)


if __name__ == "__main__":
    fetch(Path(".cache/qwen"))
