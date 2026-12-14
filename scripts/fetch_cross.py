"""Explicit model provisioning. Never called by search or CI."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from tsugimi.cross import FILES, REVISION
from tsugimi.minilm import verify


def fetch(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as scratch:
        for name, (remote, digest) in FILES.items():
            path = root / name
            if path.exists():
                verify(path, digest)
                continue
            url = f"https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2/resolve/{REVISION}/{remote}"
            staged = Path(scratch) / name
            with urlopen(url, timeout=90) as response:
                staged.write_bytes(response.read(30_000_000))
            verify(staged, digest)
            os.link(staged, path)


if __name__ == "__main__":
    fetch(Path(".cache/cross"))
