"""Provision the pinned Linux x64 CPU runtime and Q4 model for local evaluation."""

import os
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from tsugimi.enrich import digest

RUNTIME = "llama-b13269"
BUNDLE = "b959b714177c61bd86e0bb227c930513e592ca2d27b84b35dbc81bf879e02bd4"
WEIGHTS = "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"
REVISION = "91cad51170dc346986eccefdc2dd33a9da36ead9"
MODEL = "Qwen/Qwen2.5-1.5B-Instruct-GGUF"


def _fetch(path: Path, url: str, checksum: str, size: int) -> None:
    if not path.exists():
        with TemporaryDirectory(dir=path.parent) as scratch:
            stage = Path(scratch) / "part"
            with urlopen(url, timeout=120) as source, stage.open("xb") as out:
                while chunk := source.read(1 << 20):
                    out.write(chunk)
                    if out.tell() > size:
                        raise ValueError("Unexpected asset size")
            if digest(stage) != checksum:
                raise ValueError("Unexpected downloaded asset digest")
            os.replace(stage, path)
    if digest(path) != checksum:
        raise ValueError("Unexpected cached asset digest")


def fetch_runtime(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    bundle = root / "llama.tar.gz"
    _fetch(
        bundle,
        f"https://github.com/ggml-org/llama.cpp/releases/download/b13269/{RUNTIME}-bin-ubuntu-x64.tar.gz",
        BUNDLE,
        24235618,
    )
    if not (root / RUNTIME).exists():
        with TemporaryDirectory(dir=root) as scratch, tarfile.open(bundle) as archive:
            archive.extractall(scratch, filter="data")
            os.rename(Path(scratch) / RUNTIME, root / RUNTIME)


def fetch(root: Path) -> None:
    fetch_runtime(root)
    _fetch(
        root / "model.gguf",
        f"https://huggingface.co/{MODEL}/resolve/{REVISION}/qwen2.5-1.5b-instruct-q4_k_m.gguf",
        WEIGHTS,
        1117320736,
    )


if __name__ == "__main__":
    fetch(Path(".cache/teacher"))
