"""Pinned CUDA 12.8 binaries for the Ubuntu x86-64 listwise experiment."""

import os
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

from .fetch_teacher import RUNTIME, _fetch

CUDA = f"{RUNTIME}-bin-ubuntu-cuda-12.8-x64"
LIBS = f"cudart-{CUDA}"
PACKAGES = {
    CUDA: (
        RUNTIME,
        "ae51d5135440cf6f2030bb29013586048ae3d5b62f188456bdbfaa243b8af486",
        253495183,
    ),
    LIBS: (
        LIBS,
        "089520ae3a1c8b49987f1d00cda51dfbafdf367b499212a474efb080c4ecccdd",
        594379620,
    ),
}


def fetch_cuda(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for name, (directory, sha, size) in PACKAGES.items():
        bundle = root / f"{name}.tar.gz"
        _fetch(
            bundle,
            f"https://github.com/ggml-org/llama.cpp/releases/download/b13269/{bundle.name}",
            sha,
            size,
        )
        if not (root / directory).exists():
            with (
                TemporaryDirectory(dir=root) as scratch,
                tarfile.open(bundle) as archive,
            ):
                archive.extractall(scratch, filter="data")
                os.rename(Path(scratch) / directory, root / directory)


def environment(assets: Path) -> dict[str, str]:
    paths = [str((assets / name).resolve()) for name in (LIBS, RUNTIME)]
    if os.environ.get("LD_LIBRARY_PATH"):
        paths.append(os.environ["LD_LIBRARY_PATH"])
    return {**os.environ, "LD_LIBRARY_PATH": os.pathsep.join(paths)}
