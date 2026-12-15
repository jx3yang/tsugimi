"""Fetch or verify the immutable Qwen3 student files without loading remote code."""

import argparse
import os
from hashlib import file_digest
from pathlib import Path
from urllib.request import Request, urlopen

MODEL = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
FILES = {
    "LICENSE": (
        11343,
        "832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e",
    ),
    "config.json": (
        726,
        "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd",
    ),
    "generation_config.json": (
        239,
        "2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2",
    ),
    "tokenizer.json": (
        11422654,
        "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    ),
    "tokenizer_config.json": (
        9732,
        "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
    ),
    "model.safetensors": (
        1503300328,
        "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b",
    ),
}


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def provision(
    folder: Path, fetch: bool = False, *, model=MODEL, revision=REVISION, files=FILES
) -> None:
    for name, (size, expected) in files.items():
        path = folder / name
        if fetch and not path.exists():
            folder.mkdir(parents=True, exist_ok=True)
            partial = path.with_name(name + ".part")
            offset = partial.stat().st_size if partial.exists() else 0
            if offset < size:
                req = Request(
                    f"https://huggingface.co/{model}/resolve/{revision}/{name}",
                    headers={"Range": f"bytes={offset}-"},
                )
                with urlopen(req, timeout=120) as source:
                    if offset and (
                        source.status != 206
                        or not source.headers.get("Content-Range", "").startswith(
                            f"bytes {offset}-"
                        )
                    ):
                        raise ValueError("Cannot resume partial download")
                    with partial.open("ab") as out:
                        while chunk := source.read(1024 * 1024):
                            if out.tell() + len(chunk) > size:
                                raise ValueError("Asset exceeds declared size")
                            out.write(chunk)
            if digest(partial) != expected:
                raise ValueError(f"Unexpected digest for {partial}")
            os.replace(partial, path)
        elif digest(path) != expected:
            raise ValueError(f"Unexpected digest for {name}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path(".cache/student-base"))
    p.add_argument("--fetch", action="store_true")
    args = p.parse_args()
    provision(args.base, args.fetch)
