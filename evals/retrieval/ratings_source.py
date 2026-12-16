"""Check upstream revision or fetch the two pinned public research files."""

import argparse
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen

from .learn import digest
from .ratings_graph import FILES, REVISION

NAME = "mramazan/User-Animelist-Dataset"
SIZES = {"animes.csv": 10816239, "ratings.npy": 1778046080}
FOLDER = Path(".cache/ratings")


def promote(partial: Path, target: Path):
    if (
        partial.stat().st_size != SIZES[target.name]
        or digest(partial) != FILES[target.name]
    ):
        raise ValueError(
            f"Invalid {target.name} snapshot. Inspect the partial file before retrying."
        )
    os.link(partial, target)
    partial.unlink()


def fetch(target: Path):
    name = target.name
    if target.exists():
        if digest(target) != FILES[name]:
            raise ValueError(f"Unexpected cached {name}")
        return
    partial = target.with_suffix(target.suffix + ".part")
    if not partial.exists():
        partial.touch(mode=0o600, exist_ok=False)
    start = partial.stat().st_size
    expected = SIZES[name]
    if start < expected:
        request = Request(
            f"https://huggingface.co/datasets/{NAME}/resolve/{REVISION}/{name}?download=true"
        )
        if start:
            request.add_header("Range", f"bytes={start}-")
        with urlopen(request, timeout=90) as response:
            if start and (
                response.status != 206
                or response.headers.get("Content-Range")
                != f"bytes {start}-{expected - 1}/{expected}"
            ):
                raise ValueError("Resume not honored. Partial download unchanged.")
            with partial.open("ab") as out:
                while block := response.read(1024 * 1024):
                    if out.tell() + len(block) > expected:
                        raise ValueError("Unexpected response size")
                    out.write(block)
    promote(partial, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Download or resume the pinned July 2025 revision only",
    )
    args = parser.parse_args()
    if not args.fetch:
        with urlopen(
            f"https://huggingface.co/api/datasets/{NAME}", timeout=30
        ) as response:
            meta = json.load(response)
        print(
            json.dumps(
                {
                    "pinned": REVISION,
                    "latest": meta["sha"],
                    "published": meta["lastModified"],
                    "review_needed": meta["sha"] != REVISION,
                }
            )
        )
        return
    FOLDER.mkdir(parents=True, exist_ok=True)
    for filename in FILES:
        fetch(FOLDER / filename)
        print(f"Verified {filename}")


if __name__ == "__main__":
    main()
