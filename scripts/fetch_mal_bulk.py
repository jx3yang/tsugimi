"""Download one pinned public anime metadata file for local research."""

import argparse
import csv
import io
import json
import os
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile


@dataclass(frozen=True)
class Release:
    filename: str
    url: str
    digest: str
    size: int


BASE = "https://www.kaggle.com/api/v1/datasets/download/"
RELEASES = {
    "2026": Release(
        "anime-dataset-2026.csv",
        BASE + "darkbarrierhub/anime-dataset-2026?datasetVersionNumber=1",
        "2c18370bf778b8e09cc5a3c6123a8b4440f3274b7e6a7ef32ea50200bc843854",
        20_201_033,
    ),
    "2023": Release(
        "anime-dataset-2023.csv",
        BASE
        + "dbdmobile/myanimelist-dataset/anime-dataset-2023.csv?datasetVersionNumber=5",
        "60fbcd6772f0bdad1bad1824486a6a87d0df1e69a6323f8d9eca6c8bc7218115",
        15_924_739,
    ),
}
MAX_ARCHIVE = 8_000_000


def verify(data: bytes, release: Release) -> None:
    if len(data) != release.size or sha256(data).hexdigest() != release.digest:
        raise ValueError("MAL metadata checksum mismatch")


def fetch(path: Path, release: Release) -> None:
    if path.exists():
        with path.open("rb") as cached:
            verify(cached.read(release.size + 1), release)
        return
    # One file, one request. No polling, parallel requests or automatic retries.
    with urlopen(release.url, timeout=60) as response:
        payload = response.read(MAX_ARCHIVE + 1)
    if len(payload) > MAX_ARCHIVE:
        raise ValueError("MAL metadata archive too large")
    with ZipFile(io.BytesIO(payload)) as archive:
        if (
            archive.namelist() != [release.filename]
            or archive.getinfo(release.filename).file_size != release.size
        ):
            raise ValueError("Unexpected archive member or size")
        data = archive.read(release.filename)
    verify(data, release)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent) as tmp:
        tmp.write(data)
        tmp.flush()
        os.link(tmp.name, path)


def summarize(path: Path) -> dict[str, int]:
    rows = descriptions = ratings = 0
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            rows += 1
            synopsis = row["Synopsis"].strip()
            descriptions += not synopsis.startswith("No synopsis") and synopsis not in {
                "",
                "UNKNOWN",
                "No description available for this anime.",
            }
            ratings += row["Rating"].strip() not in {"", "UNKNOWN"}
    return {"rows": rows, "nonplaceholder_synopses": descriptions, "ratings": ratings}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", choices=RELEASES, default="2026")
    release = RELEASES[parser.parse_args().year]
    target = Path(".cache") / release.filename
    fetch(target, release)
    print(json.dumps(summarize(target)))
