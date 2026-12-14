"""Fetch the pinned companion archive and audit both CSVs without extracting rows."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from io import TextIOWrapper
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

URL = "https://www.kaggle.com/api/v1/datasets/download/patelris/anime-and-manga-dataset-2026?datasetVersionNumber=6"
SHA256 = "931a7aa126022949d10ebd621888df7084904ac707af5fda6b75139f2954cbcb"


def verify(path: Path):
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != SHA256:
            raise ValueError("Unexpected archive checksum")


def fetch(path: Path):
    if path.exists():
        verify(path)
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        tmp = Path(folder) / "archive.zip"
        with urlopen(URL, timeout=60) as response:
            tmp.write_bytes(response.read(26_000_000))
        verify(tmp)
        tmp.replace(path)


def coverage(file: TextIOWrapper) -> dict:
    rows = csv.DictReader(file, strict=True)
    if not {"mal_id", "title", "synopsis"}.issubset(rows.fieldnames or []):
        raise ValueError("Unexpected metadata schema")
    nonempty: Counter[str] = Counter()
    ids: Counter[int] = Counter()
    candidates = set()
    for row in rows:
        if None in row or None in row.values():
            raise ValueError("Inconsistent CSV row")
        key = int(row["mal_id"])
        if key <= 0:
            raise ValueError("Invalid MAL ID")
        ids[key] += 1
        nonempty.update(k for k, v in row.items() if v.strip())
        text = " ".join(row["synopsis"].split())
        if (
            row["title"].strip()
            and len(text) >= 60
            and not text.casefold().startswith("no synopsis")
        ):
            candidates.add(key)
    return {
        "rows": ids.total(),
        "unique_ids": len(ids),
        "repeated_ids": sum(n > 1 for n in ids.values()),
        "candidate_ids": sum(ids[key] == 1 for key in candidates),
        "nonempty": dict(nonempty),
    }


def report(path: Path) -> dict:
    verify(path)
    result = {}
    with ZipFile(path) as archive:
        for kind in ("anime", "manga"):
            with TextIOWrapper(
                archive.open(f"{kind}_dataset.csv"), encoding="utf-8-sig", newline=""
            ) as file:
                result[kind] = coverage(file)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path(".cache/patelris.zip"))
    args = parser.parse_args()
    if not args.archive.exists():
        fetch(args.archive)
    print(json.dumps(report(args.archive), indent=2))
