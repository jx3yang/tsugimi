"""Mechanical checks on fictional examples, never a relevance benchmark."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from tsugimi.catalog import publish, sync
from tsugimi.ingest import demo
from tsugimi.search import search

from .metrics import score

# Fixture IDs are stable for this synthetic source only.
CASES = [
    ("Glass Harbor", "manga", 3),
    ("Harbor of Glass", "anime", 2),
    ("lighthouse", "all", 2),
    ("botanist", "all", 11),
    ("railway", "all", 6),
    ("Paper Moon", "manga", 5),
]


def run(root: Path) -> dict:
    for page in demo():
        sync(root, page)
    version = publish(root)
    scores = []
    for query, kind, target in CASES:
        found = search(root, query, kind, 100)
        grades = dict.fromkeys([2, 3, 5, 6, 11], 0)
        grades[target] = 2
        scores.append(score([row["id"] for row in found["hits"]], grades))
    return {
        "dataset": "fictional-smoke",
        "release": version,
        "queries": len(CASES),
        "metrics": {
            name: sum(s[name] for s in scores) / len(scores) for name in scores[0]
        },
    }


if __name__ == "__main__":
    with TemporaryDirectory() as root:
        print(json.dumps(run(Path(root)), indent=2))
