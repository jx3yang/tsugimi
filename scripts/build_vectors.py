"""Build a private, pinned cache from an immutable local catalog."""

import argparse
import os
from pathlib import Path

from tsugimi.vectors import build, load

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    if not args.destination.exists():
        build(args.database, args.model, args.destination, args.workers)
    ids, vectors = load(args.destination, args.database)
    print(f"Loaded {len(ids)} vectors of dimension {vectors.shape[1]}")
