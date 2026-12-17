"""Mechanical discovery checks on Hybrid's first five, before reranking."""

import argparse
import json
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from evals.retrieval.discovery_suite import implicit_rows, rows
from tsugimi.intent import canonical, parse
from tsugimi.minilm import MiniLM
from tsugimi.research import Settings

from . import discovery, reference_search
from .supervision import DB, SOURCES, digest


def violation(work, constraints):
    """Negative tag check is catalog-only. Unknown duration stays unknown."""
    if "exclude" in constraints:
        features = {canonical(t) for t in [*work["genres"], *work["tags"]]}
        return constraints["exclude"] in features
    if work["format"].lower() != constraints["format"]:
        return True
    if "duration_lt_seconds" not in constraints:
        return False
    duration = work["metadata"].get("duration") or {}
    if duration.get("unit") != "SECONDS" or not duration.get("value"):
        return None
    return duration["value"] >= constraints["duration_lt_seconds"]


def replay(engine, requests):
    # Keep the same 128-token MiniLM query path in-process. Avoid spawning
    # one copy of the ONNX runtime per query. Check parity once per run.
    encoder = MiniLM(Path(".cache/minilm"))
    encoder.tokenizer.enable_truncation(max_length=128)

    def encode(*, text, encode_only):
        if not encode_only:
            raise ValueError("Expected encode only")
        return {"vector": encoder.encode_queries([text])[0]}

    for index, row in enumerate(requests):
        text = row["query"]
        if parse(text, engine.aliases).mode not in {"discover", "search"}:
            yield dict(row, status="misrouted", ids=[])
            continue
        try:
            with patch.object(reference_search, "helper", encode):
                result = discovery.retrieve(engine, text, -1 - index)
        except ValueError as exc:
            if not str(exc).startswith("No matches for these filters"):
                raise
            yield dict(row, status="empty", ids=[])
            continue
        if index == 0 and result != discovery.retrieve(engine, text, -1):
            raise ValueError("Encoder path drift")
        ids = result["ids"]
        checks = (
            [violation(engine.works[i], row["constraints"]) for i in ids[:5]]
            if row["constraints"]
            else []
        )
        yield dict(
            row, status="ok" if len(ids) >= 5 else "short", ids=ids, checks=checks
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--implicit", action="store_true")
    args = parser.parse_args()
    for path in (DB, DB.with_name("vectors.npz")):
        if digest(path) != SOURCES[path]:
            raise ValueError("Changed data")
    suite = implicit_rows if args.implicit else rows
    requests = [r for r in suite() if r["split"] == "eval"]
    counts = Counter()
    with (
        closing(sqlite3.connect(DB.resolve().as_uri() + "?mode=ro", uri=True)) as db,
        args.output.open("x") as out,
    ):
        engine = Settings("hybrid").ranker(db, DB)
        for r in replay(engine, requests[:8] if args.pilot else requests):
            print(json.dumps(r), file=out, flush=True)
            counts[r["status"]] += 1
            if args.implicit:
                work, include, exclude = discovery.profile(r["query"])
                prefix = r["variant"]
                counts[prefix + "_metadata"] += bool(work["genres"])
                counts[prefix + "_hard_filters"] += bool(
                    include or exclude or parse(r["query"], {}).any_of
                )
            if checks := r.get("checks"):
                counts[r["intent"] + "_queries"] += 1
                counts[r["intent"] + "_any_violation"] += any(checks)
                counts[r["intent"] + "_violations"] += checks.count(True)
                counts[r["intent"] + "_unknown"] += checks.count(None)
    print(dict(counts))


if __name__ == "__main__":
    main()
