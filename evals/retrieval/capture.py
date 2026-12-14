"""Freeze research rankings across methods for local blind review."""

import argparse
import json
import os
import sqlite3
from contextlib import closing
from copy import copy
from hashlib import file_digest
from pathlib import Path
from tempfile import NamedTemporaryFile

from tsugimi.lexical import LexicalRetriever
from tsugimi.recommend import Ranker
from tsugimi.research import Settings

from .experiment import load_cases


def compare(engine: Ranker, query: str, k: int = 100) -> dict[str, list[int]]:
    if not engine.channel or engine.method != "hybrid":
        raise ValueError("Expected hybrid engine")
    plain = copy(engine)
    plain.scorer = None
    plain.channel = copy(engine.channel)
    plain.channel.themes = {}
    dense = copy(plain)
    dense.method = "dense"
    metadata = copy(plain)
    metadata.method = "metadata"
    metadata.channel = None
    methods = {"metadata": metadata, "dense": dense, "hybrid": plain}
    if engine.channel.themes:
        expanded = copy(engine)
        expanded.scorer = None
        methods["expanded"] = expanded
    if engine.scorer:
        cross = copy(plain)
        cross.scorer = engine.scorer
        methods["cross"] = cross
    # Raw BM25 is a deliberately unfiltered historical control.
    rankings = {"bm25": LexicalRetriever(engine.db).retrieve(query, "anime", k)}
    for name, ranker in methods.items():
        result = ranker.query(query, "anime", k)
        if result.get("reranker") == "fallback" or result.get("unresolved"):
            raise ValueError("Failed reranker or unresolved reference")
        rankings[name] = [h["id"] for h in result["hits"]]
    return rankings


def capture(database: Path, queries: Path, output: Path, settings: Settings) -> None:
    cases = load_cases(queries)
    if output.exists() or any(c.kind != "anime" for c in cases):
        raise ValueError("Use an unused output and anime cases")
    with database.open("rb") as src:
        version = file_digest(src, "sha256").hexdigest()
    uri = database.resolve().as_uri() + "?mode=ro"
    with (
        closing(sqlite3.connect(uri, uri=True)) as db,
        NamedTemporaryFile(dir=output.parent, mode="w", encoding="utf8") as tmp,
    ):
        engine = settings.ranker(db, database)
        for c in cases:
            row = {
                "qid": c.qid,
                "query": c.query,
                "task": c.task,
                "kind": c.kind,
                "split": c.split,
                "rankings": compare(engine, c.query),
            }
            tmp.write(json.dumps(row) + "\n")
        tmp.flush()
        with database.open("rb") as src:
            if version != file_digest(src, "sha256").hexdigest():
                raise ValueError("Catalog changed during capture")
        os.link(tmp.name, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("queries", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path, default=Path(".cache/minilm"))
    parser.add_argument("--vectors", type=Path)
    parser.add_argument("--enrichment", type=Path)
    parser.add_argument("--cross", type=Path)
    args = parser.parse_args()
    capture(
        args.database,
        args.queries,
        args.output,
        Settings("hybrid", args.vectors, args.model, args.enrichment, args.cross),
    )
