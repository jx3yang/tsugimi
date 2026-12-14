"""Explicit local research only. No serving pointer or public API."""

import os
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from .catalog import write_index
from .coverage import select
from .search import LexicalRetriever


def build(root: Path, data: dict, *, mal: Path | None = None) -> dict:
    works, stats = select(data)
    if mal is not None:
        from .enrichment import enrich

        stats.update(enrich(works, data, mal))
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as tmp:
        target = Path(tmp) / "research.sqlite"
        write_index(target, works)
        os.replace(target, root / "research.sqlite")
    return stats


def find(root: Path, query: str, k: int) -> list[dict]:
    uri = (root / "research.sqlite").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        return LexicalRetriever(db).hits(query, "anime", k)
