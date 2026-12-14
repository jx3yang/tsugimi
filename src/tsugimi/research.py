"""Explicit local research only. No serving pointer or public API."""

import os
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from .catalog import write_index
from .channels import SemanticChannel
from .coverage import select
from .lexical import LexicalRetriever
from .recommend import Ranker, route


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


@dataclass(frozen=True)
class Settings:
    method: str = "metadata"
    vectors: Path | None = None
    model: Path = Path(".cache/minilm")
    enrichment: Path | None = None
    cross: Path | None = None
    stem: bool = False

    def ranker(self, db: sqlite3.Connection, database: Path) -> Ranker:
        if self.stem and self.method != "hybrid":
            raise ValueError("Stemming requires hybrid retrieval")
        if self.method == "metadata":
            if self.enrichment or self.vectors or self.cross:
                raise ValueError("Use dense or hybrid for semantic inputs")
            return Ranker(db)
        try:
            channel = SemanticChannel.open(
                database,
                self.vectors or database.with_name("vectors.npz"),
                self.model,
                self.enrichment,
            )
            scorer = None
            if self.cross:
                from .cross import CrossEncoder

                scorer = CrossEncoder(self.cross)
        except (ImportError, OSError, ValueError) as exc:
            raise RuntimeError(
                "Check semantic dependencies, local weights and catalog-matched inputs"
            ) from exc
        return Ranker(
            db, method=self.method, channel=channel, scorer=scorer, stem=self.stem
        )


def query_index(
    root: Path,
    query: str,
    k: int,
    *,
    lexical: bool = False,
    settings: Settings = Settings(),
) -> dict:
    uri = (root / "research.sqlite").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        if (
            settings.method != "metadata"
            or settings.enrichment
            or settings.vectors
            or settings.stem
            or settings.cross
        ):
            if lexical:
                raise ValueError("Conflicting retrieval methods")
            return settings.ranker(db, root / "research.sqlite").query(
                query, "anime", k
            )
        if not lexical and (result := route(db, query, "anime", k)) is not None:
            return result
        return {
            "strategy": "lexical",
            "hits": LexicalRetriever(db).hits(query, "anime", k),
        }


def find(root: Path, query: str, k: int) -> list[dict]:
    return query_index(root, query, k)["hits"]
