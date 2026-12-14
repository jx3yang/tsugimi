import json
import re
import sqlite3
from contextlib import closing, contextmanager
from hashlib import sha256
from pathlib import Path
from threading import Lock

from .ingest import normalize
from .lexical import LexicalRetriever
from .recommend import route
from .retrieval import DenseRetriever, Encoder, HybridRetriever


@contextmanager
def snapshot(root: Path):
    version = (root / "current").read_text()
    if not re.fullmatch("[0-9a-f]{64}", version):
        raise OSError("invalid release pointer")
    path = root / f"{version}.db"
    if sha256(path.read_bytes()).hexdigest() != version:
        raise OSError("invalid release checksum")
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        yield version, db


class SemanticIndex:
    """Cache only vectors. Each request owns its SQLite reader."""

    def __init__(self, encoder: Encoder):
        self.encoder = encoder
        self.lock = Lock()
        self.cached: tuple[str, DenseRetriever] | None = None

    def get(self, version: str, lexical: LexicalRetriever) -> DenseRetriever:
        with self.lock:
            if self.cached is None or self.cached[0] != version:
                self.cached = (
                    version,
                    DenseRetriever(lexical.documents(), self.encoder),
                )
            return self.cached[1]


def search(
    root: Path,
    query: str,
    kind: str = "all",
    k: int = 10,
    *,
    index: SemanticIndex | None = None,
) -> dict:
    with snapshot(root) as (version, db):
        result = route(db, query, kind, k)
        if result is not None:
            return {"release": version, **result}
        lexical = LexicalRetriever(db)
        if index is None:
            return {
                "release": version,
                "strategy": "lexical",
                "hits": lexical.hits(query, kind, k),
            }
        hits = LexicalRetriever(db, exact_only=True).hits(query, kind, k)
        if len(hits) < k and re.search(r"[^\W_]", normalize(query)):
            hybrid = HybridRetriever(lexical, index.get(version, lexical))
            seen = {h["id"] for h in hits}
            for wid in hybrid.retrieve(query, kind, k):
                if wid in seen:
                    continue
                raw = db.execute(
                    "SELECT body FROM works WHERE id=?", (wid,)
                ).fetchone()[0]
                work = json.loads(raw)
                hits.append(
                    {
                        **{
                            field: work[field]
                            for field in ("id", "title", "year", "kind", "source")
                        },
                        "match": "hybrid",
                        **(
                            {"upcoming": True}
                            if work.get("metadata", {}).get("status") == "UPCOMING"
                            else {}
                        ),
                        "rank": len(hits) + 1,
                    }
                )
                if len(hits) == k:
                    break
        return {"release": version, "strategy": "hybrid", "hits": hits}
