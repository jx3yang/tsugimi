"""Exact title lookup and FTS5 retrieval on a caller-owned SQLite snapshot."""

import json
import re
import sqlite3

from .contracts import Document
from .ingest import normalize


class LexicalRetriever:
    """Expose a pinned SQLite release to CLI, web and offline comparisons."""

    def __init__(self, db: sqlite3.Connection, *, exact_only: bool = False):
        self.db = db
        self.exact_only = exact_only

    def documents(self) -> list[Document]:
        rows = self.db.execute("SELECT body FROM works ORDER BY id")
        return [
            Document(
                work["id"],
                work["title"],
                work["kind"],
                work["description"] or ", ".join(work.get("tags", [])),
            )
            for (raw,) in rows
            for work in [json.loads(raw)]
        ]

    def retrieve(self, query: str, kind: str, k: int) -> list[int]:
        return [hit["id"] for hit in self.hits(query, kind, k)]

    def hits(self, query: str, kind: str, k: int) -> list[dict]:
        q = normalize(query)
        if (
            not 1 <= len(q) <= 500
            or kind not in ("all", "anime", "manga")
            or not 1 <= k <= 100
        ):
            raise ValueError("invalid query, medium or limit")
        tokens = list(dict.fromkeys(re.findall(r"[^\W_]+", q)))[:32]
        hits: dict[int, dict] = {}

        def collect(sql, term, match):
            for (raw,) in self.db.execute(sql, (term, kind, kind, k)):
                work = json.loads(raw)
                if work["id"] not in hits and len(hits) < k:
                    hits[work["id"]] = {
                        **{
                            f: work[f]
                            for f in ("id", "title", "year", "kind", "source")
                        },
                        "match": match,
                        **(
                            {"upcoming": True}
                            if work.get("metadata", {}).get("status") == "UPCOMING"
                            else {}
                        ),
                        "rank": len(hits) + 1,
                    }

        collect(
            """SELECT body FROM works JOIN titles USING(id)
        WHERE alias=? AND (?='all' OR kind=?) ORDER BY id LIMIT ?""",
            q,
            "exact",
        )
        if not self.exact_only and tokens and len(hits) < k:
            collect(
                """SELECT body FROM terms JOIN works ON terms.rowid=works.id
            WHERE terms MATCH ? AND (?='all' OR kind=?)
            ORDER BY bm25(terms,5,2,1), works.id LIMIT ?""",
                " OR ".join(f'"{t}"' for t in tokens),
                "lexical",
            )
        return list(hits.values())


class StemmedPlots:
    """English word variants on a private immutable research reader."""

    def __init__(self, db: sqlite3.Connection):
        self.db = db
        if not db.execute(
            "SELECT 1 FROM sqlite_temp_master WHERE name='plot_terms'"
        ).fetchone():
            db.execute("SAVEPOINT build_plot_terms")
            try:
                db.execute(
                    "CREATE VIRTUAL TABLE temp.plot_terms USING fts5(body, tokenize='porter unicode61')"
                )
                db.execute(
                    "INSERT INTO temp.plot_terms(rowid,body) SELECT id,json_extract(body,'$.description') FROM works"
                )

            except sqlite3.Error:
                db.execute("ROLLBACK TO build_plot_terms")
                raise
            finally:
                db.execute("RELEASE build_plot_terms")

    def retrieve(self, query: str, kind: str, k: int) -> list[int]:
        tokens = list(dict.fromkeys(re.findall(r"[^\W_]+", normalize(query))))[:32]
        if not tokens:
            return []
        phrase = " OR ".join(f'"{token}"' for token in tokens)
        return [
            i
            for (i,) in self.db.execute(
                """
            SELECT plot_terms.rowid FROM temp.plot_terms JOIN works ON works.id=plot_terms.rowid
            WHERE plot_terms MATCH ? AND (?='all' OR works.kind=?) ORDER BY rank,plot_terms.rowid LIMIT ?
            """,
                (phrase, kind, kind, k),
            )
        ]
