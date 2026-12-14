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
