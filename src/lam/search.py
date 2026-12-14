import json
import re
import sqlite3
from contextlib import closing, contextmanager
from hashlib import sha256
from pathlib import Path

from .ingest import normalize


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


def search(root: Path, query: str, kind: str = "all", k: int = 10) -> dict:
    q = normalize(query)
    if (
        not 1 <= len(q) <= 500
        or kind not in ("all", "anime", "manga")
        or not 1 <= k <= 100
    ):
        raise ValueError("invalid query, medium or limit")
    tokens = list(dict.fromkeys(re.findall(r"[^\W_]+", q)))[:32]
    hits: dict[int, dict] = {}
    with snapshot(root) as (version, db):

        def collect(sql, term, match):
            for (raw,) in db.execute(sql, (term, kind, kind, k)):
                work = json.loads(raw)
                if work["id"] not in hits and len(hits) < k:
                    hits[work["id"]] = {
                        **{
                            f: work[f]
                            for f in ("id", "title", "year", "kind", "source")
                        },
                        "match": match,
                        "rank": len(hits) + 1,
                    }

        collect(
            """SELECT body FROM works JOIN titles USING(id)
        WHERE alias=? AND (?='all' OR kind=?) ORDER BY id LIMIT ?""",
            q,
            "exact",
        )
        if tokens and len(hits) < k:
            collect(
                """SELECT body FROM terms JOIN works ON terms.rowid=works.id
            WHERE terms MATCH ? AND (?='all' OR kind=?)
            ORDER BY bm25(terms,5,2,1), works.id LIMIT ?""",
                " OR ".join(f'"{t}"' for t in tokens),
                "lexical",
            )
        return {"release": version, "strategy": "lexical", "hits": list(hits.values())}
