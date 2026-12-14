"""Commit pages independently. Publish only a complete, consistent snapshot."""

import json
import os
import sqlite3
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from .ingest import EXTRA, Page, Record


def sync(root: Path, payload: dict) -> None:
    if payload.get("errors"):
        raise ValueError("source returned errors")
    page = Page.model_validate((payload.get("data") or {}).get("Page"))
    n = page.pageInfo.currentPage
    if not page.media and page.pageInfo.hasNextPage:
        raise ValueError("empty intermediate page")
    root.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(root / "stage.db")) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(
            "CREATE TABLE IF NOT EXISTS pages(n INTEGER PRIMARY KEY, more INTEGER, body TEXT)"
        )
        db.execute(
            "CREATE TABLE IF NOT EXISTS items(id INTEGER PRIMARY KEY, body TEXT)"
        )
        body = page.model_dump_json()
        old = db.execute("SELECT body FROM pages WHERE n=?", (n,)).fetchone()
        if old:
            if old[0] != body:
                raise ValueError("page changed during replay")
            return
        last = db.execute(
            "SELECT n,more FROM pages ORDER BY n DESC LIMIT 1"
        ).fetchone() or (0, True)
        if not last[1] or n != last[0] + 1:
            raise ValueError("unexpected page")
        db.executemany(
            "INSERT INTO items VALUES (?,?)",
            [(r.key, r.model_dump_json()) for r in page.media],
        )
        db.execute(
            "INSERT INTO pages VALUES (?,?,?)", (n, page.pageInfo.hasNextPage, body)
        )


def publish(root: Path) -> str:
    with (
        closing(sqlite3.connect(root / "stage.db")) as db,
        db,
        TemporaryDirectory(dir=root) as tmp,
    ):
        db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT more FROM pages ORDER BY n DESC LIMIT 1").fetchone() != (
            0,
        ):
            raise ValueError("incomplete source")
        target = Path(tmp) / "search.db"
        with closing(sqlite3.connect(target)) as out, out:
            out.executescript("""
            CREATE TABLE works(id INTEGER PRIMARY KEY, kind TEXT, body TEXT);
            CREATE TABLE titles(alias TEXT, id INTEGER, PRIMARY KEY(alias,id));
            CREATE VIRTUAL TABLE terms USING fts5(aliases,genres,description);
            """)
            for (raw,) in db.execute("SELECT body FROM items ORDER BY id"):
                r = Record.model_validate_json(raw)
                work = r.display(EXTRA.get((r.type, r.id), []))
                if not work:
                    continue
                out.execute(
                    "INSERT INTO works VALUES (?,?,?)",
                    (r.key, work["kind"], json.dumps(work)),
                )
                out.executemany(
                    "INSERT INTO titles VALUES (?,?)",
                    [(a, r.key) for a in work["aliases"]],
                )
                out.execute(
                    "INSERT INTO terms(rowid,aliases,genres,description) VALUES (?,?,?,?)",
                    (
                        r.key,
                        " ".join(work["aliases"]),
                        " ".join(work["genres"]),
                        work["description"],
                    ),
                )
            if not out.execute("SELECT 1 FROM works").fetchone():
                raise ValueError("no displayable works")
            out.execute("INSERT INTO terms(terms) VALUES ('integrity-check')")
        version = sha256(target.read_bytes()).hexdigest()
        os.replace(target, root / f"{version}.db")
        pointer = Path(tmp) / "current"
        pointer.write_text(version)
        os.replace(pointer, root / "current")
        return version
