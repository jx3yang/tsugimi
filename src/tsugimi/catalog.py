"""Commit pages independently. Publish only a complete, consistent snapshot."""

import json
import os
import re
import sqlite3
from collections.abc import Callable, Iterable
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from .ingest import EXTRA, Page, Record


class IncompleteRun(ValueError):
    """At least one more source page is required before promotion."""


def _current(root: Path) -> str | None:
    try:
        return (root / "current").read_text()
    except FileNotFoundError:
        return None


def refresh(root: Path, pages: list[dict], run_id: str) -> str:
    """Ingest a full fixture snapshot. Reuse run_id only for exact replay/resume."""
    if not isinstance(run_id, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", run_id):
        raise ValueError("invalid run ID")
    if not isinstance(pages, list) or not pages:
        raise ValueError("empty refresh")
    if (root / "manami-pilot").exists():
        raise ValueError("Pilot directory cannot accept synthetic inputs")
    stage = root / "runs" / run_id
    for page in pages:
        _sync(stage, root, page)
    return _publish(stage, root)


def sync(root: Path, payload: dict) -> None:
    """Append a page to the original single-run demo stage."""
    _sync(root, root, payload)


def _capture_origin(db: sqlite3.Connection, root: Path) -> None:
    # Existing M1 staging databases have only pages and items.
    db.execute(
        "CREATE TABLE IF NOT EXISTS origin(singleton INTEGER PRIMARY KEY, base TEXT, published TEXT)"
    )
    db.execute("INSERT OR IGNORE INTO origin VALUES (1,?,NULL)", (_current(root),))


def _sync(stage: Path, root: Path, payload: dict) -> None:
    if isinstance(payload, dict) and payload.get("errors"):
        raise ValueError("source returned errors")
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, dict) or "Page" not in data:
        raise ValueError("malformed page envelope")
    page = Page.model_validate(data.get("Page"))
    n = page.pageInfo.currentPage
    if not page.media and page.pageInfo.hasNextPage:
        raise ValueError("empty intermediate page")
    stage.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(stage / "stage.db")) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(
            "CREATE TABLE IF NOT EXISTS pages(n INTEGER PRIMARY KEY, more INTEGER, body TEXT)"
        )
        db.execute(
            "CREATE TABLE IF NOT EXISTS items(id INTEGER PRIMARY KEY, body TEXT)"
        )
        _capture_origin(db, root)
        body = page.model_dump_json()
        old = db.execute("SELECT body FROM pages WHERE n=?", (n,)).fetchone()
        if old:
            if json.loads(old[0]) != json.loads(body):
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
    return _publish(root, root)


def _fixture_work(record: Record) -> dict | None:
    return record.display(EXTRA.get((record.type, record.id), []))


def _publish(
    stage: Path, root: Path, render: Callable[[Record], dict | None] = _fixture_work
) -> str:
    # All stages share one writer lock. Readers use the immutable release files.
    with (
        closing(sqlite3.connect(root / "writer.db")) as lock,
        closing(sqlite3.connect(stage / "stage.db")) as db,
        db,
        TemporaryDirectory(dir=root) as tmp,
    ):
        lock.execute("BEGIN IMMEDIATE")
        db.execute("BEGIN IMMEDIATE")
        last = db.execute("SELECT more FROM pages ORDER BY n DESC LIMIT 1").fetchone()
        if last != (0,):
            raise IncompleteRun("incomplete source")
        _capture_origin(db, root)
        origin, published = db.execute("SELECT base,published FROM origin").fetchone()
        current = _current(root)
        if published is not None and published != current:
            raise ValueError("stale refresh run")
        target = Path(tmp) / "search.db"
        rows = db.execute("SELECT body FROM items ORDER BY id")
        projected = (render(Record.model_validate_json(raw)) for (raw,) in rows)
        write_index(target, (work for work in projected if work is not None))
        version = sha256(target.read_bytes()).hexdigest()
        # Replaying after a crash between pointer replacement and bookkeeping
        # is safe if the same content is already current.
        if current not in (origin, version):
            raise ValueError("stale refresh run")
        os.replace(target, root / f"{version}.db")
        pointer = Path(tmp) / "current"
        pointer.write_text(version)
        db.execute("UPDATE origin SET published=?", (version,))
        os.replace(pointer, root / "current")
        return version


def write_index(target: Path, works: Iterable[dict]) -> None:
    with closing(sqlite3.connect(target)) as out, out:
        out.executescript("""
        CREATE TABLE works(id INTEGER PRIMARY KEY, kind TEXT, body TEXT);
        CREATE TABLE titles(alias TEXT, id INTEGER, PRIMARY KEY(alias,id));
        CREATE VIRTUAL TABLE terms USING fts5(aliases,genres,description);
        """)
        for work in works:
            key = work["id"]
            out.execute(
                "INSERT INTO works VALUES (?,?,?)",
                (key, work["kind"], json.dumps(work)),
            )
            out.executemany(
                "INSERT INTO titles VALUES (?,?)",
                [(a, key) for a in work["aliases"]],
            )
            out.execute(
                "INSERT INTO terms(rowid,aliases,genres,description) VALUES (?,?,?,?)",
                (
                    key,
                    " ".join(work["aliases"]),
                    " ".join(work["genres"] + work.get("tags", [])),
                    work["description"],
                ),
            )
        if not out.execute("SELECT 1 FROM works").fetchone():
            raise ValueError("no displayable works")
        out.execute("INSERT INTO terms(terms) VALUES ('integrity-check')")
