import json
import sqlite3
from collections import Counter

import pytest

from evals.retrieval.generate import TAGS, generate


def catalog(path):
    with sqlite3.connect(path) as db:
        db.execute("create table works(id integer primary key, body text)")
        for i in range(1, 201):
            title = f"Island {i}"
            work = {
                "id": i,
                "kind": "anime",
                "title": title,
                "aliases": [title.lower(), f"common {i % 10}"],
                "format": "TV",
                "description": "x" * 80,
                "tags": [tag for j, tag in enumerate(TAGS) if (i + j) % 5 < 4],
                "genres": [],
            }
            db.execute("insert into works values(?,?)", (i, json.dumps(work)))


def test_seeded_generation(tmp_path):
    db = tmp_path / "catalog.db"
    catalog(db)
    first = tmp_path / "first.jsonl"
    second = tmp_path / "second.jsonl"
    generate(db, first, count=200)
    generate(db, second, count=200)
    assert first.read_bytes() == second.read_bytes()
    rows = list(map(json.loads, first.read_text().splitlines()))
    assert (
        len({r["qid"] for r in rows}) == len({r["query"].lower() for r in rows}) == 200
    )
    assert Counter(r["task"] for r in rows) == {
        "similar": 100,
        "lookup": 30,
        "discover": 70,
    }
    assert sum(bool(r["exclude"]) for r in rows) == 35
    assert {len(r["references"]) for r in rows} == {0, 1, 2, 3}
    for r in rows:
        assert len(set(r["references"])) == len(r["references"])
        assert set(r["include"]).isdisjoint(r["exclude"])
        assert "common" not in r["query"] and "grades" not in r
        for wid in r["references"]:
            assert f"island {wid}" in r["query"].lower()
    with pytest.raises(FileExistsError):
        generate(db, first, count=200)


def test_small_catalog(tmp_path):
    db = tmp_path / "catalog.db"
    catalog(db)
    output = tmp_path / "q.jsonl"
    with pytest.raises(ValueError):
        generate(db, output)
    assert not output.exists()
