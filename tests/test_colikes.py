import json
import sqlite3
from contextlib import closing

import pytest

from evals.retrieval import colikes

np = pytest.importorskip("numpy")


def test_aggregate(tmp_path, monkeypatch):
    database = tmp_path / "works.db"
    with closing(sqlite3.connect(database)) as db, db:
        db.execute("CREATE TABLE works(id INTEGER PRIMARY KEY,body TEXT)")
        for i in [1, 2, 3]:
            db.execute(
                "INSERT INTO works VALUES (?,?)",
                (2 * i, json.dumps({"mal_id": 100 + i})),
            )
    rows = []
    for i in range(20):
        rows.extend(
            [
                (str(i), 101, 10),
                (str(i), 102, 8 if i < 10 else 7),
                (str(i), 103, 10 if i < 9 else -1),
            ]
        )
    monkeypatch.setattr(colikes, "ratings", lambda _: iter(rows))
    output = tmp_path / "likes.npz"
    colikes.build(database, tmp_path, output)
    index = colikes.load(output, database)
    assert index.support(2, 4) == index.support(4, 2) == 10
    assert index.score(2, 4) == pytest.approx(10 / (200**0.5) * 10 / 60)
    assert index.support(2, 6) == index.score(2, 6) == 0


def test_degree_is_evaluated_before_mapping(monkeypatch):
    rows = [("a", i, 8) for i in range(201)] + [("b", 1, 9), ("b", 2, -1), ("b", 3, 7)]
    monkeypatch.setattr(colikes, "ratings", lambda _: iter(rows))
    assert list(colikes._profiles(None, {1: 2, 2: 4, 3: 6})) == [[2]]


def test_small_cells_are_suppressed(tmp_path, monkeypatch):
    database = tmp_path / "catalog.db"
    with closing(sqlite3.connect(database)) as db, db:
        db.execute("CREATE TABLE works(id INTEGER PRIMARY KEY,body TEXT)")
        for i in range(1, 4):
            db.execute(
                "INSERT INTO works VALUES (?,?)", (2 * i, json.dumps({"mal_id": i}))
            )
    rows = [
        (str(i), work, 10)
        for i in range(20)
        for work in (1, 2, 3)
        if work == 1 or (work == 2 and i < 10) or (work == 3 and i >= 1)
    ]
    monkeypatch.setattr(colikes, "ratings", lambda _: iter(rows))
    path = tmp_path / "cache.npz"
    colikes.build(database, tmp_path, path)
    idx = colikes.load(path, database)
    assert idx.support(4, 6) == idx.support(2, 2) == idx.score(4, 6) == 0
    assert idx.support(2, 4) == 10
    with np.load(path) as archive:
        data = dict(archive)
    assert set(data) == {"cells", "likes", "database", "recipe", "ids"}
    assert data["cells"][1, 2] == 0
    data["cells"][1, 2] = data["cells"][2, 1] = 9
    np.savez(path, **data)
    with pytest.raises(ValueError, match="support"):
        colikes.load(path, database)
    with closing(sqlite3.connect(database)) as db, db:
        db.execute("DELETE FROM works")
    with pytest.raises(ValueError, match="Stale"):
        colikes.load(path, database)
