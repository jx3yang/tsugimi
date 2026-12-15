import json
import sqlite3

import pytest

from evals.retrieval.annotate import Review
from evals.retrieval.research_review import prepare, report


@pytest.fixture
def files(tmp_path):
    db = tmp_path / "catalog.sqlite"
    with sqlite3.connect(db) as catalog:
        catalog.execute("create table works(id integer primary key, body text)")
        for i in range(1, 18):
            work = {
                "id": i,
                "title": f"Fiction {i}",
                "kind": "anime",
                "year": 2020,
                "description": "A synthetic story",
                "genres": ["Adventure"],
                "source": "Synthetic source",
                "mal_source": "https://example.org/archive",
            }
            catalog.execute("insert into works values(?,?)", (i, json.dumps(work)))
    path = tmp_path / "rankings.jsonl"
    path.write_text(
        json.dumps(
            {
                "qid": "q",
                "query": "anime like Moon",
                "task": "similar",
                "rankings": {"control": [2, 1], "trial": [1, 2]},
            }
        )
    )
    return db, path, tmp_path / "run", tmp_path / "grades.tsv"


def test_blind_pool_to_leaderboard(files):
    db, path, run, grades = files
    prepare(db, path, run, seed=42)
    pool = run / "pool.jsonl"
    review = Review(pool, grades)
    assert len(review.cards) == 2
    assert "control" not in pool.read_text() and "rank" not in pool.read_text()
    assert "https://example.org/archive" in review.cards[0].credit
    assert "Adventure" in review.cards[0].text
    review.write({("q", 1): 2})
    with pytest.raises(ValueError, match="incomplete"):
        report(run, grades)
    review.write({("q", 1): 2, ("q", 2): 0})
    db.unlink()
    a, b = report(run, grades)["leaderboard"]
    assert a["method"] == "trial" and a["metrics"]["ndcg@10"] == 1
    assert 0 < b["metrics"]["ndcg@10"] < 1
    pool.write_text(pool.read_text().replace("Moon", "Sea"))
    with pytest.raises(ValueError, match="pool"):
        report(run, grades)


def test_deep_sample_and_invalid_grade(files):
    db, path, run, grades = files
    row = json.loads(path.read_text())
    row["rankings"]["trial"] = list(range(1, 18))
    path.write_text(json.dumps(row))
    prepare(db, path, run)
    cards = Review(run / "pool.jsonl", grades)
    assert len(cards.keys) == 15
    assert {("q", i) for i in range(1, 11)} <= cards.keys
    cards.write({k: 0 for k in cards.keys})
    with pytest.raises(ValueError, match="no-match"):
        report(run, grades)
    grades.write_text("q\t1\t3\n")
    with pytest.raises(ValueError):
        report(run, grades)


@pytest.mark.parametrize("bad", [[1, 1], [False], [999], [], [1] * 101])
def test_reject_invalid_saved_runs(files, bad):
    db, path, run, _ = files
    row = json.loads(path.read_text())
    row["rankings"] = {"trial": bad}
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError):
        prepare(db, path, run)
    assert not run.exists()


def test_reject_ranking_drift_and_foreign_annotation(files):
    db, path, run, grades = files
    prepare(db, path, run)
    review = Review(run / "pool.jsonl", grades)
    review.write({("q", 1): 2, ("q", 2): 0})
    review.stamp.write_text("another pool")
    with pytest.raises(ValueError, match="fingerprint"):
        report(run, grades)
    review.stamp.write_text(review.digest)
    private = run / "private.json"
    manifest = json.loads(private.read_text())
    manifest["run"]["rankings"]["trial"]["q"].reverse()
    private.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="rankings changed"):
        report(run, grades)


def test_reject_incomplete_method_and_sealed_case(files):
    db, path, run, _ = files
    row = json.loads(path.read_text())
    path.write_text(
        json.dumps(row)
        + "\n"
        + json.dumps({**row, "qid": "z", "rankings": {"trial": [1]}})
    )
    with pytest.raises(ValueError, match="inconsistent"):
        prepare(db, path, run)
    path.write_text(json.dumps({**row, "split": "sealed"}))
    with pytest.raises(ValueError, match="split"):
        prepare(db, path, run)


def test_extra_review_candidates_are_blind_and_never_scored_as_a_method(files):
    db, path, run, grades = files
    assert prepare(db, path, run, extras={"q": {1, 3}}) == 3
    review = Review(run / "pool.jsonl", grades)
    assert review.keys == {("q", 1), ("q", 2), ("q", 3)}
    review.write({("q", 1): 1, ("q", 2): 0, ("q", 3): 2})
    scores = report(run, grades)["leaderboard"]
    assert len(scores) == 2 and scores[0]["metrics"]["ndcg@10"] < 1
    with pytest.raises(ValueError):
        prepare(db, path, run.parent / "bad", extras={"foreign": {1}})
