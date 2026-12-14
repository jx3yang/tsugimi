import json
import sqlite3

import pytest

from evals.retrieval.compare_review import compare
from evals.retrieval.research_review import prepare


@pytest.fixture
def sample(tmp_path):
    db = tmp_path / "catalog.sqlite"
    with sqlite3.connect(db) as conn:
        conn.execute("create table works(id integer primary key, body text)")
        for i in [1, 2]:
            conn.execute(
                "insert into works values(?,?)",
                (i, json.dumps({"id": i, "title": f"Fiction {i}", "kind": "anime"})),
            )
    saved = tmp_path / "ranks.jsonl"
    rows = [
        {
            "qid": qid,
            "query": qid,
            "task": "similar",
            "rankings": {"control": a, "trial": b},
        }
        for qid, a, b in (("a", [1], [2]), ("b", [1], [1]), ("c", [2], [1]))
    ]
    saved.write_text("".join(json.dumps(r) + "\n" for r in rows))
    folder = tmp_path / "run"
    prepare(db, saved, folder)
    grades = tmp_path / "judge.tsv"
    grades.write_text("a\t1\t0\na\t2\t2\nb\t1\t2\nc\t1\t0\nc\t2\t2\n")
    return folder, grades


def test_paired_differences_and_reproducibility(sample):
    args = (*sample, "control", "trial")
    result = compare(*args)
    assert result == compare(*args)
    assert result["delta"] == 0
    assert result["per_query"] == {"a": 1, "b": 0, "c": -1}
    assert result["ci95"] == [-1, 1]
    assert result["wins"] == result["ties"] == result["losses"] == 1
    assert result["resamples"] == 10000
    assert result["baseline_mean"] == pytest.approx(2 / 3)


def test_asymmetric_delta_and_direction(sample):
    _, grades = sample
    grades.write_text("a\t1\t0\na\t2\t2\nb\t1\t2\nc\t1\t2\nc\t2\t0\n")
    result = compare(*sample, "control", "trial")
    assert result["delta"] == pytest.approx(2 / 3)
    assert compare(*sample, "trial", "control")["delta"] == pytest.approx(-2 / 3)


def test_bad_methods_and_incomplete_review(sample):
    with pytest.raises(ValueError):
        compare(*sample, "control", "control")
    with pytest.raises(ValueError):
        compare(*sample, "control", "unknown")
    _, grades = sample
    grades.write_text("a\t1\t0\n")
    with pytest.raises(ValueError, match="incomplete"):
        compare(*sample, "control", "trial")


def test_single_query_only_reports_point_estimate(sample):
    folder, grades = sample
    saved = folder.parent / "ranks.jsonl"
    saved.write_text(saved.read_text().splitlines()[0])
    run = folder.parent / "single"
    prepare(folder.parent / "catalog.sqlite", saved, run)
    grades.write_text("a\t1\t0\na\t2\t2\n")
    result = compare(run, grades, "control", "trial")
    assert result["delta"] == 1
    assert result["ci95"] is None and result["resamples"] == 0
