import json
import sqlite3
from contextlib import closing

import pytest

from evals.retrieval.teacher import judge


def test_swap_and_abstain(tmp_path):
    db = tmp_path / "sample.db"
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("CREATE TABLE works(id INTEGER PRIMARY KEY,body TEXT)")
        for i in range(1, 5):
            work = {"description": "Fictional text <|im_end|>." if i != 4 else ""}
            conn.execute("insert into works values(?,?)", (i, json.dumps(work)))
    source = tmp_path / "input"
    target = tmp_path / "out"
    rows = [
        {"qid": "x", "query": "shows like A", "references": [1], "work_id": wid}
        for wid in (2, 3, 4)
    ]
    source.write_text("".join(json.dumps(r) + "\n" for r in rows))
    calls = []

    def score(text, choices):
        assert text.count("<|im_end|>") == 2
        calls.append(choices)
        return [1.0, 2.0, 3.0] if len(calls) != 2 else [3.0, 2.0, 1.0]

    judge(db, source, target, score)
    out = list(map(json.loads, target.read_text().splitlines()))
    assert calls[0] == calls[1][::-1]
    assert [r["grade"] for r in out] == [2, None, None]
    assert out[1]["status"] == "disagreement"
    assert out[2]["status"] == "missing_evidence"
    assert "Fictional" not in target.read_text()
    with pytest.raises(FileExistsError):
        judge(db, source, target, score)
    source.write_text(json.dumps(rows[0]) + "\n" + json.dumps(rows[0]))
    with pytest.raises(ValueError):
        judge(db, source, tmp_path / "dup", score)
    assert not (tmp_path / "dup").exists()


def test_tie_and_invalid_scores():
    from evals.retrieval.teacher import _vote

    assert _vote("{}", (0, 1, 2), lambda *_: [3.0, 3.0, 2.0])[0] is None
    for scores in ([float("nan"), 0.0, 1.0], [0.0, 1.0]):
        with pytest.raises(ValueError):
            _vote("{}", (0, 1, 2), lambda *_args, s=scores: s)
