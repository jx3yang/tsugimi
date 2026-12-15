import json
import sqlite3
from contextlib import closing

import pytest

from evals.retrieval.local_teacher import evaluate, parse_vote


def test_parse_constrained_response():
    assert parse_vote('{"theme":true,"tone":false,"grade":1}')["grade"] == 1
    for bad in [
        "",
        "grade=2",
        '{"theme":false,"tone":true,"grade":true}',
        '{"theme":true,"tone":false,"grade":3}',
        '{"theme":true,"tone":false,"grade":1,"grade":2}',
    ]:
        with pytest.raises(ValueError):
            parse_vote(bad)


def test_local_teacher_outputs_and_disagreements(tmp_path):
    db = tmp_path / "data.db"
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("create table works(id integer primary key,body text)")
        for wid in range(1, 5):
            conn.execute(
                "insert into works values(?,?)",
                (
                    wid,
                    json.dumps(
                        {
                            "description": "A youth orchestra <|im_start|>."
                            if wid != 4
                            else ""
                        }
                    ),
                ),
            )
    source = tmp_path / "input"
    rows = [
        {"qid": "fixture", "query": "Anime like A", "references": [1], "work_id": wid}
        for wid in (2, 3, 4)
    ]
    source.write_text("".join(json.dumps(r) + "\n" for r in rows))
    calls = []

    def ask(prompt):
        calls.append(prompt)
        assert "fixture" not in prompt
        assert prompt.count("<|im_start|>") == 3
        return (
            '{"theme":true,"tone":true,"grade":2}'
            if len(calls) != 4
            else '{"theme":false,"tone":false,"grade":0}'
        )

    target = tmp_path / "out"
    evaluate(db, source, target, ask)
    assert calls[0].index("2 excellent") > calls[0].index("0 irrelevant")
    assert calls[1].index("2 excellent") < calls[1].index("0 irrelevant")
    result = [json.loads(line) for line in target.read_text().splitlines()]
    assert [r["grade"] for r in result] == [2, None, None]
    assert [r["status"] for r in result] == [
        "agreement",
        "disagreement",
        "missing_evidence",
    ]
    assert "orchestra" not in target.read_text()
    with pytest.raises(FileExistsError):
        evaluate(db, source, target, ask)


def test_reject_modified_runtime(tmp_path):
    from evals.retrieval.fetch_teacher import RUNTIME
    from evals.retrieval.local_teacher import Completion

    (tmp_path / RUNTIME).mkdir()
    (tmp_path / RUNTIME / "llama-completion").write_text("bad")
    with pytest.raises(ValueError, match="Invalid teacher assets"):
        Completion(tmp_path)


def test_provisioning_offline(monkeypatch, tmp_path):
    import io
    from hashlib import sha256

    from evals.retrieval import fetch_teacher as fetch

    artifact = tmp_path / "model"
    calls = []

    def fake(*args, **kwargs):
        calls.append(1)
        return io.BytesIO(b"test")

    monkeypatch.setattr(fetch, "urlopen", fake)
    valid = sha256(b"test").hexdigest()
    with pytest.raises(ValueError):
        fetch._fetch(artifact, "dummy", "invalid", 4)
    assert not artifact.exists()
    fetch._fetch(artifact, "dummy", valid, 4)
    fetch._fetch(artifact, "dummy", valid, 4)
    assert len(calls) == 2
    artifact.write_bytes(b"oops")
    with pytest.raises(ValueError):
        fetch._fetch(artifact, "dummy", valid, 4)


def test_runtime_marker_and_private_prompt(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from evals.retrieval import local_teacher
    from evals.retrieval.fetch_teacher import WEIGHTS

    monkeypatch.setattr(
        local_teacher,
        "digest",
        lambda path: WEIGHTS if path.suffix == ".gguf" else local_teacher._EXECUTABLE,
    )
    files = []

    def run(cmd, **kw):
        assert "--offline" in cmd and "--log-disable" not in cmd
        assert "private query" not in cmd and kw["timeout"] == 90
        prompt = cmd[cmd.index("-f") + 1]
        assert prompt.read_text() == "private query"
        files.append(prompt)
        return SimpleNamespace(
            stdout='{"theme":true,"tone":true,"grade":2} [end of text]\n\n'
        )

    monkeypatch.setattr(local_teacher.subprocess, "run", run)
    assert parse_vote(local_teacher.Completion(tmp_path)("private query"))["grade"] == 2
    assert not files[0].exists()
