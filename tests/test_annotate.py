import json
import re

import pytest
from fastapi.testclient import TestClient

from evals.retrieval.annotate import create_app
from evals.retrieval.pilot import prepare, report
from tsugimi.catalog import refresh
from tsugimi.ingest import demo


def client(pool, grades):
    return TestClient(create_app(pool, grades), base_url="http://127.0.0.1:8010")


def submit(c, form, grade):
    inputs = dict(
        re.findall(r'<input type="hidden" name="(\w+)" value="([^"]+)"', form.text)
    )
    return c.post("/", data={**inputs, "grade": grade})


@pytest.fixture
def files(tmp_path):
    refresh(tmp_path, demo(), "demo")
    requests = tmp_path / "prompts.jsonl"
    requests.write_text(
        '{"qid":"A","kind":"manga","split":"smoke","query":"coastline"}\n'
    )
    folder = tmp_path / "run"
    prepare(tmp_path, requests, folder, seed=12)
    return folder / "pool.jsonl", tmp_path / "review.tsv"


def test_review_roundtrip(files, tmp_path):
    pool, grades = files
    c = client(*files)
    first = c.get("/")
    assert "Glass Harbor" in first.text and "lexical" not in first.text
    assert "remaining" in first.text and first.headers["cache-control"] == "no-store"
    second = submit(c, first, "skip")
    assert "Signal Garden" in second.text and not grades.read_text()
    back = submit(c, second, "1")
    assert "Glass Harbor" in back.text
    assert submit(c, second, "2").status_code == 409
    c = client(*files)
    done = submit(c, c.get("/"), "2")
    assert "Review complete" in done.text
    assert submit(c, c.get("/?item=2"), "0").status_code == 200
    assert grades.read_text() == "A\t3\t2\nA\t11\t0\n"
    assert grades.stat().st_mode & 0o077 == 0
    assert (
        report(tmp_path, tmp_path / "prompts.jsonl", pool.parent, grades)["queries"]
        == 1
    )


def test_safe_html_and_requests(files):
    pool, grades = files
    pool.write_text(pool.read_text().replace("coastline", "<script>alert(1)</script>"))
    c = client(*files)
    card = c.get("/")
    assert "&lt;script&gt;" in card.text
    assert c.get("/private.json").status_code == 404
    assert c.get("/", headers={"Host": "example.com"}).status_code == 400
    assert (
        c.post("/", data={"item": 1, "token": "wrong", "grade": "2"}).status_code == 403
    )
    assert submit(c, card, "3").status_code == 422
    assert c.get("/?item=9").status_code == 404
    assert not grades.exists()


def test_reject_pool_drift_and_file_alias(files):
    pool, grades = files
    with pytest.raises(ValueError):
        create_app(pool, pool)
    other = grades.with_suffix(".txt")
    other.write_text("keep")
    grades.symlink_to(other)
    with pytest.raises(ValueError):
        create_app(pool, grades)
    assert other.read_text() == "keep"
    grades.unlink()
    c = client(*files)
    submit(c, c.get("/"), "1")
    pool.write_text(pool.read_text().replace("coastline", "shore"))
    with pytest.raises(ValueError):
        create_app(pool, grades)


def test_reject_extra_labels_or_duplicates(files):
    pool, grades = files
    row = json.loads(pool.read_text().splitlines()[0])
    pool.write_text(json.dumps(row) + "\n" + json.dumps(row))
    with pytest.raises(ValueError):
        create_app(pool, grades)
    pool.write_text(json.dumps({**row, "rank": 1}))
    with pytest.raises(ValueError):
        create_app(pool, grades)


def test_failed_replace_preserves_tsv(files, monkeypatch):
    c = client(*files)
    card = submit(c, c.get("/"), "2")
    prior = files[1].read_bytes()

    def fail(*_):
        raise OSError("failed")

    monkeypatch.setattr("os.replace", fail)
    assert submit(c, card, "0").status_code == 503
    assert files[1].read_bytes() == prior
