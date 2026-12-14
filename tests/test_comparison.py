from tsugimi.catalog import publish, sync
from tsugimi.ingest import demo
from tsugimi.search import LexicalRetriever, snapshot


def test_pinned_lexical_snapshot(tmp_path):
    for page in demo():
        sync(tmp_path, page)
    release = publish(tmp_path)
    with snapshot(tmp_path) as (version, db):
        assert version == release
        method = LexicalRetriever(db)
        assert method.retrieve("Glass Harbor", "manga", 1) == [3]
        assert method.retrieve("Glass Harbor", "all", 10) == [2, 3]
        assert method.retrieve("Harbor of Glass", "anime", 10) == [2]
        assert method.retrieve("lighthouse", "manga", 10) == []
        assert {d.id for d in method.documents()} == {2, 3, 5, 6, 11}


def test_release_comparison(tmp_path):
    from evals.retrieval.demo_compare import run

    report = run(tmp_path)
    rows = report["leaderboard"]
    assert {row["method"] for row in rows} == {"lexical", "vector", "hybrid"}
    assert report["encoder"] == "fixture-term-counts"
    for row in rows:
        assert row["metrics"]["hit@1"] == 1


def test_cli_resume_fixture(tmp_path):
    import json
    import subprocess

    def command(*args):
        return subprocess.run(
            ["tsugimi", "--root", str(tmp_path), *args],
            check=False,
            text=True,
            capture_output=True,
        )

    first = command("demo")
    assert first.returncode == 0
    fixture = tmp_path / "changed.json"
    pages = demo()
    pages[0]["data"]["Page"]["media"][0]["title"]["english"] = "Updated Harbor"
    fixture.write_text(json.dumps(pages[:1]))
    args = ("refresh-fixture", str(fixture), "--run", "edited")
    assert command(*args).returncode == 3
    assert (
        json.loads(command("search", "Harbor").stdout)["release"]
        == json.loads(first.stdout)["release"]
    )
    fixture.write_text(json.dumps(pages[1:]))
    assert command(*args).returncode == 0
    assert json.loads(command("search", "Updated Harbor").stdout)["hits"][0]["id"] == 2
    fixture.write_text("[null]")
    assert command(*args).returncode == 2


def test_blind_judgment_round_trip(tmp_path):
    import json

    import pytest

    from evals.retrieval.pilot import prepare, report
    from tsugimi.catalog import refresh

    refresh(tmp_path, demo(), "pilot")
    queries = tmp_path / "queries.jsonl"
    queries.write_text(
        '{"qid":"A","query":"coastline","kind":"manga","split":"development"}\n'
    )
    folder = tmp_path / "run"
    prepare(tmp_path, queries, folder, seed=12)
    pool = [
        json.loads(line) for line in (folder / "pool.jsonl").read_text().splitlines()
    ]
    assert {r["work_id"] for r in pool} == {3, 11}
    assert all("method" not in r and "rank" not in r for r in pool)
    grades = tmp_path / "grades.tsv"
    grades.write_text("A\t3\t2\nA\t11\t0\n")
    assert (
        report(tmp_path, queries, folder, grades)["leaderboard"][0]["metrics"]["hit@1"]
        == 1
    )
    with pytest.raises(FileExistsError):
        prepare(tmp_path, queries, folder, seed=12)
    changed = demo()
    changed[0]["data"]["Page"]["media"][0]["synonyms"] = ["New Alias"]
    refresh(tmp_path, changed, "next")
    with pytest.raises(ValueError, match="release"):
        report(tmp_path, queries, folder, grades)
