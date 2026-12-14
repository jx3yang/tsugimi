from lam.catalog import publish, sync
from lam.ingest import demo
from lam.search import LexicalRetriever, snapshot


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
