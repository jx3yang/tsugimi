import json

import pytest

from evals.retrieval.experiment import (
    Case,
    blind_pool,
    collect,
    compare,
    leaderboard,
    load_cases,
)
from tsugimi.contracts import Document


class Fixed:
    def __init__(self, *ids):
        self.ids = list(ids)
        self.calls = []

    def retrieve(self, query, kind, k):
        self.calls.append((query, kind, k))
        return self.ids


DOCS = [
    Document(i, f"Title {i}", "anime" if i <= 20 else "manga", "Plot")
    for i in range(1, 22)
]
CASE = Case("a", "request", "anime", {1: 2, 2: 1, 3: 0}, "development")


def test_leaderboard():
    method = Fixed(2, 1, 3)
    report = compare(
        [CASE],
        {"worse": method, "best": Fixed(1, 2), "empty": Fixed()},
        DOCS,
        release="v1",
    )
    assert method.calls == [("request", "anime", 100)]
    assert [r["method"] for r in report["leaderboard"]] == ["best", "worse", "empty"]
    assert report["leaderboard"][1]["metrics"]["ndcg@10"] == pytest.approx(0.79670758)
    assert report["leaderboard"][2]["metrics"]["recall@100"] == 0
    assert "request" not in json.dumps(report)


def test_blind_pool_and_frozen_run():
    run = collect(
        [CASE], {"m": Fixed(*range(1, 21)), "other": Fixed(20, 1)}, DOCS, release="r"
    )
    pool = blind_pool(run, [CASE], DOCS, seed=9)
    assert pool == blind_pool(run, [CASE], DOCS, seed=9)
    assert pool != blind_pool(run, [CASE], DOCS, seed=11)
    ids = {r["work_id"] for r in pool}
    assert ids.issuperset({20, *range(1, 11)}) and len(ids) == len(pool) == 16
    assert all(
        set(r) == {"qid", "query", "kind", "work_id", "title", "text", "work_kind"}
        for r in pool
    )
    with pytest.raises(ValueError, match="unjudged"):
        leaderboard(run, [CASE], DOCS)
    judged = Case("a", "request", "anime", {i: int(i == 1) for i in ids}, "development")
    assert leaderboard(run, [judged], DOCS)["leaderboard"][0]["metrics"]["hit@1"] == 1
    with pytest.raises(ValueError):
        leaderboard(run, [CASE], DOCS[1:])
    with pytest.raises(ValueError):
        leaderboard(
            run, [Case("a", "different", "anime", judged.grades, "development")], DOCS
        )


def test_load_cases(tmp_path):
    queries = tmp_path / "queries.jsonl"
    grades = tmp_path / "qrels.tsv"
    queries.write_text(
        '{"qid":"a","query":"request","kind":"anime","split":"development"}\n'
    )
    grades.write_text("a\t1\t2\na\t2\t1\na\t3\t0\n")
    assert load_cases(queries, grades) == [CASE]
    assert load_cases(queries)[0].grades == {}
    for data in ["a\t1\t2\na\t1\t2", "unknown\t1\t0", "a\t1\t3"]:
        grades.write_text(data)
        with pytest.raises(ValueError):
            load_cases(queries, grades)
    queries.write_text(queries.read_text().replace("development", "test"))
    with pytest.raises(ValueError):
        load_cases(queries)


@pytest.mark.parametrize("ids", [[1, 1], [21], [True], [99], [1.0], list(range(101))])
def test_bad_results(ids):
    with pytest.raises(ValueError):
        compare([CASE], {"m": Fixed(*ids)}, DOCS, release="r")


@pytest.mark.parametrize(
    "cases",
    [
        [],
        [CASE, CASE],
        [CASE, Case("b", "test", "anime", {1: 2})],
        [Case("s", "test", "anime", {1: 2}, "sealed")],
        [Case("q", "test", "anime", {21: 2})],
        [Case("q", "test", "all", {True: 2})],
        [Case("q", "test", "all", {1: True})],
    ],
)
def test_bad_cases_never_reach_retriever(cases):
    method = Fixed()
    with pytest.raises(ValueError):
        compare(cases, {"m": method}, DOCS, release="r")
    assert not method.calls


def test_replay_and_coverage():
    from dataclasses import asdict

    from evals.retrieval.experiment import Run

    cases = [CASE, Case("b", "mystery", "anime", {2: 1}, "development", "plot")]
    run = collect(cases, {"m": Fixed(2)}, DOCS, release="v1")
    restored = Run(**json.loads(json.dumps(asdict(run))))
    report = leaderboard(restored, cases, DOCS)
    row = report["leaderboard"][0]
    assert row["metrics"]["recall@100"] == 0.75
    assert row["slices"]["anime/plot"]["metrics"]["ndcg@10"] == 1
    assert row["slices"]["anime/lookup"]["metrics"]["ndcg@10"] < 1
    restored.rankings["m"]["a"].append(1)
    with pytest.raises(ValueError, match="rankings changed"):
        leaderboard(restored, cases, DOCS)


def test_load_rejects_hidden_fields_and_split_overrides(tmp_path):
    path = tmp_path / "queries.jsonl"
    for extra in ['"split":"sealed"', '"answer":"secret"']:
        path.write_text(
            '{"qid":"a","query":"q","kind":"all","split":"development",' + extra + "}"
        )
        with pytest.raises(ValueError):
            load_cases(path)
