from types import SimpleNamespace

import pytest

from evals.retrieval.audience_training import generate


def fixture():
    works = {i: {"title": f"Series {i}", "format": "TV"} for i in range(1, 23)}
    engine = SimpleNamespace(
        works=works,
        family={i: i for i in works},
        upcoming={20},
        aliases={w["title"].lower(): {i} for i, w in works.items()},
    )
    engine.family[21] = 1
    engine.family[22] = 2

    def score(i, j):
        return 0.0 if {i, j} == {1, 2} else (i + j) / 80

    index = SimpleNamespace(_positions=works, score=score)
    return engine, index


def test_unique_sets_and_evidence():
    engine, index = fixture()
    rows = list(generate(engine, {19}, index, 30))
    assert rows == list(generate(engine, {19}, index, 30))
    assert len(rows) == len({r["query"] for r in rows}) == 30
    assert (
        len({frozenset(engine.family[i] for i in r["references"]) for r in rows}) == 30
    )
    assert {len(r["references"]) for r in rows} == {2, 3}
    for row in rows:
        refs, ids = row["references"], row["ids"]
        assert len(ids) == 8
        assert len({engine.family[i] for i in refs + ids}) == 8 + len(refs)
        assert not {19, 20}.intersection(refs + ids)
        assert all(index.score(i, j) > 0 for i in refs for j in refs + ids if i != j)
        assert row["pairs"]
        for a, b in row["pairs"]:
            assert a in ids and b in ids
            assert all(index.score(i, a) > index.score(i, b) for i in refs)


def test_insufficient_evidence():
    engine, index = fixture()
    with pytest.raises(ValueError):
        list(generate(engine, set(engine.family.values()), index, 2))


def test_candidate_cap_applies_before_selection():
    from collections import Counter

    engine, index = fixture()
    rows = list(generate(engine, {19}, index, 10, exposure_cap=7))
    assert max(Counter(i for r in rows for i in r["ids"]).values()) <= 7
