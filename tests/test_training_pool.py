from collections import Counter

from evals.retrieval.training_pool import balanced, identity


def test_every_preference_is_equally_represented_in_every_position():
    s = {"query": "like A", "ids": list(range(8)), "pairs": [(0, 1), (0, 2), (6, 4)]}
    cards = {i: [str(i), []] for i in range(8)}
    rows = balanced(s, cards)
    assert len(rows) == 8
    for k in range(8):
        assert sorted(r["cards"][k][0] for r in rows) == list("01234567")
    for pos in (0, 1):
        assert Counter(p[pos] for r in rows for p in r["pairs"]) == dict.fromkeys(
            range(8), 3
        )
    for r in rows:
        assert [
            (int(r["cards"][a][0]), int(r["cards"][b][0])) for a, b in r["pairs"]
        ] == s["pairs"]


def test_intent_key_ignores_wording_and_reference_order():
    families = {1: 1, 2: 1, 3: 3}
    assert identity({"references": [1, 3]}, families) == identity(
        {"references": [3, 2]}, families
    )
    assert identity({"include": ["Comedy", "Drama"]}, families) == identity(
        {"include": ["drama", "comedy"]}, families
    )


def test_batched_grades_reject_drift_and_allow_safe_replay(tmp_path):
    import json

    import pytest

    from evals.retrieval.lm_student import write
    from evals.retrieval.teacher_batches import process

    rows = [{"qid": str(i)} for i in range(33)]
    write(tmp_path / "left.jsonl", rows)
    process(tmp_path, "left", False)
    for i, batch in enumerate((rows[:32], rows[32:])):
        (tmp_path / "left" / f"{i:03}.json").write_text(
            json.dumps({r["qid"]: "ABCDEFGH" for r in batch})
        )
    process(tmp_path, "left", True)
    process(tmp_path, "left", True)
    assert len(json.loads((tmp_path / "left.json").read_text())) == 33
    (tmp_path / "left" / "001.jsonl").write_text('{"qid":"0"}')
    with pytest.raises(ValueError, match="Modified"):
        process(tmp_path, "left", True)


def test_constraints_are_explicit_and_respect_held_groups():
    from types import SimpleNamespace

    from evals.retrieval.training_pool import constraints

    works = {
        i: {"format": "TV", "genres": ["Drama", "Music" if i % 2 else "Sports"]}
        for i in range(70)
    }
    engine = SimpleNamespace(works=works, family={i: i for i in works}, upcoming={2, 3})
    rows = list(constraints(engine, {0, 1}))
    assert len(rows) == 2
    for r in rows:
        assert len(r["pairs"]) == 16
        assert not set(r["ids"]) & {0, 1, 2, 3}
        for a, b in r["pairs"]:
            assert set(r["include"]) <= set(works[a]["genres"])
            assert r["exclude"][0] not in works[a]["genres"]
            assert r["exclude"][0] in works[b]["genres"]


def test_full_audit_rejects_remapped_preferences():
    import json
    from types import SimpleNamespace

    import pytest

    from evals.retrieval.pool_audit import verify

    engine = SimpleNamespace(
        works={i: {"title": str(i), "genres": []} for i in range(8)},
        family={i: i for i in range(8)},
    )
    r = {
        "query": "anime with Drama",
        "source": "constraints",
        "include": ["Drama"],
        "references": [],
        "ids": list(range(8)),
        "pairs": [(2, 3)],
    }
    rows = balanced(r, {i: [str(i), []] for i in range(8)})
    assert verify(engine, [r], [], map(json.dumps, rows))["queries"] == 1
    rows[2]["pairs"][0].reverse()
    with pytest.raises(ValueError, match="remapping"):
        verify(engine, [r], [], map(json.dumps, rows))
