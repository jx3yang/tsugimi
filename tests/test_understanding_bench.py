from types import SimpleNamespace

import pytest

from training import understanding_bench as bench


def test_ablation_locks_the_original_and_changes_one_thing_at_a_time(monkeypatch):
    calls = []

    def retrieve(engine, plan, *, require_synopsis):
        calls.append((plan, require_synopsis))
        return {"ids": [len(calls)]}

    monkeypatch.setattr(bench, "retrieve", retrieve)
    query = "I need to unwind, no horror, a movie under two hours"
    results, route = bench.rankings(SimpleNamespace(aliases={}), query)
    assert route == "discovery"
    assert results == {"off": [1], "structured": [2], "on": [3], "evidence": [4]}
    assert [flag for _, flag in calls] == [False, False, False, True]
    off, structured, on, evidence = (p for p, _ in calls)
    assert all(p.original == query for p, _ in calls)
    assert (
        not off.metadata
        and not off.intent.exclude
        and not off.medium
        and not off.rewrite
    )
    assert structured.medium == "MOVIE" and structured.seconds_lt == 7200
    assert structured.intent.exclude == ("horror",)
    assert on.rewrite and not structured.rewrite
    assert bench.replace(on, rewrite=None) == structured
    assert evidence == on


def test_no_hint_no_difference_and_failed_route_is_retained(monkeypatch):
    def retrieve(engine, plan, *, require_synopsis):
        return {"ids": [1]}

    monkeypatch.setattr(bench, "retrieve", retrieve)
    engine = SimpleNamespace(aliases={})
    ids, route = bench.rankings(engine, "a story about a little shop")
    assert route == "discovery" and all(v == [1] for v in ids.values())
    ids, route = bench.rankings(engine, "anime like Unknown")
    assert route == "clarify" and ids["off"] == [1] and not ids["on"]


def test_no_credit_for_short_lists_unknown_durations_or_mismatched_records():
    engine = SimpleNamespace(
        works={
            i: {
                "description": "story",
                "format": "MOVIE",
                "metadata": {"duration": {"unit": "SECONDS", "value": v}},
            }
            for i, v in enumerate([100, 200, 299, 300, 301, 0, 99])
        },
        family={i: i for i in range(7)},
    )
    row = {
        "qid": "a",
        "intent": "format",
        "query": "movie under 5 minutes",
        "constraints": {"format": "movie", "duration_lt_seconds": 300},
    }
    results = {
        "qid": "a",
        "query": row["query"],
        "route": "discovery",
        "ids": {k: [] for k in bench.ARMS},
    }
    results["ids"]["off"] = [3, 1, 5, 0, 4, 2]
    results["ids"]["on"] = [0, 1, 2, 6]
    report = bench.summarize(engine, [row], [results])["scores"]["format"]
    assert report["off"]["violations"] == 2 and report["off"]["unknown"] == 1
    assert report["on"]["valid"] == 4 and report["on"]["missing_slots"] == 1
    assert not report["on"]["full_valid"] and report["structured"]["missing_slots"] == 5
    for broken in (
        [],
        [dict(results, qid="b")],
        [dict(results, ids={"on": []})],
        [dict(results, query="other")],
    ):
        with pytest.raises(ValueError):
            bench.summarize(engine, [row], broken)
    for ids in ([0, 0], [7], list(range(101))):
        with pytest.raises(ValueError):
            bench.metrics(engine, row, ids)
    engine.family[1] = 0
    with pytest.raises(ValueError):
        bench.metrics(engine, row, [0, 1])


def test_pair_diagnostics_flag_unsupported_overlap():
    engine = SimpleNamespace(
        works={1: {"description": ""}, 2: {"description": "plot"}}, family={1: 1, 2: 2}
    )
    cases = [
        {
            "qid": v,
            "scenario": "one",
            "intent": "implicit",
            "variant": v,
            "query": v,
            "constraints": {},
        }
        for v in ("direct", "indirect")
    ]
    records = [{**r, "ids": {key: [1, 2] for key in bench.ARMS}} for r in cases]
    result = bench.summarize(engine, cases, records)
    assert result["implicit_id_overlap"]["on"] == {
        "pairs": 1,
        "shared5": 2,
        "shared100": 2,
        "shared5_missing_plot": 1,
    }
    with pytest.raises(ValueError, match="Unpaired"):
        bench.summarize(engine, cases[:1], records[:1])
