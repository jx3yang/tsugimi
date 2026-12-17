import hashlib
import re
from collections import Counter, defaultdict

from evals.retrieval.discovery_suite import main, rows

INTENTS = {
    "premise",
    "mood",
    "theme",
    "character",
    "relationship",
    "pacing",
    "exclusion",
    "format",
}


def test_disjoint_scenarios_and_distinct_requests():
    cases = list(rows())
    assert len(cases) == 1728
    assert len({r["qid"] for r in cases}) == len(cases)
    assert len({re.sub(r"\W", "", r["query"].lower()) for r in cases}) == len(cases)
    assert len({(r["topic"], r["focus"]) for r in cases}) == len(cases)
    groups = defaultdict(list)
    for case in cases:
        groups[case["scenario"]].append(case)
    assert len(groups) == len({r["topic"] for r in cases}) == 216
    for group in groups.values():
        assert len({(r["split"], r["category"], r["topic"]) for r in group}) == 1
        assert {r["intent"] for r in group} == INTENTS
    counts = Counter((r["category"], r["split"]) for r in cases)
    categories = {r["category"] for r in cases}
    assert len(categories) == 12
    for category in categories:
        assert counts[category, "eval"] == 96
        assert counts[category, "train"] == 48


def test_query_evidence_and_negative_constraints():
    cases = list(rows())
    assert any("chill and comfy slice of life" in r["query"] for r in cases)
    for case in cases:
        query = case["query"]
        assert case["topic"] in query
        assert case["focus"] in query
        constraints = case["constraints"]
        if case["intent"] == "exclusion":
            assert f"no {constraints['exclude']}" in query
            assert constraints["exclude"] != case["category"]
        elif case["intent"] == "format":
            assert constraints["format"] == ("movie" if "movie" in query else "tv")
            duration = constraints.get("duration_lt_seconds")
            if "two hours" in query:
                assert duration == 7200
            elif "20 minutes" in query:
                assert duration == 1200
            else:
                assert duration is None
        else:
            assert not constraints


def test_frozen_exports(monkeypatch, capsys):
    for split, digest in [
        ("train", "cd67e8305733b37fa292fd20d3278629a69fb37f2c1dc368fa0edb8120a6d703"),
        ("eval", "6e8b47fbae2d583e51b1d4897a2deba8a2fc983b8f278541a32298d086a53172"),
    ]:
        monkeypatch.setattr("sys.argv", ["discovery_suite", "--split", split])
        main()
        assert hashlib.sha256(capsys.readouterr().out.encode()).hexdigest() == digest


def test_implicit_intents_are_grouped_and_have_no_target_genre():
    from evals.retrieval.discovery_suite import implicit_rows
    from training.anime_titles import CATEGORIES

    cases = list(implicit_rows())
    assert Counter(r["split"] for r in cases) == {"train": 24, "eval": 48}
    assert len({r["qid"] for r in cases}) == len(cases)
    groups = defaultdict(list)
    words = {re.sub(r"\W", "", r["query"].lower()) for r in rows()}
    for case in cases:
        groups[case["scenario"]].append(case)
        assert not {"category", "topic", "focus"} & case.keys()
        query = case["query"].lower()
        assert not any(re.search(r"\b" + c + r"\b", query) for c in CATEGORIES)
        key = re.sub(r"\W", "", query)
        assert key and key not in words
        words.add(key)
    for group in groups.values():
        assert len({c["split"] for c in group}) == 1
        assert sorted(c["variant"] for c in group) == ["direct", "indirect"]
    assert {r["query"] for r in groups["comfort"]} == {
        "animes that are chill and comfy",
        "rough day, need something to unwind with",
    }


def test_inferred_genres_are_never_required_for_implicit_requests():
    from evals.retrieval.discovery_suite import implicit_rows
    from training.discovery import profile
    from tsugimi.intent import parse

    for case in implicit_rows():
        query = case["query"]
        _, include, exclude = profile(query)
        assert not (include or exclude or parse(query, {}).any_of), query
    assert "slice of life" in profile("I want chill and comfy slice of life anime")[1]
    assert "slice of life" in profile("something relaxing, no slice of life")[2]
