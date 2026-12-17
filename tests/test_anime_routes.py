from evals.retrieval.anime_routes import route
from evals.retrieval.discovery_suite import rows
from training.anime_titles import CATEGORIES
from training.discovery_replay import violation


def test_taxonomy_matches():
    assert {r["category"] for r in rows()} == CATEGORIES


def test_probe_recovers_two_families_and_preserves_unknowns():
    aliases = {"city days": {1, 2}, "winter sea": {3}, "another world": {4, 5}}
    family = {1: 1, 2: 1, 3: 3, 4: 4, 5: 5}
    q = "The friendships of City Days plus the sailing in Winter Sea"
    assert route(q, aliases, family, recover=False) == ("discovery", set())
    assert route(q, aliases, family, recover=True) == ("multi", {1, 3})
    for text in ["anime like City Days or Unseen", "anime like Another World"]:
        assert route(text, aliases, family, recover=True) == ("clarify", set())
    # Known regression of the experimental heuristic. Measure it before rollout.
    q = "Anime about reincarnation in another world"
    assert route(q, aliases, family, recover=False)[0] == "discovery"
    assert route(q, aliases, family, recover=True)[0] == "clarify"


def test_confirmed_violations_are_distinct_from_missing_information():
    work = {"format": "TV", "metadata": {}, "genres": ["Sci-Fi"], "tags": ["Mystery"]}
    assert violation(work, {"exclude": "mystery"})
    assert violation(work, {"exclude": "sci-fi"})
    assert not violation(work, {"exclude": "drama"})
    assert violation(work, {"format": "movie"})
    limit = {"format": "tv", "duration_lt_seconds": 1200}
    assert violation(work, limit) is None
    work["metadata"]["duration"] = {"unit": "SECONDS", "value": 1200}
    assert violation(work, limit)
    work["metadata"]["duration"]["value"] = 1199
    assert not violation(work, limit)


def test_tuned_pilot_keeps_all_failures_and_checks_outputs(monkeypatch):
    from types import SimpleNamespace

    import pytest

    from training import anime_pilot

    def fake(engine, queries, k, compare, method):
        assert k == 100 and not compare and method == "tuned"
        if "comfy" in queries[0]:
            raise ValueError("unresolved")
        return [{"query": queries[0], "ranked_ids": {"tuned": [1, 2]}, "candidates": 2}]

    monkeypatch.setattr(anime_pilot.e, "run", fake)
    engine = SimpleNamespace(family={1: 1, 2: 2})
    cases = list(anime_pilot.replay(engine))
    assert len(cases) == 24 and cases[0]["error"] == "unresolved"
    engine.family[2] = 1
    with pytest.raises(ValueError, match="Invalid tuned"):
        list(anime_pilot.replay(engine))
