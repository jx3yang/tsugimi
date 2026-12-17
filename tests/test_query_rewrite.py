import pytest

from training.query_rewrite import interpret

ALIASES = {"family": {12}, "death note": {5}, "racing": {7}, "i am a hero": {8}}


@pytest.mark.parametrize(
    "query",
    [
        "a group that feels like family",
        "I want to feel like I've made new friends",
        "a place that feels like it exists",
        "I feel like watching a comedy",
        "I feel like a racing anime",
        "something that feels like home",
        "I feel like comedy",
    ],
)
def test_figurative_comparisons(query):
    plan = interpret(query, ALIASES)
    assert plan.route == "discovery"
    assert plan.original == query
    assert not plan.intent.references


@pytest.mark.parametrize(
    "query,seed",
    [
        ("anime like Family", 12),
        ('anime that feels like "Family"', 12),
        ("Something that feels like Death Note", 5),
        ("I feel like watching Death Note", 5),
        ("anime that feels like I Am a Hero", 8),
        ("Racing", 7),
    ],
)
def test_alias_precedence(query, seed):
    plan = interpret(query, ALIASES)
    assert plan.route == "reference" and plan.intent.references == (seed,)
    assert plan.rewrite is None


def test_unresolved_reference_does_not_become_discovery():
    assert interpret("anime like Unknown but cozy", ALIASES).route == "clarify"


def test_soft_hints_leave_constraints_intact():
    plan = interpret("something to unwind with, no horror", {})
    assert plan.rewrite == interpret("chill and comfy", {}).rewrite
    assert plan.rewrite and not plan.metadata and not plan.intent.include
    assert plan.intent.exclude == ("horror",)
    assert interpret("cozy slice of life anime", {}).intent.include == (
        "slice of life",
    )
    assert interpret("not cozy", {}).rewrite is None
    assert interpret("I don’t want a tearjerker", {}).rewrite is None
    assert interpret("anime with action or sports", {}).intent.any_of == (
        ("action", "sports"),
    )


@pytest.mark.parametrize("noun", ["heart", "pulse"])
def test_racing_idiom_cannot_override_explicit_preferences(noun):
    plan = interpret(f"get my {noun} racing but no racing anime", {})
    assert not plan.metadata and plan.rewrite
    assert plan.intent.exclude == ("racing",)
    assert not plan.intent.include
    assert interpret("racing anime", {}).intent.include == ("racing",)


def test_strict_duration_and_medium():
    plan = interpret("TV series with episodes under 20 minutes", {})
    work = {"format": "TV", "metadata": {}}
    assert not plan.accepts(work)
    duration = {"unit": "SECONDS", "value": 1200}
    work["metadata"]["duration"] = duration
    assert not plan.accepts(work)
    duration["value"] -= 1
    assert plan.accepts(work)
    assert not plan.accepts({**work, "format": "MOVIE"})
    assert interpret("a film shorter than two hours", {}).seconds_lt == 7200


@pytest.mark.parametrize(
    "query",
    [
        "no movies",
        "a film or TV series",
        "TV series under an hour",
        "movies under one hour and ten minutes",
        "under 20 minutes",
    ],
)
def test_unsupported_limits_require_clarification(query):
    with pytest.raises(ValueError):
        interpret(query, {})


@pytest.mark.parametrize(
    "query",
    ["movie under an hour and a half", "movies under 60 minutes and over 45 minutes"],
)
def test_no_partial_duration(query):
    with pytest.raises(ValueError):
        interpret(query, {})


def test_context_before_keywords():
    plan = interpret("a group that feels like family but no romance", ALIASES)
    assert plan.route == "discovery" and plan.intent.exclude == ("romance",)
    assert not interpret("something that won’t get my heart racing", {}).rewrite
    assert interpret("anime about making movies", {}).medium is None
