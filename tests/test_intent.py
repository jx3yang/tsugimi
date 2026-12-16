import pytest

from tsugimi.intent import Intent, parse

ALIASES = {
    "attack on titan": {10, 4},
    "aot": {4},
    "clear sky": {6},
    "clear": {20},
    "sun and moon": {8},
    "no game no life": {12},
    "love, rain": {14},
    "fantasy": {16},
}


def test_direct_lookup_and_similarity_have_distinct_semantics():
    assert parse("  ATTACK ON TITAN ", ALIASES) == Intent("lookup", (4,))
    assert parse("i want some animes like attack on titan", ALIASES) == Intent(
        "similar", (4,)
    )
    assert parse("fantasy", ALIASES).mode == "lookup"
    assert parse("A library on a distant planet", ALIASES) == Intent("search")


@pytest.mark.parametrize(
    "text",
    [
        'Anime like "Attack on Titan", Clear Sky and Sun and Moon?',
        "More shows similar to AoT, clear sky, and sun and moon",
        "anime like attack on titan clear sky sun and moon",
        "Something like aot & Clear Sky or Sun and Moon!",
    ],
)
def test_multi_seed_uses_longest_alias(text):
    assert parse(text, ALIASES) == Intent(
        "similar", (4, 6, 8), alternatives=" or " in text
    )


def test_controls_do_not_consume_title_words():
    assert parse(
        "shonen anime like No Game No Life, Love, Rain but without romance", ALIASES
    ) == Intent("similar", (12, 14), ("shounen",), ("romance",))
    assert parse("anime like AoT, aot and missing title", ALIASES) == Intent(
        "similar", (4,), unresolved=("missing title",)
    )
    assert parse("anime like unknown title", ALIASES) == Intent(
        "similar", unresolved=("unknown title",)
    )


def test_discovery_canonical_terms_and_exclusion_scope():
    assert parse("anime that is shonen, adventure, shounen", ALIASES) == Intent(
        "discover", include=("shounen", "adventure")
    )
    assert parse(
        "science fiction with time travel but no romance or horror", ALIASES
    ) == Intent(
        "discover", include=("sci-fi", "time travel"), exclude=("romance", "horror")
    )
    assert parse("No gore, but slice-of-life and comedy", ALIASES) == Intent(
        "discover", include=("slice of life", "comedy"), exclude=("gore",)
    )
    assert parse("anime like AOT with action but less violence", ALIASES) == Intent(
        "similar", (4,), ("action",)
    )


def test_keep_plot_search_and_normalize_tags():
    from tsugimi.intent import canonical

    assert canonical(" Shonen ") == "shounen"
    assert canonical(" SCIENCE fiction") == "sci-fi"
    assert canonical("unlisted tag") == "unlisted tag"
    for text in [
        "space bounty hunters",
        "mystery of the lighthouse",
        "a school for young wizards",
    ]:
        assert parse(text, ALIASES).mode == "search"
    assert parse("adventure and comedy", ALIASES).mode == "discover"


def test_unknown_phrase_is_not_a_partial_title_and_please_is_not_a_seed():
    aliases = {**ALIASES, "unknown": {88}, "please": {90}}
    assert parse("Anime like unknown show", aliases).unresolved == ("unknown show",)
    assert parse("Anime like unknown show", aliases).references == ()
    assert parse("I would like an anime like AoT please", aliases) == Intent(
        "similar", (4,)
    )


@pytest.mark.parametrize("text", [" ", "x" * 501])
def test_bounds(text):
    with pytest.raises(ValueError):
        parse(text, ALIASES)


def test_trailing_question_mark_preserves_title_punctuation():
    assert parse(
        "what should I watch if I like Pilot!?", {"pilot!": {42}, "pilot": {2}}
    ).references == (42,)


def test_title_starting_with_connector():
    assert parse(
        "anime like AoT and And The Sky", {**ALIASES, "and the sky": {88}}
    ).references == (4, 88)


def test_or_inside_titles_and_filters_is_not_a_reference_separator():
    aliases = {**ALIASES, "rain or shine": {18}}
    plan = parse("anime like Rain or Shine and AoT without horror or romance", aliases)
    assert plan.references == (18, 4)
    assert not plan.alternatives
    assert parse("anime like Rain or Shine or AoT", aliases).alternatives

    plan = parse("anime like AoT, Clear Sky, or Sun and Moon", aliases)
    assert plan.alternatives and plan.references == (4, 6, 8)


def test_missing_reference_cannot_silently_turn_into_a_facet():
    for text in ("no game no life", "horror mansion gzx"):
        request = parse(f"anime like AoT or {text}", {"aot": {4}, "no": {22}})
        assert request.references == (4,)
        assert request.unresolved == (text,)
        assert not request.exclude and not request.include


def test_missing_prefix_keeps_soft_clause_out_of_references():
    request = parse(
        "something chill like blue harbor but less comedy and more romance",
        {"more": {1}, "romance": {2}},
    )
    assert request.unresolved == ("blue harbor",)
    assert request.references == ()
    assert not request.include and not request.exclude


def test_or_constraints_are_independent_of_reference_alternatives():
    request = parse(
        "anime like AoT with action and fantasy or comedy without horror", ALIASES
    )
    assert request.include == ("action",)
    assert request.any_of == (("fantasy", "comedy"),)
    assert request.exclude == ("horror",)
    assert not request.alternatives


def test_incomplete_title_cannot_be_split_into_single_letter_alias():
    assert parse("anime like saiki k", {"saiki": {42}, "k": {1}}).unresolved == (
        "saiki k",
    )
    assert parse("anime like K", {"k": {1}}).references == (1,)
    assert parse("more comedy anime", {}).include == ("comedy",)


def test_japanese_particle_is_not_a_negative_genre():
    a = {"panda": {1}, "no": {2}}
    assert parse("anime like panda no daibuken", a).unresolved == ("panda no daibuken",)
    assert parse("anime like panda no horror", a).exclude == ("horror",)
