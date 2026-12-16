from types import SimpleNamespace

import pytest

from training.experiment import resolve_reference, retrieve


def catalog():
    return SimpleNamespace(
        aliases={
            "north star": {1, 2},
            "nsx": {1},
            "west side": {3},
            "light": {1, 3},
            "light novel": {3},
        },
        family={1: 1, 2: 1, 3: 3},
        first_tv={1: 1, 3: 3},
        upcoming=set(),
        works={
            1: {"title": "North Star"},
            2: {"title": "North Star II"},
            3: {"title": "West Side"},
        },
    )


def test_cross_family_exact_alias_is_ambiguous_even_inside_a_list():
    e = catalog()
    with pytest.raises(ValueError, match="ambiguous.*North Star.*West Side"):
        retrieve(e, "anime like north star or light")
    assert resolve_reference(e, "anime like light novel")[1].references == (3,)


@pytest.mark.parametrize(
    "name",
    [
        "north stra",
        "norht star",
        "nrth star",
        "north sstar",
        "north stxr",
        "northstar",
        "N.S.X.",
        "N S X",
    ],
)
def test_strong_title_repair_preserves_filter_and_does_not_mutate(name):
    e = catalog()
    query = f"anime like {name} without horror"
    local, plan = resolve_reference(e, query)
    assert plan.references == (1,)
    assert plan.exclude == ("horror",)
    assert name not in e.aliases
    assert local is not e


def test_do_not_guess_short_fragments_or_season_numbers():
    e = catalog()
    e.aliases.update({"west": {3}, "west side 2": {3}})
    for title in ("wset", "west side 3", "north st", "north star x"):
        assert resolve_reference(e, f"anime like {title}")[1].unresolved


def test_repair_refuses_near_neighbors_across_series():
    e = catalog()
    e.aliases["north scar"] = {3}
    with pytest.raises(ValueError, match="ambiguous"):
        resolve_reference(e, "anime like north spar")
