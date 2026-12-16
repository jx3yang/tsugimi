"""A title fragment should not turn into a shorter alias and accidental filters."""

from types import SimpleNamespace

import pytest

from training.experiment import resolve_reference
from tsugimi.intent import parse


@pytest.mark.parametrize(
    "suffix",
    [
        "no shounen kingdom",
        "no shoujo: chapter 2",
        "more kingdoms",
        "less ordinary",
        "fewer stars",
    ],
)
def test_title_connector_requires_complete_facet_clause(suffix):
    title = "north star " + suffix
    plan = parse("anime like " + title, {"north star": {1}})
    assert plan.unresolved == (title,)
    assert not (plan.references or plan.exclude or plan.suffix)
    plan = parse("anime like lake or " + title, {"lake": {2}, "north star": {1}})
    assert plan.references == (2,)
    assert plan.unresolved == (title,)


@pytest.mark.parametrize(
    "suffix", ["no shounen kingdom", "no shoujo: chapter 2", "more kingdoms"]
)
def test_typo_repair_uses_entire_title_even_with_shorter_alias(suffix):
    e = SimpleNamespace(aliases={"north star": {1}, "north star " + suffix: {2}})
    query = "anime like north star " + suffix.replace("kingdom", "kingdm").replace(
        "chapter", "chaper"
    )
    _, plan = resolve_reference(e, query)
    assert plan.references == (2,)
    assert not (plan.include or plan.exclude or plan.suffix)


def test_real_filters_and_exact_title_priority():
    aliases = {"lake": {1}, "lake no horror": {2}}
    assert parse("anime like lake no horror", aliases).references == (2,)
    for text in [
        "no science fiction!",
        "no science fiction or comedy",
        "no science fiction but more romance",
        "no science fiction without gore",
    ]:
        plan = parse("anime like lake " + text, aliases)
        assert plan.references == (1,)
        assert "sci-fi" in plan.exclude
    for text in ["less romance", "more action", "fewer supernatural"]:
        plan = parse("anime like lake " + text, aliases)
        assert plan.references == (1,) and plan.suffix == text


def test_unresolved_reference_keeps_comparative_preferences_out_of_titles():
    q = "anime like north str less comedy and more romance"
    plan = parse(q, {})
    assert plan.unresolved == ("north str",)
    assert plan.suffix == "less comedy and more romance"
