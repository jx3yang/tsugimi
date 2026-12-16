import pytest

from evals.retrieval.matched_pool import document, select


def test_selector_released_sibling_and_seed_exclusion():
    ids = list(range(130))
    family = {i: i for i in ids}
    family[1] = 0
    family[2] = 3
    upcoming = {0, *range(4, 24)}
    released = {family[i] for i in ids if i not in upcoming}
    ranked = select(ids, ids, family, upcoming, {3}, released)
    assert len(ranked) == len({family[i] for i in ranked}) == 100
    assert ranked[0] == 1 and set(ranked).isdisjoint({0, 2, 3})
    assert [n for n, i in enumerate(ranked) if i in upcoming] == list(range(5, 100, 10))
    with pytest.raises(ValueError):
        select(ids[:100], ids, family, upcoming, {3}, released)


def test_document_ignores_unavailable_signals():
    work = {"title": "Harbor", "genres": ["Comedy"], "tags": ["Sea", "Adventure"]}
    assert document(work) == document(work | {"description": "hidden", "votes": 900})
    assert document(work) == "Harbor, Comedy, Adventure, Sea"
