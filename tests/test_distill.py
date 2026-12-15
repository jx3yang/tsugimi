import pytest

from evals.retrieval.distill import preferences, validate


def test_only_agreed_pairs_from_stable_lists():
    ids = list(range(1, 9))
    a = ids
    b = [2, 1, *ids[2:]]
    pairs = preferences(a, b)
    assert len(pairs) == 27 and (1, 2) not in pairs and (2, 1) not in pairs
    assert preferences(a, a[::-1]) == []
    assert preferences(a, None) == []


def test_require_complete_rankings_or_abstain():
    assert validate({"q": None}, {"q"}) == {"q": None}
    for invalid in (
        {},
        {"x": "ABCDEFGH"},
        {"q": "AABCDEFG"},
        {"q": "ABCDEFG"},
        {"q": []},
    ):
        with pytest.raises(ValueError):
            validate(invalid, {"q"})
