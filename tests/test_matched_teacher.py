import pytest

from evals.retrieval.matched import fingerprint, render
from evals.retrieval.matched_cards import card
from evals.retrieval.matched_teacher import decide


def ballot(
    choices="ABCD",
    order="ABCD",
    grades=(4, 3, 2, 1),
    query="Compare",
    refs="XY",
    abstain=False,
):
    def cards(names):
        # Homonyms require full-card alignment.
        return [card({"title": "Same", "year": 1900 + ord(name)}) for name in names]

    text = render(query, cards(refs), cards(choices))
    digest = fingerprint(text)
    if abstain:
        return text, {"digest": digest, "abstain": True}
    return text, {
        "digest": digest,
        "order": list(order),
        "grades": dict(zip(order, grades, strict=True)),
        "confidence": dict.fromkeys(order, 0.8),
        "evidence": {key: {"year": "Era requested"} for key in order},
    }


def test_align_by_content_allow_small_gaps_and_lower_rank_disagreement():
    result = decide(ballot(), ballot("BCDA", "DBAC", (3, 3, 2, 0)))
    assert result == {
        "status": "agreed",
        "orders": [list("ABCD"), list("ACBD")],
        "grades": [{"A": 4, "B": 3, "C": 2, "D": 1}, {"A": 3, "B": 2, "C": 3, "D": 0}],
    }


@pytest.mark.parametrize(
    "second",
    [
        ballot("BACD", "ABCD"),  # winner changed despite identical slot order
        ballot("BCDA", "DABC", (4, 3, 0, 0)),  # same winner but gap of two for C
    ],
)
def test_dispute_requires_independent_third(second):
    assert decide(ballot(), second) == {
        "status": "needs_adjudication",
        "orders": [],
        "grades": [],
    }
    for repeated in (ballot(), second):
        with pytest.raises(ValueError):
            decide(ballot(), second, repeated)
    assert decide(ballot(), second, ballot("DCBA", "CDAB")) == {
        "status": "adjudicated",
        "orders": [list("BADC")],
        "grades": [{"B": 4, "A": 3, "D": 2, "C": 1}],
    }
    assert (
        decide(ballot(), second, ballot("DCBA", abstain=True))["status"] == "abstained"
    )


def test_no_fallback_or_unsolicited_third():
    second = ballot("DCBA", "DCBA")
    for pair in [
        (ballot(abstain=True), second),
        (ballot(), ballot("BCDA", abstain=True)),
    ]:
        assert decide(*pair) == {"status": "abstained", "orders": [], "grades": []}
    with pytest.raises(ValueError):
        decide(ballot(), second, ballot("BCDA"))
    text, answer = second
    for invalid in (
        None,
        {},
        answer | {"abstain": True},
        {"digest": "bad", "abstain": True},
        {"digest": answer["digest"], "abstain": 1},
        answer | {"order": list("AAAA")},
    ):
        with pytest.raises(ValueError):
            decide(ballot(abstain=True), (text, invalid))


@pytest.mark.parametrize(
    "bad",
    [
        ballot(),
        ballot("ACCD"),
        ballot("DCBE"),
        ballot("DCBA", query="Changed"),
        ballot("DCBA", refs="YX"),
        ballot("DCBE", abstain=True),
    ],
)
def test_require_same_evidence_and_new_permutation(bad):
    with pytest.raises(ValueError):
        decide(ballot(), bad)
    with pytest.raises(ValueError):
        decide(ballot(), ballot("BACD"), bad)
