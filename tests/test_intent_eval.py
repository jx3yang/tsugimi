import pytest

from evals.retrieval.intent_eval import evaluate, stress_query
from tsugimi.intent import Intent

FAMILY = {1: 1, 2: 1, 3: 3, 4: 4}


def case(qid="a", **kwargs):
    return {
        "qid": qid,
        "kind": "anime",
        "query": f"anime like Harbor {qid}",
        "task": "similar",
        "references": [1],
        "include": [],
        "exclude": [],
        "split": "smoke",
    } | kwargs


def test_distinct_outcomes_and_denominators():
    responses = iter(
        [
            Intent("similar", (1,)),
            Intent("similar", (2,)),
            Intent("similar", (3,)),
            Intent("similar", unresolved=("missing",)),
            None,
        ]
    )
    report = evaluate([case(c) for c in "abcde"], FAMILY, lambda query: next(responses))
    row = report["similar_1"]
    assert [
        row[key] for key in ("total", "correct", "wrong", "abstained", "skipped")
    ] == [5, 1, 2, 1, 1]
    assert row["seed_accuracy"] == 0.25
    assert row["family_accuracy"] == 0.5
    assert row["examples"]["wrong"] == ["b", "c"]


def test_partial_and_wrong_filters():
    rows = [
        case(references=[1, 3]),
        case(
            "b", task="discover", references=[], include=["sports"], exclude=["horror"]
        ),
    ]
    responses = iter(
        [
            Intent("similar", (1,), unresolved=("x",)),
            Intent("discover", include=("sports",)),
        ]
    )
    result = evaluate(rows, FAMILY, lambda q: next(responses))
    assert result["similar_2"]["abstained"] == 1
    assert result["discover_negative"]["wrong"] == 1
    assert result["discover_negative"]["include_accuracy"] == 1
    assert result["discover_negative"]["exclude_accuracy"] == 0
    assert result["discover_negative"]["seed_accuracy"] is None


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [case(), case()],
        [case(split="test")],
        [case(references=[9])],
        [case(include=["sports"], exclude=["sports"])],
    ],
)
def test_invalid_cases(rows):
    with pytest.raises(ValueError):
        evaluate(rows, FAMILY, lambda _: None)


def test_stress_only_changes_title_and_skips_collisions():
    q = stress_query("what should I watch if I like Harbor?", {})
    assert q == "what should I watch if I like Haror?"
    assert stress_query("anime like Harbor", {"haror": {3}}) is None
    assert stress_query("anime like One", {}) is None


def test_mode_and_connector_are_scored_separately_from_identity():
    rows = [case("a", task="lookup"), case("b", references=[1, 3])]
    responses = iter(
        [Intent("similar", (1,)), Intent("similar", (3, 1), alternatives=True)]
    )
    for row in evaluate(rows, FAMILY, lambda _: next(responses)).values():
        assert row["seed_accuracy"] == 1
        assert row["accuracy"] == 0


def test_stress_denominator_keeps_abstentions_and_omits_unsuitable_mutations():
    rows = [case(query="anime like One"), case("b", query="anime like Harbor")]
    inputs = []

    def resolve(q):
        inputs.append(q)
        return Intent("similar", unresolved=(q,))

    row = evaluate(rows, FAMILY, resolve, stress_aliases={})["single_deletion"]
    assert inputs == ["anime like Haror"]
    assert row["total"] == 2 and row["skipped"] == 1 and row["abstained"] == 1
    assert row["accuracy"] == 0


def test_bad_resolver_output_fails_loudly():
    with pytest.raises(ValueError, match="outside catalog"):
        evaluate([case()], FAMILY, lambda _: Intent("similar", (999,)))
