from collections import Counter

import pytest

from evals.retrieval.matched_splits import Intent, allocate, audit


def targets(**counts):
    return {s: counts for s in ("train", "validation", "test")}


BRIDGE = [
    Intent("a", "single", "first", ("A",)),
    Intent("b", "multiple", "second", ("B", "A")),
    Intent("c", "single", "third", ("B",), "near"),
    Intent("d", "genre", "fourth", cluster="near"),
    Intent("e", "genre", "fourth"),
]


def test_transitive_links_and_distinct_intents():
    limits = targets(single=2, multiple=1, genre=1)
    result = allocate(BRIDGE, diagnostic_qids=[], targets=limits)
    assert result == allocate(reversed(BRIDGE), diagnostic_qids=[], targets=limits)
    assert result["excluded"] == {"e": "duplicate_intent"}
    assert set(result["assignments"]) == set("abcd")
    assert len(set(result["assignments"].values())) == 1
    assert result == audit(
        BRIDGE, result["assignments"], diagnostic_qids=[], targets=limits
    )


def test_diagnostic_overlap_blocks_entire_component_including_duplicate_bridge():
    records = BRIDGE + [Intent("ok", "genre", "new")]
    result = allocate(records, diagnostic_qids=["e"])
    assert result["assignments"] == {"ok": "train"}
    assert result["excluded"] == {
        **dict.fromkeys("abcd", "diagnostic_overlap"),
        "e": "diagnostic",
    }
    for s in ("train", "validation", "test"):
        with pytest.raises(ValueError, match="diagnostic"):
            audit(records, {"a": s}, diagnostic_qids=["e"])


def test_targets_and_deficits_with_oversized_component():
    result = allocate(
        BRIDGE, diagnostic_qids=[], targets=targets(single=1, multiple=1, genre=1)
    )
    assert result["assignments"] == {}
    assert set(result["excluded"]) == set("abcde")
    assert result["deficit"] == result["target"]
    default = allocate([], diagnostic_qids=[])
    assert [sum(row.values()) for row in default["target"].values()] == [
        16000,
        2000,
        2000,
    ]
    assert default["target"]["test"] == {
        "single": 800,
        "multiple": 400,
        "genre": 300,
        "thematic": 300,
        "constraints": 200,
    }


def test_exact_quotas_and_surplus():
    records = [Intent(str(i), "genre", str(i)) for i in range(10)]
    result = allocate(records, diagnostic_qids=[], targets=targets(genre=3))
    assert Counter(result["assignments"].values()) == {
        "train": 3,
        "validation": 3,
        "test": 3,
    }
    assert result["actual"] == result["target"]
    assert len(result["excluded"]) == 1


@pytest.mark.parametrize(
    "assignments",
    [
        {"a": "train", "d": "test"},
        {"a": "train", "c": "validation"},
        {"d": "test", "e": "test"},
        {"unknown": "test"},
        {"a": "dev"},
    ],
)
def test_audit_rejects_leaks_even_through_unassigned_queries(assignments):
    with pytest.raises(ValueError):
        audit(BRIDGE, assignments, diagnostic_qids=[])


@pytest.mark.parametrize(
    "records,diagnostics",
    [
        (BRIDGE + BRIDGE, []),
        (BRIDGE, ["missing"]),
        ([Intent("x", "single", "x")], []),
        ([Intent("x", "genre", " ")], []),
        ([Intent("x", "other", "x")], []),
        ([Intent("x", "multiple", "x", ("f", ""))], []),
    ],
)
def test_reject_unverifiable_inputs(records, diagnostics):
    with pytest.raises(ValueError):
        allocate(records, diagnostic_qids=diagnostics)


def test_reject_scalar_diagnostic_id():
    with pytest.raises(TypeError):
        allocate(BRIDGE, diagnostic_qids="a")


def test_audit_rejects_overflow():
    with pytest.raises(ValueError, match="exceeded"):
        audit(BRIDGE, {"a": "test"}, diagnostic_qids=[], targets=targets(single=0))
