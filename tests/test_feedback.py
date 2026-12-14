from types import SimpleNamespace

import pytest

from evals.retrieval.feedback import recovery
from evals.retrieval.ratings_snapshot import _grouped
from evals.retrieval.triage import triage


def test_count_each_family_once():
    family = {1: 1, 2: 1, 3: 3, 4: 4}
    votes = {1: 4, 2: 9, 3: 3}
    assert recovery([2, 3], votes, family) == 1
    assert recovery([1, 2, 3], votes, family) < 1
    assert recovery([4], votes, family) == 0
    with pytest.raises(ValueError):
        recovery([2], {}, family)


def test_reject_duplicate_rating_pairs_and_preserve_implicit():
    rows = [(9, 1, 9), (9, 1, 10), (9, 2, -1), (10, 2, 8)]
    assert list(_grouped(rows)) == [("0000000009", 2, -1), ("0000000010", 2, 8)]


def test_conflicting_sources_stay_separate():
    engine = SimpleNamespace(
        works={1: {"mal_id": 10}, 2: {"mal_id": 20}}, family={1: 1, 2: 2}
    )
    overlap = {
        "seed": 10,
        "neighbors": [{"id": 20, "similarity": -0.2, "support": 100}],
    }
    teacher = [
        {
            "qid": "q",
            "work_id": 2,
            "references": [1],
            "grade": 0,
            "provenance": {"catalog_sha256": "version"},
        }
    ]
    result = triage(engine, {1: {2: 10}}, overlap, teacher, "version")[0]
    assert len(result["flags"]) == 2 and result["human_grade"] is None
    assert triage(engine, {}, overlap, teacher, "version")[0]["votes"] is None
    with pytest.raises(ValueError):
        triage(engine, {}, overlap, teacher, "other")
