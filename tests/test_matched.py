import json
from hashlib import sha256

import pytest

from evals.retrieval.matched import render, validate_ballot, verify_payload
from evals.retrieval.matched_cards import card


def example():
    values = [card({"title": f"Title {i}"}) for i in range(5)]
    return render("Recommend similar anime", values[:1], values[1:])


def test_teacher_and_ranker_boundaries():
    payload = example()
    obj = json.loads(payload)
    assert set(obj) == {"query", "rubric", "candidates", "references"}
    verify_payload(payload, payload)
    for key in ("rating", "tags"):
        changed = json.loads(payload)
        del changed["references"][0][key]
        with pytest.raises(ValueError):
            verify_payload(payload, json.dumps(changed))
    obj["candidates"].reverse()
    with pytest.raises(ValueError):
        verify_payload(payload, json.dumps(obj))
    answer = {
        "digest": sha256(payload.encode()).hexdigest(),
        "order": list("DCBA"),
        "grades": dict(zip("ABCD", range(4), strict=True)),
        "confidence": dict.fromkeys("ABCD", 0.9),
        "evidence": dict.fromkeys("ABCD", {"title": "Relevant title"}),
    }
    validate_ballot(payload, answer)
    for bad in (
        {"digest": "stale"},
        {"grades": dict.fromkeys("ABCD", True)},
        {"confidence": dict.fromkeys("ABCD", float("nan"))},
        {"order": list("ABCD")},
        {"order": list("AAAA")},
        {"votes": 1},
        {"evidence": dict.fromkeys("ABCD", {"description": "not present"})},
    ):
        with pytest.raises(ValueError):
            validate_ballot(payload, answer | bad)
