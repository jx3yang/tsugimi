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
        "evidence": {slot: {"title": "Relevant title"} for slot in "ABCD"},
    }
    validate_ballot(payload, answer)
    for bad in (
        {"digest": "stale"},
        {"grades": dict.fromkeys("ABCD", True)},
        {"confidence": dict.fromkeys("ABCD", float("nan"))},
        {"order": list("ABCD")},
        {"order": list("AAAA")},
        {"votes": 1},
        {"evidence": {slot: {"description": "not present"} for slot in "ABCD"}},
    ):
        with pytest.raises(ValueError):
            validate_ballot(payload, answer | bad)


def test_inventory_keeps_only_intent_and_family():
    from evals.retrieval.matched_inventory import intent

    family = {1: 8, 2: 8, 3: 7}
    row = {"qid": "x", "query": "Example", "references": [1, 3]}
    original = intent(row, family)
    assert original.category == "multiple"
    assert original == intent(row | {"references": [3, 2], "pairs": [[9, 10]]}, family)
    with pytest.raises(ValueError):
        intent(row | {"references": [1, 2]}, family)
    genre = row | {"references": [], "include": ["Comedy"]}
    assert intent(genre, family).category == "genre"
    assert intent(genre | {"exclude": ["Drama"]}, family).category == "constraints"


def test_tokenizer_gate():
    from types import SimpleNamespace

    from evals.retrieval.matched_audit import check_tokens

    tok = SimpleNamespace(
        encode=lambda text, **kwargs: SimpleNamespace(ids=list(text)),
        decode=lambda ids, **kwargs: "".join(ids).strip(),
    )
    assert check_tokens(tok, "abc", 3) == 3
    with pytest.raises(ValueError):
        check_tokens(tok, "abc", 2)
    with pytest.raises(ValueError):
        check_tokens(tok, "abc ", 4)
