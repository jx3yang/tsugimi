"""Independent M2 acceptance tests for matched F4 without synopsis."""

import hashlib
import json
from collections import Counter
from itertools import permutations

import pytest


def work(title):
    return {"title": title, "aliases": [], "genres": [], "metadata": {}}


def test_card_boundary():
    from evals.retrieval.matched_cards import card, validate_card

    fields = {
        "title",
        "english_title",
        "aliases",
        "genres",
        "themes",
        "tags",
        "year",
        "format",
        "episodes",
        "status",
        "studios",
        "franchise",
        "rating",
        "popularity",
    }
    clean = card(work("Glass Harbor"))
    assert clean.keys() == fields
    assert all(clean[key] in (None, []) for key in fields - {"title"})
    poison = dict.fromkeys(
        ["id", "description", "embedding", "votes", "grade", "retrieval_rank"], "SECRET"
    )
    assert card({**work("Glass Harbor"), **poison, "metadata": poison}) == clean
    validate_card(json.loads(json.dumps(clean)))
    for key in fields:
        with pytest.raises(ValueError):
            validate_card({k: v for k, v in clean.items() if k != key})
    for key in poison:
        with pytest.raises(ValueError):
            validate_card({**clean, key: None})
    with pytest.raises(ValueError):
        validate_card({**clean, "tags": [{"grade": 2}]})


def test_groups_ties_and_borda():
    from evals.retrieval.matched_groups import aggregate, groups

    pool = set(range(100))
    ties = set()
    for qid in ("harbor", "lighthouse", "旅"):
        assert groups(qid, 0) != groups(qid, 1)
        for schedule in (0, 1):
            rows = groups(qid, schedule)
            assert len(rows) == 100
            assert all(len(row) == len(set(row)) == 4 for row in rows)
            for column in zip(*rows, strict=True):
                assert set(column) == pool
            connected = {0}
            while True:
                expanded = connected.union(
                    *(r for r in rows if connected.intersection(r))
                )
                if expanded == connected:
                    break
                connected = expanded
            assert connected == pool

            # Reading each group left to right produces exactly six points per item.
            tie = aggregate(qid, rows, schedule)
            assert sorted(tie) == list(range(100))
            assert 30 < sum(tie[:10]) / 10 < 70
            ties.add(tuple(tie))
            orders = [
                sorted(row, key=lambda i: hashlib.sha256(str(i).encode()).digest())
                for row in rows
            ]
            totals = Counter()
            for order in orders:
                for i, candidate in enumerate(order):
                    totals[candidate] += 3 - i
            result = aggregate(qid, orders, schedule)
            assert result == sorted(tie, key=totals.get, reverse=True)
    assert len(ties) >= 3


def test_groups_reject_invalid_orders():
    from evals.retrieval.matched_groups import aggregate, groups

    rows = list(map(list, groups("dev")))
    for invalid in (rows[:-1], rows + rows[:1], rows[::-1]):
        with pytest.raises(ValueError):
            aggregate("dev", invalid)
    # Equality of False and 0 can trick set-based membership checks.
    for row in rows:
        if 0 in row:
            row[row.index(0)] = False
    with pytest.raises(ValueError):
        aggregate("dev", rows)


def test_presentation_binding():
    from evals.retrieval.matched import render, validate_ballot, verify_payload
    from evals.retrieval.matched_cards import card

    refs = [card(work(s)) for s in ("North", "South")]
    choices = [card(work(s)) for s in ("Snow", "Rain", "Sun", "霧")]
    query = 'Find "cozy" stories'
    payload = render(query, refs, choices)
    parsed = json.loads(payload)
    assert set(parsed) == {"query", "references", "candidates", "rubric"}
    assert parsed["references"] == refs
    assert parsed["candidates"] == choices
    assert parsed["query"] == query
    verify_payload(payload, payload)
    ballot = {
        "digest": hashlib.sha256(payload.encode()).hexdigest(),
        "order": list("ABCD"),
        "grades": dict(zip("ABCD", [4, 3, 2, 1], strict=True)),
        "confidence": dict.fromkeys("ABCD", 0.75),
        "evidence": {key: {"title": "Named match"} for key in "ABCD"},
    }
    validate_ballot(payload, ballot)
    for other in (
        render(query, refs[::-1], choices),
        render(query, refs, choices[::-1]),
        render(query + " please", refs, choices),
    ):
        with pytest.raises(ValueError):
            verify_payload(payload, other)
        with pytest.raises(ValueError):
            validate_ballot(other, ballot)
    with pytest.raises(ValueError):
        render(query, refs, choices[:-1])
    with pytest.raises(ValueError):
        render(query, [{**refs[0], "grade": 4}], choices)
    for patch in (
        {"grades": {**ballot["grades"], "D": True}},
        {"confidence": {**ballot["confidence"], "B": float("nan")}},
        {"order": list("DCBA")},
        {"order": list("ABCA")},
        {"evidence": {key: {"description": "Hidden"} for key in "ABCD"}},
    ):
        with pytest.raises(ValueError):
            validate_ballot(payload, {**ballot, **patch})


def test_replay_mapping_tamper(tmp_path, monkeypatch):
    from evals.retrieval import matched, matched_audit

    ids = list(range(1, 101))
    seed = {
        "qid": "dev",
        "seed": 0,
        "query": "Harbor",
        "ids": ids[:5],
        "tail": ids[5:10],
    }
    ranked = {"dev": {"query": "Harbor", "rankings": {"hybrid": ids}}}

    class Catalog:
        def __init__(self):
            self.works = {i: work(f"Title {i}") for i in range(101)}
            self.family = {i: i for i in range(101)}

    (tmp_path / "research.sqlite").touch()
    monkeypatch.setattr(matched, "sources", lambda root: ({}, [seed], ranked))
    monkeypatch.setattr(matched, "Ranker", lambda con: Catalog())
    out = tmp_path / "review"
    matched.run(tmp_path, out)
    matched.run(tmp_path, out, True)
    assert matched_audit.audit(out, [])["presentations"] == 200
    mapping = out / "private.jsonl"
    rows = mapping.read_text().splitlines()
    item = json.loads(rows[0])
    item["slots"].reverse()
    rows[0] = matched.canonical(item)
    mapping.write_text("\n".join(rows) + "\n")
    with pytest.raises(ValueError):
        matched.run(tmp_path, out, True)
    with pytest.raises(ValueError):
        matched_audit.audit(out, [])
    # Recomputing the outer file digest must not hide a changed slot mapping.
    manifest = out / "manifest.json"
    meta = json.loads(manifest.read_text())
    meta["files"][mapping.name] = hashlib.sha256(mapping.read_bytes()).hexdigest()
    manifest.write_text(matched.canonical(meta))
    with pytest.raises(ValueError):
        matched_audit.audit(out, [])
    ids.pop()
    with pytest.raises(ValueError):
        matched.run(tmp_path, tmp_path / "incomplete")
    assert not (tmp_path / "incomplete").exists()


def test_split_bridge_through_excluded_duplicate():
    from evals.retrieval.matched_splits import Intent, allocate, audit

    rows = [
        Intent("a", "single", "one", ("A",)),
        Intent("b", "multiple", "two", ("A", "B")),
        Intent("c", "single", "two", ("C",)),
        Intent("d", "single", "three", ("C",), "near"),
        Intent("e", "genre", "four", cluster="near"),
        Intent("f", "genre", "five"),
    ]
    result = allocate(reversed(rows), diagnostic_qids=["a"])
    assert set(result["assignments"]) == {"f"}
    assert set(result["excluded"]) == set("abcde")
    with pytest.raises(ValueError):
        audit(rows, {"e": "test"}, diagnostic_qids=["a"])
    with pytest.raises(ValueError):
        audit(rows, {"a": "train", "e": "validation"}, diagnostic_qids=[])
    eligible = allocate(rows, diagnostic_qids=[])
    assert eligible == allocate(rows[::-1], diagnostic_qids=[])
    assert eligible["excluded"] == {"c": "duplicate_intent"}
    assert eligible["assignments"]["a"] == eligible["assignments"]["e"]


def test_teacher_realigns_every_slot_order():
    from evals.retrieval.matched import render
    from evals.retrieval.matched_cards import card
    from evals.retrieval.matched_teacher import decide

    def judgment(positions, grades=(4, 3, 2, 1)):
        text = render("Rain", [], [card(work(f"Title {i}")) for i in positions])
        slots = "ABCD"
        return text, {
            "digest": hashlib.sha256(text.encode()).hexdigest(),
            "order": [slots[positions.index(i)] for i in range(4)],
            "grades": {s: grades[i] for s, i in zip(slots, positions, strict=True)},
            "confidence": dict.fromkeys(slots, 0.9),
            "evidence": {s: {"title": "Named match"} for s in slots},
        }

    first, *others = [judgment(p) for p in permutations(range(4))]
    for other in others:
        result = decide(first, other)
        assert result["status"] == "agreed"
        assert result["orders"] == [list("ABCD")] * 2
        assert result["grades"] == [first[1]["grades"]] * 2
    dispute = judgment([3, 2, 1, 0], (4, 3, 2, 0))
    assert decide(first, dispute)["status"] == "agreed"
    dispute = judgment([3, 2, 1, 0], (4, 3, 0, 0))
    assert decide(first, dispute)["orders"] == []
    with pytest.raises(ValueError):
        decide(first, dispute, first)
    third, answer = others[0]
    assert decide(first, dispute, (third, answer))["orders"] == [list("ABCD")]
    abstain = {"digest": answer["digest"], "abstain": True}
    assert decide(first, dispute, (third, abstain))["orders"] == []
